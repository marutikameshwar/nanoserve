"""Paged KV Cache (Milestones 3 & 5): fixed-size blocks, block tables, and prefix caching."""

import torch


def _hash_block(prev_hash: int, block_tokens: list[int]) -> int:
    """Chain-hash a full block of token IDs with the previous block's hash."""
    return hash((prev_hash, tuple(block_tokens)))


class PagedKVCache:
    """Stores K and V tensors in a pre-allocated pool of fixed-size physical blocks.

    Like OS virtual memory, each sequence has a logical-to-physical `block_table`
    so its cached tokens do not need to live in one contiguous tensor.

    When `enable_prefix_caching=True`, full blocks are chain-hashed and shared across
    requests via reference counts (`ref_counts`). Unreferenced cached blocks return to
    `free_blocks` and stay reusable until evicted by a new allocation.
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        enable_prefix_caching: bool = False,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.enable_prefix_caching = enable_prefix_caching

        # Pre-allocated memory pool:
        # [num_layers, num_blocks, num_kv_heads, block_size, head_dim]
        pool_shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.zeros(pool_shape, dtype=dtype, device=self.device)
        self.v_pool = torch.zeros(pool_shape, dtype=dtype, device=self.device)

        # Stack of available physical block IDs (ref_count == 0).
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.ref_counts: list[int] = [0] * num_blocks

        # Prefix caching maps (only populated when enable_prefix_caching=True).
        self.prefix_cache: dict[int, int] = {}  # block_hash -> phys_block
        self.block_to_hash: dict[int, int] = {}  # phys_block -> block_hash

        # Per-sequence metadata.
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def get_block_table(self, seq_id: int) -> list[int]:
        return list(self.block_tables[seq_id])

    def get_seq_len(self, seq_id: int) -> int:
        return self.seq_lens[seq_id]

    def allocate_sequence(self, seq_id: int) -> None:
        """Register a new empty sequence with no physical blocks yet."""
        if seq_id in self.block_tables:
            raise ValueError(f"Sequence {seq_id} is already allocated")
        self.block_tables[seq_id] = []
        self.seq_lens[seq_id] = 0

    def free_sequence(self, seq_id: int) -> None:
        """Release all blocks owned by `seq_id`; only unreferenced blocks become free."""
        block_table = self.block_tables.pop(seq_id)
        self.seq_lens.pop(seq_id)
        for phys_block in reversed(block_table):
            self.ref_counts[phys_block] -= 1
            if self.ref_counts[phys_block] == 0:
                self.free_blocks.append(phys_block)

    def _ensure_blocks(self, seq_id: int, total_tokens: int) -> None:
        """Allocate physical blocks until `seq_id` has room for `total_tokens`."""
        needed_blocks = (total_tokens + self.block_size - 1) // self.block_size
        block_table = self.block_tables[seq_id]
        while len(block_table) < needed_blocks:
            if not self.free_blocks:
                raise RuntimeError(
                    f"PagedKVCache out of memory: no free blocks left "
                    f"(num_blocks={self.num_blocks}, block_size={self.block_size})"
                )
            phys_block = self.free_blocks.pop()
            # Evict any stale prefix hash stored on this reused block.
            old_hash = self.block_to_hash.pop(phys_block, None)
            if old_hash is not None and self.prefix_cache.get(old_hash) == phys_block:
                del self.prefix_cache[old_hash]
            self.ref_counts[phys_block] = 1
            block_table.append(phys_block)

    def match_prefix(self, seq_id: int, token_ids: list[int]) -> int:
        """Reuse any contiguous full prefix blocks already in `prefix_cache`.

        Always leaves at least 1 suffix token uncached so prefill produces logits.
        """
        if not self.enable_prefix_caching or len(token_ids) <= self.block_size:
            return 0

        max_full_blocks = (len(token_ids) - 1) // self.block_size
        prev_hash = 0
        matched_tokens = 0
        block_table = self.block_tables[seq_id]

        for logical_idx in range(max_full_blocks):
            start = logical_idx * self.block_size
            block_tokens = token_ids[start : start + self.block_size]
            prev_hash = _hash_block(prev_hash, block_tokens)
            phys_block = self.prefix_cache.get(prev_hash)
            if phys_block is None:
                break

            # If this cached block was idle in free_blocks, reclaim it.
            if self.ref_counts[phys_block] == 0:
                self.free_blocks.remove(phys_block)
            self.ref_counts[phys_block] += 1
            block_table.append(phys_block)
            matched_tokens += self.block_size

        self.seq_lens[seq_id] = matched_tokens
        return matched_tokens

    def cache_full_blocks(self, seq_id: int, token_ids: list[int]) -> None:
        """Register all full blocks of `token_ids` belonging to `seq_id` in `prefix_cache`."""
        if not self.enable_prefix_caching:
            return

        num_full_blocks = len(token_ids) // self.block_size
        prev_hash = 0
        block_table = self.block_tables[seq_id]

        for logical_idx in range(num_full_blocks):
            start = logical_idx * self.block_size
            block_tokens = token_ids[start : start + self.block_size]
            prev_hash = _hash_block(prev_hash, block_tokens)
            if prev_hash not in self.prefix_cache:
                phys_block = block_table[logical_idx]
                self.prefix_cache[prev_hash] = phys_block
                self.block_to_hash[phys_block] = prev_hash

    def write_kv(
        self,
        layer_idx: int,
        seq_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write new K/V tokens starting at the current `seq_len` (without advancing it).

        Args:
            layer_idx: Transformer layer index (0..num_layers-1).
            seq_id: Sequence identifier registered via `allocate_sequence`.
            k, v: New key/value tensors, shape [1, num_kv_heads, num_tokens, head_dim].
        """
        assert k.shape[0] == 1 and v.shape[0] == 1, "Milestone 3 supports batch_size=1"
        num_tokens = k.shape[2]
        start_pos = self.seq_lens[seq_id]
        end_pos = start_pos + num_tokens

        # Allocate any new physical blocks needed for these positions.
        self._ensure_blocks(seq_id, end_pos)
        block_table = self.block_tables[seq_id]

        # Copy tokens into their physical (block_id, slot_offset) locations.
        for offset in range(num_tokens):
            logical_pos = start_pos + offset
            logical_block = logical_pos // self.block_size
            slot = logical_pos % self.block_size
            phys_block = block_table[logical_block]
            self.k_pool[layer_idx, phys_block, :, slot, :] = k[0, :, offset, :]
            self.v_pool[layer_idx, phys_block, :, slot, :] = v[0, :, offset, :]

    def advance_seq(self, seq_id: int, num_tokens: int) -> None:
        """Advance the sequence length once per forward pass after all layers write."""
        self.seq_lens[seq_id] += num_tokens

    def read_kv(
        self,
        layer_idx: int,
        seq_id: int,
        extra_tokens: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather cached K and V tokens for `seq_id` in logical order.

        Args:
            layer_idx: Transformer layer index.
            seq_id: Sequence identifier.
            extra_tokens: Tokens just written during this forward pass before `advance_seq`.

        Returns:
            (k, v) each of shape [1, num_kv_heads, total_len, head_dim].
        """
        total_len = self.seq_lens[seq_id] + extra_tokens
        needed_blocks = (total_len + self.block_size - 1) // self.block_size
        phys_ids = self.block_tables[seq_id][:needed_blocks]

        # k_blocks, v_blocks: [needed_blocks, num_kv_heads, block_size, head_dim]
        k_blocks = self.k_pool[layer_idx, phys_ids]
        v_blocks = self.v_pool[layer_idx, phys_ids]

        # Reorder to [num_kv_heads, needed_blocks, block_size, head_dim] then flatten blocks.
        k_flat = k_blocks.permute(1, 0, 2, 3).reshape(
            1, self.num_kv_heads, needed_blocks * self.block_size, self.head_dim
        )
        v_flat = v_blocks.permute(1, 0, 2, 3).reshape(
            1, self.num_kv_heads, needed_blocks * self.block_size, self.head_dim
        )
        # Slice off unused trailing slots in the last block.
        return k_flat[:, :, :total_len, :], v_flat[:, :, :total_len, :]

