FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
COPY nanoserve/ ./nanoserve/

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch transformers fastapi uvicorn

RUN pip install --no-cache-dir --no-build-isolation --no-deps -e .

ENV NANOSERVE_MODEL=Qwen/Qwen2.5-0.5B-Instruct
ENV NANOSERVE_NUM_BLOCKS=128
ENV NANOSERVE_BLOCK_SIZE=16
ENV NANOSERVE_MAX_BATCH_SIZE=4

EXPOSE 8000

CMD ["uvicorn", "nanoserve.server:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

