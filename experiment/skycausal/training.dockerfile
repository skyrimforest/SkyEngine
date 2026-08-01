FROM python:3.11-slim

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0+cpu \
    && python -m pip install --no-cache-dir numpy==2.3.2

WORKDIR /workspace
