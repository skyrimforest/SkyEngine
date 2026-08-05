# ============================================================================
# SkyEngine - 引擎打包镜像
# 支持 CPU / GPU (CUDA 12.9) 两种模式，通过 BUILD_BASE 镜像切换
# 打包脚本：docker build -t skyengine .
# ============================================================================

ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE} AS base
ARG SKYENGINE_CODE_COMMIT

LABEL org.opencontainers.image.revision="${SKYENGINE_CODE_COMMIT}"

# ---------- 系统依赖 ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# ---------- 安装 uv（快速包管理器） ----------
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# ---------- 工作目录 ----------
WORKDIR /app

# ---------- 环境变量 ----------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    SKYENGINE_CODE_COMMIT="${SKYENGINE_CODE_COMMIT}"
ENV PATH="/app/.venv/bin:${PATH}"

# ---------- 1) 先复制依赖声明文件，利用 Docker 缓存层 ----------
COPY pyproject.toml uv.lock ./

# ---------- 2) 安装 Python 依赖 ----------
# --frozen：严格按 uv.lock 安装，保证可复现
# --no-dev：不安装开发依赖
RUN uv sync --frozen --no-dev --no-install-project

# ---------- 3) 环境配置 ----------
COPY .env.example      .env

# ---------- 4) 不可变运行源码 ----------
COPY config/ ./config/
COPY experiment/ ./experiment/
COPY sky_executor/ ./sky_executor/
COPY sky_logs/__init__.py sky_logs/logger.py ./sky_logs/
COPY test/ ./test/
COPY trainer/ ./trainer/
COPY run.py ./

# ---------- 5) 默认命令：交互式 Python ----------
CMD ["python"]
