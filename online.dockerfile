# ============================================================================
# SkyEngine - 引擎打包镜像
# 支持 CPU / GPU (CUDA 12.9) 两种模式，通过 BUILD_BASE 镜像切换
# 打包脚本：docker build -t skyengine .
# ============================================================================

ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE} AS base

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
    UV_PROJECT_ENVIRONMENT=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# ---------- 1) 先复制统一依赖声明文件，利用 Docker 缓存层 ----------
COPY .dockerignore ./
COPY online.dockerfile ./
COPY pyproject.toml ./
COPY uv.lock ./

# ---------- 2) 安装 Python 依赖 ----------
# --frozen：严格按 uv.lock 安装，保证可复现
# --no-dev：不安装开发依赖
RUN uv sync --frozen --no-dev --no-install-project

# ---------- 3) 复制在线运行源码，镜像可脱离 bind mount 启动 ----------
COPY .env.example .env
COPY sim_server.py ./
COPY run.py ./
COPY sky_executor ./sky_executor
COPY experiment/skycausal ./experiment/skycausal
COPY trainer ./trainer
COPY config ./config
COPY sky_logs ./sky_logs
COPY dataset/minimal ./dataset/minimal
COPY test/online_server_test ./test/online_server_test
COPY test/env_test ./test/env_test
COPY test/skycausal ./test/skycausal

# ---------- 4) 默认命令 ----------
CMD ["uv", "run", "--frozen", "--no-dev", "python", "-u", "sim_server.py"]
