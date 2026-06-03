#!/usr/bin/env python3
"""
SkyEngine 稳定性测试 03 — Docker 镜像构建测试

运行环境: 宿主机 (本脚本调用 docker compose build，不依赖 Python 第三方包)

按依赖顺序构建所有 Docker 镜像并验证:
  1. MAPF base -> astar / lacam / pibt  (gpt 独立构建)
  2. FJSP base -> pso / best / de       (drl 独立构建)
  3. SkyEngine engine
  4. 验证所有镜像已注册到本地 Docker

前置条件:
  - Docker daemon 运行中
  - MAPF 和 FJSP 仓库位于 SkyEngine 同级目录 (~/project/finalpro/MAPF, ~/project/finalpro/FJSP)
  - 需在 test 01 / 02 之前运行

用法:
    cd ~/project/finalpro/SkyEngine/
    python test/system_stable_test/skytest03_system_build.py
    python test/system_stable_test/skytest03_system_build.py --only engine
    python test/system_stable_test/skytest03_system_build.py --only mapf
    python test/system_stable_test/skytest03_system_build.py --skip-gpu   # 跳过需要 GPU 的镜像 (gpt, drl)
    python test/system_stable_test/skytest03_system_build.py --verify     # 只验证不构建
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKYENGINE_DIR = PROJECT_ROOT
MAPF_DIR = Path(os.getenv("MAPF_DIR", PROJECT_ROOT.parent / "MAPF"))
FJSP_DIR = Path(os.getenv("FJSP_DIR", PROJECT_ROOT.parent / "FJSP"))

# ---------------------------------------------------------------------------
# 镜像定义 (构建顺序)
# ---------------------------------------------------------------------------
IMAGE_TAG = "test"

def _img(name: str) -> str:
    return f"{name}:{IMAGE_TAG}"

# 每个 entry: (image_name, build_context, dockerfile_path, depends_on, needs_gpu)
BUILD_PLAN = {
    "mapf": [
        {
            "image": _img("skyengine-mapf-base"),
            "context": str(MAPF_DIR),
            "dockerfile": "dockerfiles/mapf.dockerfile",
            "compose_service": "base",
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-mapf-astar"),
            "context": str(MAPF_DIR),
            "dockerfile": "dockerfiles/astar.dockerfile",
            "compose_service": "astar",
            "depends": _img("skyengine-mapf-base"),
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-mapf-gpt"),
            "context": str(MAPF_DIR),
            "dockerfile": "dockerfiles/gpt.dockerfile",
            "compose_service": "gpt",
            "depends": None,
            "needs_gpu": True,
        },
        {
            "image": _img("skyengine-mapf-lacam"),
            "context": str(MAPF_DIR),
            "dockerfile": "dockerfiles/lacam.dockerfile",
            "compose_service": "lacam",
            "depends": _img("skyengine-mapf-base"),
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-mapf-pibt"),
            "context": str(MAPF_DIR),
            "dockerfile": "dockerfiles/pibt.dockerfile",
            "compose_service": "pibt",
            "depends": _img("skyengine-mapf-base"),
            "needs_gpu": False,
        },
    ],
    "fjsp": [
        {
            "image": _img("skyengine-fjsp-base"),
            "context": str(FJSP_DIR),
            "dockerfile": "dockerfiles/fjsp.dockerfile",
            "compose_service": "base",
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-fjsp-pso"),
            "context": str(FJSP_DIR),
            "dockerfile": "dockerfiles/pso.dockerfile",
            "compose_service": "pso",
            "depends": _img("skyengine-fjsp-base"),
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-fjsp-best"),
            "context": str(FJSP_DIR),
            "dockerfile": "dockerfiles/best.dockerfile",
            "compose_service": "best",
            "depends": _img("skyengine-fjsp-base"),
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-fjsp-de"),
            "context": str(FJSP_DIR),
            "dockerfile": "dockerfiles/de.dockerfile",
            "compose_service": "de",
            "depends": _img("skyengine-fjsp-base"),
            "needs_gpu": False,
        },
        {
            "image": _img("skyengine-fjsp-drl"),
            "context": str(FJSP_DIR),
            "dockerfile": "dockerfiles/drl.dockerfile",
            "compose_service": "drl",
            "depends": None,
            "needs_gpu": True,
        },
    ],
    "engine": [
        {
            "image": _img("skyengine"),
            "context": str(SKYENGINE_DIR),
            "dockerfile": "dockerfile",
            "compose_service": "engine",
            "needs_gpu": False,
        },
    ],
}

ALL_IMAGES = []
for group in BUILD_PLAN.values():
    ALL_IMAGES.extend(group)


# ---------------------------------------------------------------------------
# 结果收集
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self):
        self.results = []

    def record(self, name, status, detail="", elapsed=0.0):
        self.results.append((name, status, detail, elapsed))
        tag = {"PASS": "OK", "FAIL": "XX", "SKIP": "--"}.get(status, "??")
        line = f"  [{tag}] {name}"
        if elapsed > 0:
            line += f"  ({elapsed:.1f}s)"
        if detail:
            line += f"  {detail}"
        print(line)

    def summary(self) -> bool:
        counts = {}
        for _, status, _, _ in self.results:
            counts[status] = counts.get(status, 0) + 1

        print("\n" + "=" * 72)
        print("  SkyTest 03 — Docker 镜像构建测试  结果汇总")
        print("=" * 72)
        for name, status, detail, elapsed in self.results:
            tag = {"PASS": "OK", "FAIL": "XX", "SKIP": "--"}.get(status, "??")
            line = f"  [{tag}] {name}"
            if elapsed > 0:
                line += f"  ({elapsed:.1f}s)"
            print(line)

        print("-" * 72)
        total = sum(counts.values())
        parts = [f"{k}={v}" for k, v in sorted(counts.items())]
        print(f"  Total={total}  " + "  ".join(parts))
        print("=" * 72)
        return counts.get("FAIL", 0) == 0


# ---------------------------------------------------------------------------
# Docker 操作
# ---------------------------------------------------------------------------
def docker_image_exists(image: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
    )
    return result.returncode == 0


def build_via_compose(ctx: str, service: str, timeout: int = 600) -> subprocess.CompletedProcess:
    """通过 docker compose build 构建指定 service"""
    return subprocess.run(
        ["docker", "compose", "build", service],
        cwd=ctx,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def build_via_docker(ctx: str, dockerfile: str, tag: str, timeout: int = 600) -> subprocess.CompletedProcess:
    """通过 docker build 构建"""
    return subprocess.run(
        ["docker", "build", "-t", tag, "-f", dockerfile, "."],
        cwd=ctx,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# 测试逻辑
# ---------------------------------------------------------------------------
def check_docker_available(r: Reporter) -> bool:
    """检查 Docker 是否可用"""
    try:
        result = subprocess.run(["docker", "--version"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            r.record("Docker 可用", "PASS", result.stdout.strip())
            return True
        else:
            r.record("Docker 可用", "FAIL", "docker --version 返回非零")
            return False
    except FileNotFoundError:
        r.record("Docker 可用", "FAIL", "docker 命令未找到")
        return False
    except Exception as e:
        r.record("Docker 可用", "FAIL", str(e))
        return False


def check_context_dirs(r: Reporter) -> bool:
    """检查构建上下文目录存在"""
    dirs = {
        "SkyEngine": SKYENGINE_DIR,
        "MAPF": MAPF_DIR,
        "FJSP": FJSP_DIR,
    }
    all_ok = True
    for name, path in dirs.items():
        if path.is_dir():
            r.record(f"目录存在: {name}", "PASS", str(path))
        else:
            r.record(f"目录存在: {name}", "FAIL", f"{path} 不存在")
            all_ok = False
    return all_ok


def _retag_image(target_tag: str) -> bool:
    """compose build 产出 :latest 标签，retag 为目标标签。返回是否成功。"""
    latest = target_tag.rsplit(":", 1)[0] + ":latest"
    if latest == target_tag:
        return docker_image_exists(target_tag)
    if docker_image_exists(latest):
        result = subprocess.run(["docker", "tag", latest, target_tag],
                                capture_output=True)
        return result.returncode == 0
    return False


def build_image(r: Reporter, entry: dict, skip_gpu: bool, build_timeout: int = 600):
    """构建单个镜像"""
    image = entry["image"]
    ctx = entry["context"]
    df = entry["dockerfile"]
    service = entry["compose_service"]
    needs_gpu = entry.get("needs_gpu", False)

    if skip_gpu and needs_gpu:
        r.record(image, "SKIP", "(GPU image, --skip-gpu)")
        return

    # 检查依赖镜像
    dep = entry.get("depends")
    if dep and not docker_image_exists(dep):
        r.record(image, "FAIL", f"依赖镜像 {dep} 不存在")
        return

    # 检查 Dockerfile 存在
    df_path = Path(ctx) / df
    if not df_path.exists():
        r.record(image, "FAIL", f"Dockerfile 不存在: {df_path}")
        return

    t0 = time.time()
    try:
        # 优先用 docker compose build (利用 compose 中的 build 配置)
        compose_file = Path(ctx) / "docker-compose.yaml"
        if compose_file.exists():
            result = build_via_compose(ctx, service, build_timeout)
        else:
            result = build_via_docker(ctx, df, image, build_timeout)

        elapsed = round(time.time() - t0, 1)

        if result.returncode != 0:
            # 取最后几行错误
            err_lines = result.stderr.strip().splitlines()[-5:]
            r.record(image, "FAIL", "\n".join(err_lines), elapsed)
        elif docker_image_exists(image):
            r.record(image, "PASS", f"built via {'compose' if compose_file.exists() else 'docker'}", elapsed)
        else:
            # compose build 产出 :latest，需要 retag
            if _retag_image(image) and docker_image_exists(image):
                r.record(image, "PASS", f"built via compose + retagged", elapsed)
            else:
                r.record(image, "FAIL", "构建成功但镜像未注册", elapsed)

    except subprocess.TimeoutExpired:
        elapsed = round(time.time() - t0, 1)
        r.record(image, "FAIL", "构建超时 (600s)", elapsed)
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        r.record(image, "FAIL", str(e), elapsed)


def verify_images(r: Reporter, images: list[dict]):
    """验证所有镜像已存在"""
    print("\n>>> 验证镜像注册")
    for entry in images:
        image = entry["image"]
        if docker_image_exists(image):
            r.record(image, "PASS", "exists")
        else:
            r.record(image, "FAIL", "镜像不存在")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SkyEngine 稳定性测试 03 — Docker 镜像构建")
    parser.add_argument("--only", nargs="+", choices=["mapf", "fjsp", "engine"],
                        help="只构建指定组")
    parser.add_argument("--skip-gpu", action="store_true",
                        help="跳过需要 GPU 的镜像 (gpt, drl)")
    parser.add_argument("--verify", action="store_true",
                        help="只验证镜像是否存在，不构建")
    parser.add_argument("--timeout", type=int, default=1200,
                        help="单次构建超时 (秒, 默认 1200)")
    args = parser.parse_args()

    groups = args.only or ["mapf", "fjsp", "engine"]
    build_timeout = args.timeout

    print("=" * 72)
    print("  SkyTest 03 — Docker 镜像构建测试")
    print("=" * 72)
    print(f"  Groups:    {groups}")
    print(f"  Skip GPU:  {args.skip_gpu}")
    print(f"  Verify:    {args.verify}")
    print(f"  Timeout:   {build_timeout}s / build")
    print(f"  SkyEngine: {SKYENGINE_DIR}")
    print(f"  MAPF:      {MAPF_DIR}")
    print(f"  FJSP:      {FJSP_DIR}")

    r = Reporter()

    # Phase 0: 前置检查
    print("\n>>> Phase 0: 前置检查")
    if not check_docker_available(r):
        r.summary()
        sys.exit(1)
    if not check_context_dirs(r):
        r.summary()
        sys.exit(1)

    # 收集要处理的镜像
    plan = []
    for group in groups:
        if group in BUILD_PLAN:
            plan.extend(BUILD_PLAN[group])

    if args.verify:
        # 只验证
        verify_images(r, plan)
    else:
        # Phase 1-N: 按顺序构建
        for group in groups:
            if group not in BUILD_PLAN:
                continue
            print(f"\n>>> 构建 {group.upper()} 镜像")
            for entry in BUILD_PLAN[group]:
                build_image(r, entry, args.skip_gpu, build_timeout)

        # Final: 验证
        verify_images(r, plan)

    ok = r.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
