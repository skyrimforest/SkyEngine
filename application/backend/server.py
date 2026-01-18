"""
FastAPI SSE 服务器，提供环境状态和性能指标实时推送
"""

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import random

app = FastAPI()

# 存储当前加载的配置
current_config = None

# 添加CORS中间件，支持前端跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ 工具函数 ============
def format_sse_message(event_name: str, data: dict) -> str:
    """格式化SSE消息"""
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ============ 路由函数 ============
@app.get("/stream/environment")
async def stream_environment():
    """
    SSE路由：推送环境状态（AGV位置 + 机器状态）
    """

    async def generate():
        for step in range(55):
            # 生成环境数据
            agv_data = FactorySimulator.generate_agv_data(step)
            machine_data = FactorySimulator.generate_machine_states(step)
            event_data = FactorySimulator.get_events(step)

            # 构建环境快照
            snapshot = {
                "timestamp": f"T+{step}s",
                "grid_state": {
                    "positions_xy": [[agv["x"], agv["y"]] for agv in agv_data],
                    "is_active": [agv["active"] for agv in agv_data],
                },
                "machines": machine_data,
                "active_transfers": [],
                "event": event_data,  # 同时推送事件信息
            }

            # 发送SSE消息
            yield format_sse_message("environment", snapshot)
            await asyncio.sleep(1.5)  # 模拟1.5秒的时间间隔

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# 工厂状态流（简化路由，不使用 factory_id）
@app.get("/stream/state")
async def stream_state():
    """
    工厂状态流 SSE 端点
    """

    async def generate():
        for step in range(55):
            # 生成环境数据
            agv_data = FactorySimulator.generate_agv_data(step)
            machine_data = FactorySimulator.generate_machine_states(step)
            event_data = FactorySimulator.get_events(step)

            # 构建环境快照
            snapshot = {
                "timestamp": f"T+{step}s",
                "grid_state": {
                    "positions_xy": [[agv["x"], agv["y"]] for agv in agv_data],
                    "is_active": [agv["active"] for agv in agv_data],
                },
                "machines": machine_data,
                "active_transfers": [],
                "event": event_data,
            }

            # 发送SSE消息
            yield format_sse_message("environment", snapshot)
            await asyncio.sleep(1.5)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# 工厂指标流（简化路由，不使用 factory_id）
@app.get("/stream/metrics")
async def stream_metrics():
    """
    工厂指标流 SSE 端点
    """

    async def generate():
        for step in range(55):
            # 生成指标数据
            metrics = FactorySimulator.generate_metrics_data(step)

            # 发送SSE消息
            yield format_sse_message("metrics", metrics)
            await asyncio.sleep(1.5)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# 工厂控制流（简化路由，不使用 factory_id）
@app.get("/stream/control")
async def stream_control():
    """
    工厂控制流 SSE 端点
    """

    async def generate():
        # 推送控制相关的初始状态
        yield format_sse_message("control", {"status": "ready"})
        await asyncio.sleep(1.5)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/factory")
async def factory():
    """根端点，简单欢迎信息"""
    return {"message": "Welcome to the SkyEngineTest SSE Server"}


@app.post("/factory/config/upload")
async def upload_factory_config(filename: str = None, config: dict = None):
    """上传工厂配置端点"""
    global current_config

    try:
        if not config:
            return {"status": "error", "message": "配置数据不能为空"}

        # 保存配置到全局变量
        current_config = config

        # 可以在这里添加持久化逻辑（保存到文件或数据库）
        print(f"✅ 收到配置上传: {filename or '未命名'}")
        print(f"配置内容: {json.dumps(config, ensure_ascii=False, indent=2)}")

        return {
            "status": "ok",
            "message": "Factory configuration uploaded successfully",
            "config_id": config.get("id", "unknown"),
            "config_name": config.get("name", "unnamed"),
        }
    except Exception as e:
        print(f"❌ 配置上传失败: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.get("/factory/control/reset")
async def reset_factory_control():
    """重置工厂控制端点"""
    # todo : 需要实现实际的控制重置逻辑
    return {"message": "Factory control reset successfully"}


@app.get("/factory/control/play")
async def play_factory_control():
    """播放工厂控制端点"""
    # todo : 需要实现实际的控制播放逻辑
    return {"message": "Factory control played successfully"}


@app.get("/factory/control/state")
async def get_factory_control_state():
    """获取工厂控制状态端点"""
    # todo : 需要实现实际的控制状态获取逻辑
    return {"message": "Factory control state retrieved successfully"}


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "ok"}


@app.get("/scenario/status")
async def scenario_status():
    """场景状态端点"""
    # todo : 需要根据实际场景状态返回信息
    return {"scenario": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
