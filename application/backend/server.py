"""
FastAPI SSE 服务器，提供环境状态和性能指标实时推送
"""

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import json

# Import factory proxies
from application.backend.core.GridFactory import GridFactoryProxy, FactoryConfig
from application.backend.core.StaticFactoryProxy import StaticFactoryProxy

app = FastAPI()

# 存储当前加载的配置
current_config = None

# 存储当前的工厂代理实例
current_factory_proxy: GridFactoryProxy | StaticFactoryProxy | None = None

# 存储当前的工厂类型
current_factory_type: str = "static"  # "static" or "grid"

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
        if current_factory_proxy is None:
            yield format_sse_message("environment", {"status": "no_factory"})
            return
        
        while True:
            try:
                # 从工厂代理获取状态快照
                state = await current_factory_proxy.get_state_snapshot()
                yield format_sse_message("environment", state)
                await asyncio.sleep(0.1)  # 快速轮询以获取实时更新
            except Exception as e:
                yield format_sse_message("environment", {"status": "error", "message": str(e)})
                break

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
        if current_factory_proxy is None:
            yield format_sse_message("state", {"status": "no_factory"})
            return
        
        while True:
            try:
                # 从工厂代理获取状态快照
                state = await current_factory_proxy.get_state_snapshot()
                yield format_sse_message("state", state)
                await asyncio.sleep(0.1)
            except Exception as e:
                yield format_sse_message("state", {"status": "error", "message": str(e)})
                break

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
        if current_factory_proxy is None:
            yield format_sse_message("metrics", {"status": "no_factory"})
            return
        
        while True:
            try:
                # 从工厂代理获取指标快照
                metrics = await current_factory_proxy.get_metrics_snapshot()
                yield format_sse_message("metrics", metrics)
                await asyncio.sleep(0.1)
            except Exception as e:
                yield format_sse_message("metrics", {"status": "error", "message": str(e)})
                break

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
        if current_factory_proxy is None:
            yield format_sse_message("control", {"status": "no_factory"})
            return
        
        while True:
            try:
                # 从工厂代理获取控制状态
                status = await current_factory_proxy.get_control_status()
                yield format_sse_message("control", status)
                await asyncio.sleep(0.5)  # 控制状态更新频率较低
            except Exception as e:
                yield format_sse_message("control", {"status": "error", "message": str(e)})
                break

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
    return {"message": "Welcome to the SkyEngine SSE Server"}


@app.post("/factory/config/upload")
async def upload_factory_config(filename: str = None, config: dict = None):
    """上传工厂配置端点"""
    global current_config, current_factory_proxy, current_factory_type

    try:
        if not config:
            return {"status": "error", "message": "配置数据不能为空"}

        # 保存配置到全局变量
        current_config = config

        # 清理之前的工厂代理实例（动态切换）
        if current_factory_proxy is not None:
            print(f"🧹 清理之前的工厂代理实例...")
            await current_factory_proxy.cleanup()
            current_factory_proxy = None

        # 创建新的工厂代理实例
        print(f"✅ 创建新的工厂代理实例: {filename or '未命名'}")
        print(f"配置内容: {json.dumps(config, ensure_ascii=False, indent=2)}")
        
        # 根据配置类型创建对应的工厂代理
        factory_type = config.get("factory_type", "static")
        if factory_type == "grid":
            current_factory_proxy = GridFactoryProxy()
            current_factory_type = "grid"
        else:
            current_factory_proxy = StaticFactoryProxy()
            current_factory_type = "static"
        
        # 初始化工厂
        await current_factory_proxy.initialize()

        return {
            "status": "ok",
            "message": "Factory configuration uploaded and initialized successfully",
            "config_id": config.get("id", "unknown"),
            "config_name": config.get("name", "unnamed"),
            "factory_type": factory_type,
        }
    except Exception as e:
        print(f"❌ 配置上传失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


@app.post("/factory/switch")
async def switch_factory(factory_id: str = None):
    """
    切换工厂代理
    
    Args:
        factory_id: 工厂ID (packet_factory, grid_factory, huadong_center, southwest_logistics)
    """
    global current_factory_proxy, current_factory_type, current_config

    try:
        if not factory_id:
            return {"status": "error", "message": "工厂ID不能为空"}

        # 前端定义的工厂列表
        factory_map = {
            "packet_factory": "static",
            "grid_factory": "grid",
            "huadong_center": "static",
            "southwest_logistics": "static",
        }
        
        # 获取工厂类型
        factory_type = factory_map.get(factory_id, "static")
        
        # 如果工厂类型相同，不需要切换
        if current_factory_type == factory_type:
            return {
                "status": "ok",
                "message": f"Factory already switched to {factory_id}",
                "factory_type": factory_type,
            }
        
        # 清理之前的工厂代理实例
        if current_factory_proxy is not None:
            print(f"🧹 清理之前的工厂代理实例 (type: {current_factory_type})...")
            await current_factory_proxy.cleanup()
            current_factory_proxy = None
        
        # 创建新的工厂代理实例
        print(f"✅ 切换到工厂: {factory_id} (type: {factory_type})")
        
        if factory_type == "grid":
            current_factory_proxy = GridFactoryProxy()
            # 使用默认配置或从current_config加载
            if current_config:
                current_factory_proxy.set_config(current_config)
        else:
            current_factory_proxy = StaticFactoryProxy()
        
        current_factory_type = factory_type
        
        # 初始化工厂
        await current_factory_proxy.initialize()

        return {
            "status": "ok",
            "message": f"Factory switched to {factory_id} successfully",
            "factory_id": factory_id,
            "factory_type": factory_type,
        }
    except Exception as e:
        print(f"❌ 工厂切换失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


@app.get("/factory/control/reset")
async def reset_factory_control():
    """重置工厂控制端点"""
    global current_factory_proxy

    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}

    try:
        await current_factory_proxy.reset()
        return {"message": "Factory control reset successfully"}
    except Exception as e:
        print(f"❌ 重置失败: {str(e)}")
        return {"status": "error", "message": str(e)}

@app.post("/factory/control/switch")
async def switch_factory_proxy():
    """切换场景端点"""
    global current_factory_proxy
    pass


@app.get("/factory/control/play")
async def play_factory_control():
    """播放/启动工厂控制端点"""
    global current_factory_proxy

    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}

    try:
        await current_factory_proxy.start()
        return {"message": "Factory control started successfully"}
    except Exception as e:
        print(f"❌ 启动失败: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.get("/factory/control/pause")
async def pause_factory_control():
    """暂停工厂控制端点"""
    global current_factory_proxy

    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}

    try:
        await current_factory_proxy.pause()
        return {"message": "Factory control paused successfully"}
    except Exception as e:
        print(f"❌ 暂停失败: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.get("/factory/control/state")
async def get_factory_control_state():
    """获取工厂控制状态端点"""
    global current_factory_proxy

    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}

    try:
        status = await current_factory_proxy.get_control_status()
        return {"status": "ok", "data": status}
    except Exception as e:
        print(f"❌ 获取状态失败: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "ok"}




@app.get("/scenario/status")
async def scenario_status():
    """场景状态端点"""
    global current_factory_proxy

    if current_factory_proxy is None:
        return {"scenario": "no_factory"}
    
    return {
        "scenario": "ok",
        "status": current_factory_proxy.status.value,
        "current_step": current_factory_proxy.current_step,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
