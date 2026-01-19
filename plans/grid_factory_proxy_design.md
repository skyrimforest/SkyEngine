# GridFactory Proxy Service Layer Design

## Overview

This document outlines the design for implementing a proxy service layer for managing GridFactory instances. The proxy layer acts as an intermediary between the frontend/server and the factory execution environment, providing lifecycle management and control operations.

## Architecture

```mermaid
graph TB
    subgraph Frontend
        FE[Frontend Client]
    end

    subgraph Server
        API[FastAPI Server]
        CTRL[/Control Stream/]
        STATE[/State Stream/]
        METRICS[/Metrics Stream/]
    end

    subgraph ProxyLayer
        PROXY[GridFactoryProxy]
        CFG[ConfigLoader]
        ASYNC[AsyncFactoryRunner]
    end

    subgraph FactoryComponents
        ENV[GridFactoryEnv]
        COORD[Coordinator]
        SOLVERS[Solvers]
        METRIC[MetricsMonitors]
    end

    FE -->|Config Upload| API
    API -->|Create/Load| PROXY
    PROXY --> CFG
    PROXY --> ASYNC
    ASYNC --> ENV
    ASYNC --> COORD
    COORD --> SOLVERS
    ENV --> METRIC

    API -->|Control Commands| PROXY
    PROXY -->|Start/Pause/Reset| ASYNC

    API -->|SSE Stream| CTRL
    API -->|SSE Stream| STATE
    API -->|SSE Stream| METRICS

    PROXY -->|Real-time Data| CTRL
    PROXY -->|Real-time Data| STATE
    PROXY -->|Real-time Data| METRICS

    style PROXY fill:#f9f,stroke:#333,stroke-width:4px
    style ASYNC fill:#bbf,stroke:#333,stroke-width:2px
```

## Class Design: GridFactoryProxy

### Core Responsibilities

1. **Configuration Management**: Load factory configuration from files
2. **Factory Lifecycle**: Create, initialize, and destroy factory instances
3. **Async Execution**: Manage async factory execution with interference capability
4. **Control Operations**: Start, pause, reset factory execution
5. **State Streaming**: Provide real-time factory state for SSE streams
6. **Metrics Streaming**: Provide real-time metrics (interface reserved)

### Class Structure

```python
class GridFactoryProxy:
    """
    Proxy service layer for managing GridFactory instances.
    
    Manages a single factory instance with async execution capability,
    providing control operations and real-time data streaming.
    """
    
    # Configuration
    config: FactoryConfig  # Loaded from config file
    
    # Factory Components
    env: GridFactoryEnv | None
    coordinator: Coordinator | None
    
    # Execution State
    _is_running: bool
    _is_paused: bool
    _execution_task: asyncio.Task | None
    _stop_event: asyncio.Event
    
    # Data Streaming
    _state_queue: asyncio.Queue
    _metrics_queue: asyncio.Queue
    
    # Metrics (reserved interfaces)
    _metrics_monitors: List[BaseMetricsMonitor]
```

### Configuration Structure

```python
class FactoryConfig(BaseModel):
    """Factory configuration loaded from config file"""
    
    # Grid Configuration
    num_agents: int = 4
    grid_size: int = 8
    density: float = 0.1
    seed: int = 42
    max_episode_steps: int = 256
    obs_radius: int = 5
    
    # Machine Configuration
    num_machines: int = 8
    machine_strategy: str = "random"
    machine_zones: int = 4
    grid_spacing: int = 5
    
    # Job Configuration
    num_jobs: int = 6
    min_ops_per_job: int = 2
    max_ops_per_job: int = 3
    min_proc_time: int = 2
    max_proc_time: int = 7
    machine_choices: int = 2
    
    # Solver Configuration
    job_solver: str = "greedy"
    route_solver: str = "astar"
    assigner: str = "random"
    
    # Execution Configuration
    step_interval: float = 1.5  # seconds between steps
```

### Key Methods

#### Configuration Methods

```python
def load_config_from_file(config_path: str) -> FactoryConfig:
    """Load factory configuration from YAML/JSON file"""
    
def set_config(self, config: FactoryConfig | dict):
    """Set factory configuration (from frontend upload)"""
```

#### Lifecycle Methods

```python
async def initialize(self):
    """Initialize factory environment and components"""
    
async def cleanup(self):
    """Cleanup factory resources and stop execution"""
```

#### Control Methods

```python
async def start(self):
    """Start/resume factory execution"""
    
async def pause(self):
    """Pause factory execution"""
    
async def reset(self):
    """Reset factory to initial state"""
    
async def stop(self):
    """Stop factory execution completely"""
```

#### Execution Methods

```python
async def _run_factory(self):
    """Main async factory execution loop"""
    
async def _step_factory(self):
    """Execute single factory step"""
```

#### Streaming Methods

```python
async def get_state_snapshot(self) -> dict:
    """Get current factory state for SSE stream"""
    
async def get_metrics_snapshot(self) -> dict:
    """Get current metrics for SSE stream (reserved)"""
    
async def get_control_status(self) -> dict:
    """Get current control status"""
```

#### Metrics Interface (Reserved)

```python
def _setup_metrics_monitors(self):
    """Setup metrics monitors (reserved for future implementation)"""
    
def _collect_metrics(self):
    """Collect metrics from factory (reserved)"""
```

## Execution Flow

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant API as Server API
    participant PROXY as GridFactoryProxy
    participant ASYNC as AsyncRunner
    participant ENV as GridFactoryEnv
    participant COORD as Coordinator

    FE->>API: Upload Config
    API->>PROXY: set_config(config)
    PROXY->>PROXY: Load config from file
    PROXY->>PROXY: initialize()

    FE->>API: Start Factory
    API->>PROXY: start()
    PROXY->>ASYNC: _run_factory()
    
    loop Factory Execution
        ASYNC->>COORD: decide(obs)
        COORD->>ASYNC: actions
        ASYNC->>ENV: step(actions)
        ENV->>ASYNC: obs, rewards, info
        ASYNC->>PROXY: Update state queue
        ASYNC->>ASYNC: sleep(step_interval)
    end

    FE->>API: Request State Stream
    API->>PROXY: get_state_snapshot()
    PROXY->>API: state_data
    API->>FE: SSE Stream

    FE->>API: Pause
    API->>PROXY: pause()
    PROXY->>ASYNC: Set pause flag
    ASYNC->>ASYNC: Wait for resume

    FE->>API: Reset
    API->>PROXY: reset()
    PROXY->>ENV: reset()
    PROXY->>ASYNC: Restart execution
```

## Server Integration

### Dynamic Factory Switching

```python
# In server.py
current_factory_proxy: GridFactoryProxy | None = None

@app.post("/factory/config/upload")
async def upload_factory_config(config: dict):
    """Upload and create new factory proxy"""
    global current_factory_proxy
    
    # Cleanup existing factory
    if current_factory_proxy is not None:
        await current_factory_proxy.cleanup()
    
    # Create new proxy
    current_factory_proxy = GridFactoryProxy()
    current_factory_proxy.set_config(config)
    await current_factory_proxy.initialize()
    
    return {"status": "ok"}

@app.get("/factory/control/start")
async def start_factory():
    """Start factory execution"""
    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}
    
    await current_factory_proxy.start()
    return {"status": "ok"}

@app.get("/factory/control/pause")
async def pause_factory():
    """Pause factory execution"""
    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}
    
    await current_factory_proxy.pause()
    return {"status": "ok"}

@app.get("/factory/control/reset")
async def reset_factory():
    """Reset factory"""
    if current_factory_proxy is None:
        return {"status": "error", "message": "No factory loaded"}
    
    await current_factory_proxy.reset()
    return {"status": "ok"}
```

### SSE Stream Integration

```python
@app.get("/stream/state")
async def stream_state():
    """Factory state stream"""
    async def generate():
        if current_factory_proxy is None:
            yield format_sse_message("state", {"status": "no_factory"})
            return
        
        while True:
            state = await current_factory_proxy.get_state_snapshot()
            yield format_sse_message("state", state)
            await asyncio.sleep(0.1)  # Fast polling for real-time updates
    
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.get("/stream/metrics")
async def stream_metrics():
    """Factory metrics stream (reserved)"""
    async def generate():
        if current_factory_proxy is None:
            yield format_sse_message("metrics", {"status": "no_factory"})
            return
        
        while True:
            metrics = await current_factory_proxy.get_metrics_snapshot()
            yield format_sse_message("metrics", metrics)
            await asyncio.sleep(0.1)
    
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.get("/stream/control")
async def stream_control():
    """Factory control status stream"""
    async def generate():
        if current_factory_proxy is None:
            yield format_sse_message("control", {"status": "no_factory"})
            return
        
        while True:
            status = await current_factory_proxy.get_control_status()
            yield format_sse_message("control", status)
            await asyncio.sleep(0.5)
    
    return StreamingResponse(generate(), media_type="text/event-stream")
```

## Implementation Steps

1. **Create GridFactoryProxy class** in `SkyEngine/application/backend/core/GridFactory.py`
   - Define configuration structure
   - Implement initialization and cleanup
   - Implement control operations (start, pause, reset)
   - Implement async execution loop

2. **Integrate with server.py**
   - Add global factory proxy instance
   - Implement config upload endpoint
   - Implement control endpoints (start, pause, reset)
   - Update SSE streams to use proxy data

3. **Reserve metrics interfaces**
   - Add placeholder methods for metrics collection
   - Prepare for future MetricsMonitorFactory integration

## State Data Structure

```python
{
    "timestamp": int,  # Current step/timestamp
    "grid_state": {
        "positions_xy": List[List[int]],  # AGV positions
        "is_active": List[bool],  # AGV active status
    },
    "machines": List[dict],  # Machine states
    "active_transfers": List[dict],  # Active routing tasks
    "jobs": List[dict],  # Job states
    "agents": List[dict],  # AGV info with stats
}
```

## Metrics Data Structure (Reserved)

```python
{
    "step": int,
    "machine": {
        "data": List[float],  # Machine loads
        "labels": List[str],  # Machine IDs
    },
    "agv": {
        "data": List[float],  # AGV metrics
    },
    "job": {
        "data": List[float],  # Job metrics
    },
    "keyMetrics": {
        "efficiency": dict,
        "utilization": dict,
    },
}
```

## Control Status Structure

```python
{
    "status": str,  # "idle", "running", "paused", "stopped"
    "current_step": int,
    "total_steps": int,
    "config": dict,  # Current configuration summary
}
```
