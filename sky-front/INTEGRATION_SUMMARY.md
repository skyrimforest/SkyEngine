# Sky-Render 组件集成总结

## 概述
已成功将 sky-render 项目中的工厂可视化组件集成到 sky-front 项目中，作为工厂模拟的基础。

## 集成的组件和文件

### 1. Vue 组件 (Components)
- **ControlPanel.vue** - 控制面板组件，提供播放控制、时间轴控制和实时状态显示
- **FactoryVisualization.vue** - Canvas 绘制的工厂可视化组件，支持缩放和平移
- **FactoryPlayerSSE.vue** - 完整的工厂仿真播放器，集成 ControlPanel 和 FactoryVisualization

位置: `src/components/`

### 2. Composable (可组合函数)
- **useFactoryAnimation.js** - 处理 SSE 通信、Game Loop 和平滑动画的可组合函数

位置: `src/composables/`

### 3. Pinia Store (状态管理)
- **factory.js** - 整合了两个功能：
  - 工厂列表管理（从原 sky-front）
  - 工厂仿真动画播放状态（从 sky-render）

位置: `src/stores/`

关键方法:
- `loadData(data)` - 加载历史帧数据
- `loadCommandQueue(queue)` - 加载命令队列进行仿真
- `togglePlay()` - 播放/暂停控制
- `setIndex(index)` - 设置当前帧
- `nextStep()` - 前进一帧
- `reset()` - 重置播放状态

### 4. 视图组件 (Views)
- **FactoryView.vue** - 主工厂视图，提供工厂选择和进入界面，现已使用 FactoryPlayerSSE
- **FactoryManage.vue** - 简化为直接使用 FactoryPlayerSSE 组件
- **GridFactoryManage.vue** - 简化为直接使用 FactoryPlayerSSE 组件

## 核心特性

### 动画系统
- **Game Loop + Lerp 插值**: 提供平滑的 AGV 移动动画
- **插值因子**: 可配置的平滑程度（默认 0.15）
- **呼吸效果**: 工作中的机器显示呼吸效果

### 播放控制
- 播放/暂停按钮
- 时间轴滑块（支持拖拽）
- 进度百分比显示
- 自动播放和手动控制

### 可视化
- Canvas 绘制的高性能渲染
- 支持缩放（鼠标滚轮）
- 支持平移（鼠标拖拽）
- 网格、区域、机器、路由点、AGV 等元素绘制

### 实时状态面板
显示:
- 当前时间步
- 活跃 AGV 数量
- 工作机器数量
- 故障机器数量
- 活跃任务数量

## 使用示例

### 1. 加载命令队列进行仿真
```javascript
import { useFactoryStore } from '@/stores/factory'

const store = useFactoryStore()

const testCase = [
  { x: 5, y: 2, label: "初始上货", wait: 1000 },
  { x: 8, y: 4, label: "到达工作台", wait: 800 },
  { x: 5, y: 2, label: "返回", wait: 0 }
]

store.loadCommandQueue(testCase)
store.togglePlay() // 开始播放
```

### 2. 加载历史帧数据
```javascript
const historyData = [
  {
    env_timeline: 1,
    grid_state: { positions_xy: [[5, 2]], is_active: [true] },
    machines: [],
    active_transfers: []
  },
  // ... 更多帧
]

store.loadData(historyData)
```

## 架构图

```
FactoryView.vue (主入口)
  └─ FactoryPlayerSSE.vue (仿真播放器)
      ├─ ControlPanel.vue (控制面板)
      │   └─ useFactoryStore() (读取状态)
      └─ FactoryVisualization.vue (可视化)
          ├─ useFactoryStore() (读取状态)
          └─ Canvas 渲染 (AGV, 机器, 路由点等)
```

## 配置和扩展

### 拓扑配置示例
```javascript
const topologyConfig = {
  zones: [
    { id: "zone_pickup", area: { x: 1, y: 2, w: 3, h: 10 }, type: "restricted", color: "rgba(...)" }
  ],
  machines: {
    TABLE_1: { id: "TABLE_1", name: "作业台 01", location: [8, 5], size: [2, 6], status: 'WORKING' }
  },
  waypoints: {
    AGV_LOAD: { location: [5, 2], type: 'dock', name: '上货' }
  }
}
```

### 动画配置
编辑 `useFactoryAnimation.js` 中的 `animationConfig`:
```javascript
const animationConfig = {
  lerpFactor: 0.1,           // 插值因子（越小越平滑）
  breathingSpeed: 0.05,      // 呼吸效果速度
  breathingAmplitude: 0.15   // 呼吸振幅
}
```

## 依赖关系
- Vue 3.5+
- Pinia 3.0+
- 无其他第三方库依赖（canvas 使用原生 API）

## 下一步建议

1. **后端集成**: 连接真实的 SSE 或 WebSocket 数据源
2. **配置管理**: 从服务器加载工厂拓扑配置
3. **导出功能**: 支持导出仿真结果和报告
4. **性能优化**: 对于大规模 AGV 或长时间仿真，考虑优化渲染
5. **功能扩展**: 添加更多图表、统计和分析功能

## 注意事项

- FactoryPlayerSSE 组件要求 store 中有 `currentState` 和 `isPlaying` 等属性
- Canvas 渲染依赖于正确的网格配置和坐标系
- 建议在实际使用前配置合适的拓扑结构和动画参数
