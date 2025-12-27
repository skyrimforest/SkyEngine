# 快速开始指南 (Quick Start Guide)

## 🎯 目标
使用 sky-render 提供的控制面板和可视化框架作为工厂模拟的基础。

## ✨ 新的架构

原来的 `FactoryManage.vue` 和 `GridFactoryManage.vue` 都已升级为使用新的 `FactoryPlayerSSE` 组件。

```
工厂选择界面 (FactoryView)
        ↓
    工厂列表
        ↓
进入工厂 → FactoryPlayerSSE (统一的仿真播放器)
        ├─ ControlPanel (左侧控制面板)
        └─ FactoryVisualization (右侧 Canvas 可视化)
```

## 🚀 快速开始

### 1. 启动开发服务器
```bash
cd sky-front
npm install  # 如果需要
npm run dev
```

打开浏览器访问 `http://localhost:5174`

### 2. 进入工厂
- 点击任意工厂卡片进入
- 系统会自动加载 `FactoryPlayerSSE` 组件

### 3. 执行仿真
- 在控制面板中查看当前状态
- 点击播放按钮开始仿真
- 拖拽时间轴控制进度
- 点击重置按钮回到开始

## 📊 主要功能

### 控制面板 (ControlPanel)
位置: 左侧 340px 宽的固定面板

**主要控制:**
- ▶ 播放按钮 - 开始/暂停仿真
- ↻ 重置按钮 - 重置到第一步
- 时间轴滑块 - 手动选择当前步数

**实时显示:**
- 当前步数 (X/Y)
- 活跃 AGV 数量
- 工作机器数量
- 故障机器数量
- 活跃任务数量

### 可视化区域 (FactoryVisualization)
位置: 右侧 Canvas 区域

**显示内容:**
- 网格背景
- 限制区域（黄色斜线）
- 工作机器（蓝色矩形）
- 路由点（绿色圆点）
- AGV（红色圆点）

**交互方式:**
- 滚轮缩放
- 拖拽平移

## 💡 集成指南

### 为现有工厂类型加载仿真
编辑 `src/components/FactoryPlayerSSE.vue`:

```javascript
// 定义你的拓扑配置
const topologyConfig = {
  zones: [...],
  machines: {...},
  waypoints: {...}
}

// 定义你的测试案例
const myTestCase = [
  { x: 5, y: 2, label: "初始位置", wait: 1000 },
  { x: 8, y: 4, label: "到达工作台", wait: 800 }
]

// 加载数据
function loadMyScenario() {
  store.loadCommandQueue(myTestCase)
}
```

### 从后端加载数据
```javascript
// 方式 1: 加载历史帧
async function loadHistoricalData() {
  const response = await fetch('/api/simulation-history')
  const frames = await response.json()
  store.loadData(frames)
}

// 方式 2: 实时 SSE 流
function connectSSE() {
  const eventSource = new EventSource('/api/stream-state')
  eventSource.onmessage = (event) => {
    const state = JSON.parse(event.data)
    // 处理实时数据...
  }
}
```

## 🎨 自定义样式

### 修改面板宽度
文件: `src/components/FactoryPlayerSSE.vue`
```vue
<style scoped>
.panel-area {
  width: 340px;  /* 改为你需要的宽度 */
  /* ... */
}
</style>
```

### 修改网格配置
文件: `src/components/FactoryPlayerSSE.vue`
```javascript
const topologyConfig = {
  // 修改网格大小
  zones: [
    { area: { x: 1, y: 2, w: 3, h: 10 }, ... }  // 修改 w, h
  ],
  machines: {
    // 修改机器位置
    TABLE_1: { location: [8, 5], size: [2, 6], ... }  // 修改 location, size
  }
}
```

### 修改动画参数
文件: `src/composables/useFactoryAnimation.js`
```javascript
const animationConfig = {
  lerpFactor: 0.1,           // 越小越平滑（推荐 0.05-0.2）
  breathingSpeed: 0.05,      // 呼吸效果速度（推荐 0.02-0.1）
  breathingAmplitude: 0.15   // 呼吸振幅（推荐 0.1-0.3）
}
```

## 📈 性能优化建议

### 对于大规模仿真
- 增加 `lerpFactor` 值以减少插值计算
- 减少显示的 AGV 数量
- 使用 `requestAnimationFrame` 而不是 `setInterval`

### 对于长时间运行
- 实现数据分页加载
- 使用 Web Workers 处理数据
- 定期清理无用的历史数据

## 🔧 常见问题

### Q: 如何修改工厂类型对应的组件？
**A:** 编辑 `src/stores/factory.js` 中的 factories 列表，将 `component` 字段改为需要的组件名。不过推荐统一使用 `FactoryPlayerSSE`。

### Q: 如何添加新的工厂？
**A:** 在 `src/stores/factory.js` 的 factories 数组中添加新对象：
```javascript
{
  id: 'my_factory',
  name: '我的工厂',
  image: 'https://...',
  description: '描述',
  component: 'FactoryPlayerSSE'
}
```

### Q: 如何自定义 AGV 样式？
**A:** 编辑 `src/components/FactoryVisualization.vue` 中的 `drawAGVs()` 函数。

### Q: 支持多 AGV 吗？
**A:** 支持。在 `grid_state.positions_xy` 数组中添加多个位置即可。

## 📚 相关文件

| 文件 | 说明 |
|------|------|
| `src/components/FactoryPlayerSSE.vue` | 完整的仿真播放器 |
| `src/components/ControlPanel.vue` | 控制面板 |
| `src/components/FactoryVisualization.vue` | Canvas 可视化 |
| `src/composables/useFactoryAnimation.js` | 动画和 SSE 处理 |
| `src/stores/factory.js` | 状态管理 |
| `src/views/FactoryView.vue` | 工厂视图主入口 |

## 🎓 学习资源

### 理解 Game Loop
- 查看 `FactoryVisualization.vue` 中的 `loop()` 函数
- 了解 `updatePhysics()` 如何计算插值

### 理解 Lerp 插值
- 查看 `useFactoryAnimation.js` 中的 `lerp()` 和 `lerpPoint()` 函数
- 尝试调整 `lerpFactor` 值查看效果

### 理解 Canvas 绘制
- 查看 `FactoryVisualization.vue` 中的各个 `draw*()` 函数
- 修改颜色、大小或形状进行自定义

## 🆘 需要帮助？

- 查看 `INTEGRATION_SUMMARY.md` 了解集成细节
- 查看 `INTEGRATION_CHECKLIST.md` 了解已完成的工作
- 检查浏览器控制台（F12）获取错误信息
