# 工厂地图架构分析与重构方案

## 目录
1. [当前绘图逻辑](#当前绘图逻辑)
2. [默认地图数据结构](#默认地图数据结构)
3. [建议的重构方案](#建议的重构方案)
4. [实现步骤](#实现步骤)

---

## 当前绘图逻辑

### 绘图流程图
```
FactoryPlayerSSE.vue (硬编码拓扑配置)
    ↓
FactoryVisualization.vue (接收 props.staticConfig)
    ↓
Canvas 绘制循环 (loop() 函数)
    ├─ updatePhysics() - 物理插值
    └─ draw() - 渲染
        ├─ drawGrid() - 网格背景
        ├─ drawZones() - 禁区
        ├─ drawWaypoints() - 路由点和dock
        ├─ drawMachines() - 机器
        └─ drawAGVs() - AGV
```

### 核心文件
| 文件 | 职责 |
|------|------|
| `FactoryPlayerSSE.vue` | **地图配置源头** - 硬编码 `topologyConfig` |
| `FactoryVisualization.vue` | **通用绘图引擎** - 接收 `staticConfig` props 绘制 |
| `factory.js` (Store) | **动画状态管理** - 管理 AGV 位置和机器状态的帧数据 |

### 为什么默认就有工厂地图？
当前 `FactoryPlayerSSE.vue` 中有 **硬编码的 `topologyConfig`**：
```javascript
const topologyConfig = {
  zones: [...],      // 禁区配置
  machines: {...},   // 机器位置、大小、名称
  waypoints: {...}   // 路由点和dock位置
}
```

这个配置在组件挂载时就直接传给 `<FactoryVisualization :static-config="topologyConfig">`，所以用户打开页面就立即看到地图。

---

## 默认地图数据结构

### 完整的拓扑配置格式

```javascript
{
  // ===== 1. 禁区 (Zones) =====
  zones: [
    {
      id: "zone_pickup",           // 唯一标识
      name: "⚠ 隔离区",            // 显示名称
      area: {
        x: 1,                       // 网格 X 坐标 (起点)
        y: 2,                       // 网格 Y 坐标 (起点)
        w: 3,                       // 宽度 (网格单位)
        h: 10                       // 高度 (网格单位)
      },
      type: "restricted",           // 类型: "restricted" | "safe" | "working"
      color: "rgba(255, 235, 59, 0.15)"  // 背景色
    }
  ],

  // ===== 2. 机器 (Machines) =====
  machines: {
    "TABLE_1": {                   // 机器 ID (唯一)
      id: "TABLE_1",
      name: "作业台 01",            // 显示名称
      location: [8, 5],            // [x, y] 网格坐标
      size: [2, 6],                // [width, height] 网格单位
      status: "WORKING"            // "WORKING" | "IDLE" | "BROKEN" | "MAINTENANCE"
    },
    "TABLE_2": {
      id: "TABLE_2",
      name: "作业台 02",
      location: [14, 5],
      size: [2, 6],
      status: "IDLE"
    }
  },

  // ===== 3. 路由点与Dock (Waypoints) =====
  waypoints: {
    "AGV_LOAD": {                  // 路由点 ID (唯一)
      location: [5, 2],            // [x, y] 网格坐标
      type: "dock",                // "dock" | "route"
      name: "上货"                  // 显示标签
    },
    "R_T1_TL": {
      location: [5, 4],
      type: "route",
      name: "R1"
    },
    "T1_HEAD": {
      location: [8, 4],
      type: "dock",
      name: "T1顶"
    }
    // ... 更多路由点
  }
}
```

### 渲染参数配置
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `baseGridSize` | 40 | 每个网格的像素大小 (影响缩放) |
| 网格宽 | 20 | `view.value.gridWidth` |
| 网格高 | 14 | `view.value.gridHeight` |

### 渲染层级顺序
1. **背景**: 浅灰色填充 `#ECEFF1`
2. **网格**: 细线 `#CFD8DC`
3. **禁区**: 半透明矩形 + 斜纹
4. **路由点**: 
   - dock (蓝圆) `#1565C0`
   - route (绿圆) `#4CAF50`
5. **机器**: 矩形 + 文字 (工作态蓝色 `#42A5F5`, 空闲态绿色 `#A5D6A7`)
6. **AGV**: 橙色圆形 `#FF5722`

---

## 建议的重构方案

### 架构设计

```
用户上传 JSON 配置文件
    ↓
ConfigPanel 或 FileUpload 组件
    ↓
解析 & 验证 (Validator)
    ↓
存储到 Factory Store (factoryConfigs)
    ↓
FactoryPlayerSSE 读取配置
    ↓
FactoryVisualization 绘制
```

### 新增数据结构

#### 1. 配置元数据 (Config Metadata)
```javascript
{
  id: "packet_factory",        // 工厂 ID
  name: "翼辉电池装配无人产线", // 工厂名称
  version: "1.0.0",            // 配置版本
  createdAt: "2025-12-27",     // 创建时间
  description: "...",          // 描述
  
  // 拓扑配置
  topology: {
    zones: [...],
    machines: {...},
    waypoints: {...}
  },
  
  // 可选：渲染配置
  renderConfig: {
    baseGridSize: 40,
    colors: {
      dock: "#1565C0",
      route: "#4CAF50",
      agv: "#FF5722",
      machine_working: "#42A5F5",
      machine_idle: "#A5D6A7"
    }
  }
}
```

#### 2. Store 扩展 (factory.js)
```javascript
// 新增数据
const factoryConfigs = ref({})  // 已加载的工厂配置
const currentConfigId = ref(null) // 当前使用的配置 ID

// 新增方法
function loadConfigFromFile(configData) {
  // 验证 & 规范化
  const config = validateAndNormalize(configData)
  
  // 存储
  factoryConfigs.value[config.id] = config
  
  // 设为当前配置
  currentConfigId.value = config.id
}

function getTopologyConfig(configId) {
  return factoryConfigs.value[configId]?.topology
}

function getRenderConfig(configId) {
  return factoryConfigs.value[configId]?.renderConfig || defaultRenderConfig
}
```

---

## 实现步骤

### Step 1: 创建配置验证器
**文件**: `src/utils/configValidator.js`

```javascript
export function validateTopologyConfig(config) {
  // 检查必需字段
  if (!config.zones || !Array.isArray(config.zones)) {
    throw new Error('zones must be an array')
  }
  if (!config.machines || typeof config.machines !== 'object') {
    throw new Error('machines must be an object')
  }
  if (!config.waypoints || typeof config.waypoints !== 'object') {
    throw new Error('waypoints must be an object')
  }
  
  // 验证每个 zone
  config.zones.forEach(zone => {
    if (!zone.id || !zone.area) {
      throw new Error(`Invalid zone: ${JSON.stringify(zone)}`)
    }
    const { x, y, w, h } = zone.area
    if (typeof x !== 'number' || typeof y !== 'number' || 
        typeof w !== 'number' || typeof h !== 'number') {
      throw new Error(`Zone area must have numeric x, y, w, h`)
    }
  })
  
  // 类似验证 machines 和 waypoints...
  
  return true
}
```

### Step 2: 更新 Factory Store
**文件**: `src/stores/factory.js`

```javascript
// 新增部分
const factoryConfigs = ref({})
const currentConfigId = ref(null)

function loadConfigFromFile(fileData) {
  const { id, topology, renderConfig } = fileData
  
  // 验证
  validateTopologyConfig(topology)
  
  // 保存
  factoryConfigs.value[id] = {
    id,
    topology,
    renderConfig: renderConfig || {}
  }
  
  currentConfigId.value = id
  return id
}

function getCurrentTopologyConfig() {
  if (!currentConfigId.value) return null
  return factoryConfigs.value[currentConfigId.value]?.topology
}
```

### Step 3: 创建文件上传组件
**文件**: `src/components/ConfigUploader.vue`

```vue
<template>
  <div class="uploader">
    <h3>上传工厂配置</h3>
    <input 
      type="file" 
      accept=".json" 
      @change="handleFileSelect"
    />
    <button @click="uploadConfig" :disabled="!selectedFile">
      上传配置
    </button>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { useFactoryStore } from '@/stores/factory'

const selectedFile = ref(null)
const store = useFactoryStore()

function handleFileSelect(event) {
  selectedFile.value = event.target.files[0]
}

function uploadConfig() {
  if (!selectedFile.value) return
  
  const reader = new FileReader()
  reader.onload = (e) => {
    try {
      const config = JSON.parse(e.target.result)
      store.loadConfigFromFile(config)
      ElMessage.success('配置加载成功!')
    } catch (error) {
      ElMessage.error('配置文件格式错误: ' + error.message)
    }
  }
  reader.readAsText(selectedFile.value)
}
</script>
```

### Step 4: 修改 FactoryPlayerSSE
**文件**: `src/components/FactoryPlayerSSE.vue`

```javascript
// 修改前（硬编码）
const topologyConfig = {
  zones: [...],
  machines: {...},
  waypoints: {...}
}

// 修改后（从 Store 读取）
const topologyConfig = computed(() => {
  return store.getCurrentTopologyConfig() || defaultConfig
})
```

### Step 5: 准备示例配置文件
**文件**: `public/configs/packet_factory.json`

```json
{
  "id": "packet_factory",
  "name": "翼辉电池装配无人产线",
  "version": "1.0.0",
  "description": "地处华东核心制造区，配备智能 AGV 运输与全自动机器人电池装配流水线。",
  "topology": {
    "zones": [
      {
        "id": "zone_pickup",
        "name": "⚠ 隔离区",
        "area": {"x": 1, "y": 2, "w": 3, "h": 10},
        "type": "restricted",
        "color": "rgba(255, 235, 59, 0.15)"
      }
    ],
    "machines": {
      "TABLE_1": {
        "id": "TABLE_1",
        "name": "作业台 01",
        "location": [8, 5],
        "size": [2, 6],
        "status": "WORKING"
      },
      "TABLE_2": {
        "id": "TABLE_2",
        "name": "作业台 02",
        "location": [14, 5],
        "size": [2, 6],
        "status": "IDLE"
      }
    },
    "waypoints": {
      "AGV_LOAD": {"location": [5, 2], "type": "dock", "name": "上货"},
      "R_T1_TL": {"location": [5, 4], "type": "route", "name": "R1"}
    }
  },
  "renderConfig": {
    "baseGridSize": 40,
    "colors": {
      "dock": "#1565C0",
      "route": "#4CAF50"
    }
  }
}
```

---

## 优势总结

| 方面 | 当前方案 | 建议方案 |
|------|---------|---------|
| **灵活性** | ❌ 硬编码，必须改代码 | ✅ 配置文件驱动 |
| **扩展性** | ❌ 添加工厂需要修改代码 | ✅ 只需上传新配置文件 |
| **可维护性** | ❌ 代码混杂业务数据 | ✅ 数据与代码分离 |
| **用户友好** | ❌ 无上传界面 | ✅ 可视化配置管理界面 |
| **版本管理** | ❌ 无版本控制 | ✅ 支持多版本配置 |

---

## 配置文件示例位置
- `public/configs/packet_factory.json` - 电池装配工厂
- `public/configs/grid_factory.json` - 原料分拣仓
- `public/configs/huadong_center.json` - 华东制造中心
- `public/configs/southwest_logistics.json` - 西南物流中心

用户也可以自己创建新配置文件并上传。
