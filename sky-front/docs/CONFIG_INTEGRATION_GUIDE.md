# 配置文件驱动地图生成 - 集成指南

## 概述

本指南说明如何整合新的配置管理系统到现有的工厂可视化系统中。

---

## 已完成的工作

### 1. 创建的新文件

#### `src/utils/configValidator.js`
- 验证工厂配置 JSON 的有效性
- 规范化配置数据（填充默认值）
- 支持从 JSON 字符串直接加载

**主要函数**:
- `validateFactoryConfig(config)` - 验证完整配置
- `validateTopologyConfig(topology)` - 验证拓扑部分
- `normalizeConfig(config)` - 规范化配置
- `validateAndNormalizeConfig(config)` - 一体化操作
- `loadConfigFromJSON(jsonString)` - 从 JSON 字符串加载

#### `src/components/ConfigUploader.vue`
- 用户界面：文件上传、拖放、错误提示
- 已加载配置列表展示
- 配置切换功能

**功能**:
- 点击或拖拽上传 JSON 配置文件
- 实时验证和错误提示
- 显示已加载的配置列表
- 快速切换配置

#### `public/configs/packet_factory.json`
- 电池装配工厂的示例配置文件
- 包含完整的 zones、machines、waypoints 定义
- 可作为模板创建其他工厂配置

### 2. 更新的文件

#### `src/stores/factory.js` 新增部分

```javascript
// 配置管理相关
const factoryConfigs = ref({})
const currentConfigId = ref(null)

// 计算属性
const currentConfig          // 当前配置对象
const currentTopologyConfig  // 当前的拓扑配置
const currentRenderConfig    // 当前的渲染配置

// 新增方法
loadConfigFromFile(config)   // 加载配置文件
setCurrentConfig(configId)   // 切换配置
getLoadedConfigs()          // 获取所有已加载配置
deleteConfig(configId)      // 删除配置
```

---

## 使用方式

### 方式 1: 直接使用硬编码配置（不变）

现有的 `FactoryPlayerSSE.vue` 仍然可以像之前一样使用硬编码的 `topologyConfig`：

```javascript
// 仍然支持
const topologyConfig = {
  zones: [...],
  machines: {...},
  waypoints: {...}
}
```

### 方式 2: 加载配置文件（新增）

#### Step A: 在父组件中使用 ConfigUploader

```vue
<template>
  <div class="factory-setup">
    <!-- 配置上传器 -->
    <ConfigUploader />
    
    <!-- 工厂可视化 -->
    <FactoryVisualization :static-config="topologyConfig" />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useFactoryStore } from '@/stores/factory'
import ConfigUploader from '@/components/ConfigUploader.vue'
import FactoryVisualization from '@/components/FactoryVisualization.vue'

const store = useFactoryStore()

// 优先使用已加载的配置，否则使用默认配置
const topologyConfig = computed(() => {
  return store.currentTopologyConfig || defaultFallbackConfig
})

const defaultFallbackConfig = {
  zones: [],
  machines: {},
  waypoints: {}
}
</script>
```

#### Step B: 准备配置文件

创建 `public/configs/your_factory.json`:

```json
{
  "id": "your_factory",
  "name": "你的工厂名称",
  "version": "1.0.0",
  "topology": {
    "zones": [...],
    "machines": {...},
    "waypoints": {...}
  }
}
```

#### Step C: 用户上传配置

1. 在应用中显示 `ConfigUploader` 组件
2. 用户选择 JSON 文件或拖拽上传
3. 系统自动验证和加载
4. 地图自动重新渲染（因为 `topologyConfig` 是响应式的）

---

## 配置文件格式

### 完整示例

```json
{
  "id": "factory_01",
  "name": "工厂名称",
  "version": "1.0.0",
  "createdAt": "2025-12-27",
  "description": "工厂描述",
  
  "topology": {
    "zones": [
      {
        "id": "zone_1",
        "name": "区域名称",
        "area": {
          "x": 0,
          "y": 0,
          "w": 5,
          "h": 5
        },
        "type": "restricted",
        "color": "rgba(255, 100, 100, 0.2)"
      }
    ],
    
    "machines": {
      "MACHINE_1": {
        "id": "MACHINE_1",
        "name": "机器名称",
        "location": [5, 5],
        "size": [2, 2],
        "status": "WORKING"
      }
    },
    
    "waypoints": {
      "WAYPOINT_1": {
        "location": [1, 1],
        "type": "dock",
        "name": "上货点"
      }
    }
  },
  
  "renderConfig": {
    "baseGridSize": 40,
    "gridWidth": 20,
    "gridHeight": 14,
    "colors": {
      "background": "#ECEFF1",
      "grid": "#CFD8DC"
    }
  }
}
```

### 必需字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | string | 唯一配置 ID |
| `name` | string | 显示名称 |
| `topology` | object | 拓扑配置 |
| `topology.zones` | array | 禁区列表 |
| `topology.machines` | object | 机器字典 |
| `topology.waypoints` | object | 路由点字典 |

### 可选字段

- `version` - 版本号（默认: "1.0.0"）
- `description` - 描述
- `createdAt` - 创建时间
- `renderConfig` - 自定义渲染配置
- `metadata` - 其他元数据

---

## 验证规则

### Zone 验证
```
- id: 字符串（唯一）
- name: 字符串
- area.x, area.y: 数字（网格坐标）
- area.w, area.h: 正数（大小）
- type: "restricted" | "safe" | "working"
- color: CSS 颜色字符串
```

### Machine 验证
```
- id: 字符串（唯一）
- name: 字符串
- location: [number, number] （网格坐标）
- size: [number, number] （正数）
- status: "WORKING" | "IDLE" | "BROKEN" | "MAINTENANCE"
```

### Waypoint 验证
```
- location: [number, number] （网格坐标）
- type: "dock" | "route"
- name: 字符串
```

---

## 集成到 FactoryPlayerSSE

### 改进前（硬编码）

```javascript
// 现在的做法：拓扑数据硬编码在组件里
const topologyConfig = {
  zones: [...],
  machines: {...},
  waypoints: {...}
}
```

### 改进后（配置驱动）

```javascript
import { computed } from 'vue'
import { useFactoryStore } from '@/stores/factory'

const store = useFactoryStore()

// 从 Store 读取已加载的配置，或使用默认配置
const topologyConfig = computed(() => {
  if (store.currentTopologyConfig) {
    return store.currentTopologyConfig
  }
  
  // 硬编码的默认配置（向后兼容）
  return {
    zones: [...],
    machines: {...},
    waypoints: {...}
  }
})
```

这样做的好处：
1. ✅ 如果用户上传了配置，使用上传的配置
2. ✅ 如果没有上传，使用硬编码的默认配置
3. ✅ 完全向后兼容
4. ✅ 当配置变化时，地图自动重新渲染

---

## 工作流程图

```
用户打开应用
   ↓
显示 ConfigUploader 组件
   ↓
选择 JSON 文件
   ↓
验证配置 (configValidator.js)
   ↓
保存到 Store (factory.js)
   ↓
FactoryPlayerSSE 读取 currentTopologyConfig
   ↓
FactoryVisualization 响应式更新地图
   ↓
Canvas 重新渲染
```

---

## 错误处理

### 常见错误及解决方案

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| "JSON 格式错误" | JSON 语法不正确 | 使用 JSON 验证工具检查 |
| "zones must be an array" | zones 不是数组 | 确保 zones 是数组结构 |
| "Invalid zone: ..." | Zone 字段缺失 | 检查每个 zone 是否有 id 和 area |
| "Zone area must have numeric..." | 坐标不是数字 | 确保 x, y, w, h 都是数字 |

---

## 测试

### 快速测试

1. 复制 `public/configs/packet_factory.json`
2. 修改 id 和 name
3. 在应用中上传修改后的文件
4. 验证地图是否正确渲染

### 单元测试示例

```javascript
import { validateFactoryConfig, loadConfigFromJSON } from '@/utils/configValidator'

describe('ConfigValidator', () => {
  it('should validate correct config', () => {
    const config = {
      id: 'test',
      name: 'Test',
      topology: {
        zones: [],
        machines: {},
        waypoints: {}
      }
    }
    expect(() => validateFactoryConfig(config)).not.toThrow()
  })

  it('should reject missing id', () => {
    const config = {
      name: 'Test',
      topology: { zones: [], machines: {}, waypoints: {} }
    }
    expect(() => validateFactoryConfig(config)).toThrow()
  })
})
```

---

## 下一步

### 可选增强功能

1. **配置编辑器** - 可视化编辑配置而不是手写 JSON
2. **配置导出** - 导出当前地图配置为 JSON
3. **配置版本管理** - 保存配置历史
4. **预设配置** - 内置多个工厂配置的下载
5. **云存储** - 将配置保存到服务器

### 文件结构建议

```
public/configs/
  ├── packet_factory.json
  ├── grid_factory.json
  ├── huadong_center.json
  └── southwest_logistics.json

src/components/
  ├── ConfigUploader.vue (✓ 已创建)
  ├── ConfigEditor.vue (可选)
  └── ConfigPresets.vue (可选)

src/utils/
  ├── configValidator.js (✓ 已创建)
  └── configExporter.js (可选)
```

---

## 总结

现在你的系统支持：
- ✅ 硬编码配置（向后兼容）
- ✅ JSON 配置文件上传
- ✅ 自动验证和错误提示
- ✅ 响应式地图重新渲染
- ✅ 配置管理和切换

用户可以轻松地：
1. 准备一个 JSON 配置文件
2. 上传到应用
3. 自动生成地图

无需修改任何代码！
