# 工厂节点资产管理系统指南

## 概述

这个系统优化了工厂节点资产的解析和展示，使得用户可以根据选中的配置文件动态查看和管理工厂中的所有资产。

## 核心功能

### 1. 资产类型

系统支持三种资产类型：

- **🔒 区域 (Zone)**: 工厂中的不同区域（如限制区、工作台、障碍区等）
- **⚙️ 机器 (Machine)**: 生产设备，包含状态信息（IDLE、WORKING、BROKEN、MAINTENANCE）
- **📍 路由点 (Waypoint)**: AGV 的导航点，分为 Dock（装卸点）和 Route（路由点）

### 2. 配置文件结构

配置文件采用 JSON 格式，支持以下结构：

```json
{
  "id": "packet_factory",
  "name": "电池装配产线",
  "version": "1.0.0",
  "description": "工厂描述",
  "topology": {
    "zones": [
      {
        "id": "zone_1",
        "name": "禁区",
        "area": { "x": 1, "y": 1, "w": 3, "h": 3 },
        "type": "restricted",
        "color": "rgba(255, 235, 59, 0.15)"
      }
    ],
    "machines": {
      "MACHINE_1": {
        "id": "MACHINE_1",
        "name": "机器 01",
        "location": [5, 5],
        "size": [2, 2],
        "status": "IDLE"
      }
    },
    "waypoints": {
      "WP_DOCK_1": {
        "id": "WP_DOCK_1",
        "location": [1, 1],
        "type": "dock",
        "name": "上货点"
      }
    },
    "gridWidth": 20,
    "gridHeight": 14
  },
  "renderConfig": {
    "baseGridSize": 40,
    "colors": {}
  }
}
```

## 使用流程

### 1. 上传配置文件

1. 在右侧 **数据与配置** 面板找到 **生产线配置管理** 区域
2. 点击上传区域或拖拽 JSON 配置文件
3. 点击 **✓ 上传配置** 按钮
4. 系统会验证配置并加载到应用

### 2. 选择配置

1. 在 **已加载的配置** 列表中选择要使用的配置
2. 点击 **使用** 按钮切换配置
3. 右侧面板会自动更新，显示该配置的所有资产

### 3. 查看资产

#### 资产统计面板
在 **工厂节点资产** 部分的顶部可以看到：
- **区域**: 工厂中区域的总数
- **机器**: 生产设备的总数
- **路由点**: 导航点的总数
- **总计**: 所有资产的总数

#### 资产列表
下面是详细的资产列表，包含：
- **图标**: 标识资产类型（🔒区域、⚙️机器、📍/🚪路由点）
- **名称**: 资产的显示名称
- **描述**: 资产的详细信息（类型、状态等）
- **左侧颜色条**: 区分资产类型（橙色=区域、蓝色=机器、绿色=路由点）

## Store API

### `useFactoryStore()` 新增方法

#### `setCurrentTopologyConfig(topologyData)`
直接设置拓扑配置（用于从 JSON 加载）

**参数:**
- `topologyData`: 完整的拓扑数据对象

**返回:**
- 配置 ID（字符串）

**示例:**
```javascript
const configId = store.setCurrentTopologyConfig({
  zones: [...],
  machines: {...},
  waypoints: {...},
  gridWidth: 20,
  gridHeight: 14
})
```

#### `getCurrentAssets()`
获取当前配置中的所有资产

**返回:**
```javascript
{
  zones: [],      // 区域数组
  machines: {},   // 机器对象
  waypoints: {}   // 路由点对象
}
```

#### `getAssetsStats()`
获取资产统计信息

**返回:**
```javascript
{
  zoneCount: 5,       // 区域数量
  machineCount: 3,    // 机器数量
  waypointCount: 10,  // 路由点数量
  totalAssets: 18     // 总资产数
}
```

#### `formatAssetsList()`
获取格式化的资产列表（用于 UI 显示）

**返回:**
```javascript
[
  {
    type: 'zone',        // 资产类型
    icon: '🔒',          // 显示图标
    name: '禁区',        // 资产名称
    description: '区域类型: restricted',  // 描述
    data: { ... }        // 原始数据
  },
  // ... 更多资产
]
```

## 配置验证

系统会自动验证上传的配置文件，检查：

1. **必要字段**: 确保包含 `topology` 和 `topology.zones` 等必要字段
2. **数据类型**: 验证各字段的数据类型是否正确
3. **区域类型**: 支持的类型为 `restricted`, `workbench`, `obstacle`, `workarea`
4. **机器状态**: 支持的状态为 `IDLE`, `WORKING`, `BROKEN`, `MAINTENANCE`
5. **路由点类型**: 支持 `dock` 和 `route` 两种类型

## 最佳实践

### 1. 配置文件命名
- 使用有意义的名称，如 `packet_factory_v1.json`
- 在配置中的 `name` 字段清楚地描述工厂

### 2. 坐标系统
- 坐标使用网格单位，从 (0, 0) 开始
- 机器的 `location` 是左上角的坐标
- `size` 定义机器占据的网格数量

### 3. 颜色定义
- 使用 RGBA 格式，例如 `rgba(255, 152, 0, 0.3)`
- 透明度范围 0-1，建议使用 0.1-0.3 以保持清晰度

### 4. 持久化
- 系统自动将配置保存到浏览器 localStorage
- 下次打开时会自动加载上一次使用的配置

## 故障排除

### 问题：配置文件上传失败
**解决方案:**
1. 确保文件是有效的 JSON 格式
2. 检查必要字段是否都存在
3. 查看浏览器控制台的错误信息
4. 下载模板文件作为参考

### 问题：资产不显示
**解决方案:**
1. 确保配置已被成功上传和选中
2. 检查当前配置的 `currentConfigId` 是否正确
3. 确保资产坐标在网格范围内

### 问题：地图显示不正确
**解决方案:**
1. 检查 `gridWidth` 和 `gridHeight` 是否合理
2. 确保机器和路由点的坐标不超出网格范围
3. 验证 `baseGridSize` 是否合适（通常 40px 较为适合）

## 扩展功能

未来可以添加的功能：

- [ ] 配置文件的编辑和保存
- [ ] 配置版本管理和回滚
- [ ] 配置文件的导出功能
- [ ] 批量导入多个配置
- [ ] 配置文件的可视化编辑器
- [ ] 资产的实时更新和同步
