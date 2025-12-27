# 厂房拓扑配置规范

## 概述

该规范定义了工厂布局配置的标准结构，包括区域划分、机器设备、运输路点等信息。配置以 JSON 格式存储，可被系统动态加载以生成整个工厂的拓扑。

---

## 配置文件结构

### 顶级字段

```json
{
  "id": "string",              // 配置唯一标识符
  "name": "string",            // 工厂名称
  "version": "string",         // 配置版本 (semver)
  "createdAt": "string",       // 创建时间 (ISO 8601)
  "description": "string",     // 工厂描述
  "topology": { ... },         // 拓扑配置（必填）
  "renderConfig": { ... },     // 渲染配置（可选）
  "metadata": { ... }          // 元数据（可选）
}
```

---

## 拓扑配置 (topology)

### 1. 区域 (zones)

区域用于划分工厂内的功能区域。

**数据结构**：
```json
{
  "zones": [
    {
      "id": "string",              // 区域唯一标识符
      "name": "string",            // 区域名称（支持 emoji）
      "area": {
        "x": number,               // 左上角 X 坐标（网格单位）
        "y": number,               // 左上角 Y 坐标（网格单位）
        "w": number,               // 宽度（网格单位）
        "h": number                // 高度（网格单位）
      },
      "type": "string",            // 区域类型
      "color": "string"            // 填充颜色 (CSS rgba)
    }
  ]
}
```

**区域类型**：

| 类型 | 说明 | 视觉效果 | 典型用途 |
|------|------|--------|--------|
| `restricted` | 禁区 | 斜线纹理（橙色） | 安全隔离区 |
| `workbench` | 工作台 | 网格线（蓝色） | 作业工作台 |
| `obstacle` | 障碍物 | 交叉线（蓝色半透明） | 机器、墙体等 |
| `workarea` | 工作区 | 点阵（绿色） | 操作工作区 |

**示例**：
```json
{
  "id": "zone_pickup",
  "name": "⚠ 取货区",
  "area": { "x": 1, "y": 2, "w": 3, "h": 10 },
  "type": "restricted",
  "color": "rgba(255, 235, 59, 0.15)"
}
```

---

### 2. 机器 (machines)

机器表示工厂内的生产设备。

**数据结构**：
```json
{
  "machines": {
    "MACHINE_KEY": {
      "id": "string",              // 机器唯一标识符
      "name": "string",            // 机器名称
      "location": [x, y],          // 位置 [网格X, 网格Y]
      "size": [width, height],     // 尺寸 [宽, 高]（可选，默认 [2, 2]）
      "status": "string"           // 机器状态
    }
  }
}
```

**机器状态**：

| 状态 | 说明 | 颜色 |
|------|------|------|
| `WORKING` | 工作中 | 金色 (#FFD700) |
| `IDLE` | 空闲 | 浅绿色 (#90EE90) |
| `BROKEN` | 故障 | 红色 (#F44336) |
| `MAINTENANCE` | 维护中 | 橙色 (#FF9800) |

**示例**：
```json
"TABLE_1": {
  "id": "TABLE_1",
  "name": "作业台 01",
  "location": [8, 5],
  "size": [2, 6],
  "status": "WORKING"
}
```

---

### 3. 路点 (waypoints)

路点定义 AGV 的停靠点和路由点。

**数据结构**：
```json
{
  "waypoints": {
    "WAYPOINT_KEY": {
      "id": "string",              // 路点唯一标识符
      "location": [x, y],          // 位置 [网格X, 网格Y]
      "type": "string",            // 路点类型
      "name": "string"             // 路点名称（显示在界面上）
    }
  }
}
```

**路点类型**：

| 类型 | 说明 | 视觉效果 | 用途 |
|------|------|--------|------|
| `dock` | 停靠点 | 蓝色方框 + 白色名称 | 机器接收点、上下货点 |
| `route` | 路由点 | 绿色圆形 + "R" 字 | 路径转向点 |

**示例**：
```json
"AGV_LOAD": {
  "id": "AGV_LOAD",
  "location": [5, 2],
  "type": "dock",
  "name": "上货"
},
"R_T1": {
  "id": "R_T1",
  "location": [5, 4],
  "type": "route",
  "name": "R1"
}
```

---

## 渲染配置 (renderConfig)

渲染配置控制可视化参数。

**数据结构**：
```json
{
  "renderConfig": {
    "baseGridSize": number,      // 基础网格大小（像素）
    "gridWidth": number,         // 网格宽度（单位数）
    "gridHeight": number,        // 网格高度（单位数）
    "colors": {
      "background": "string",
      "grid": "string",
      "dock": "string",
      "route": "string",
      "agv": "string",
      "machine_working": "string",
      "machine_idle": "string",
      "machine_broken": "string",
      "machine_maintenance": "string",
      "zone_restricted": "string",
      ...
    }
  }
}
```

---

## 元数据 (metadata)

可选的附加信息。

```json
{
  "metadata": {
    "gridUnit": "string",        // 网格单位说明
    "agvCapacity": number,       // AGV 容量
    "machineCount": number,      // 机器数量
    "waypointCount": number,     // 路点数量
    "notes": "string"            // 备注
  }
}
```

---

## 配置规则

### 坐标系统

- 原点 (0, 0) 在左上角
- X 轴从左到右递增
- Y 轴从上到下递增
- 所有坐标使用网格单位（baseGridSize 指定像素大小）

### 命名规范

- **ID 字段**：使用蛇形命名法 (snake_case)，如 `zone_pickup`、`TABLE_1`
- **Name 字段**：可使用中文、emoji，供用户阅读
- **Key 字段**：在 `machines` 和 `waypoints` 对象中用作 key，应与对应的 `id` 一致

### 数值约束

- 坐标值必须为非负整数
- 宽度和高度必须为正整数
- baseGridSize 建议范围：30-60 像素

### 区域避免重叠

虽然系统不强制，但建议：
- `restricted` 和 `workbench` 区域尽量不重叠
- 使用 `obstacle` 显式定义物理障碍

---

## 完整示例

见 `public/configs/packet_factory.json`

---

## 加载流程

1. 系统从 `public/configs/` 加载 JSON 文件
2. 解析拓扑、渲染、元数据配置
3. 验证配置有效性
4. 生成响应式拓扑对象，传入 `FactoryVisualization` 组件
5. 组件绘制整个工厂场景

---

## 最佳实践

1. **版本管理**：修改配置时递增 `version` 字段
2. **命名清晰**：使用有意义的 ID 和名称便于维护
3. **颜色对比**：确保区域颜色有充分对比度
4. **性能**：zone 和 waypoint 数量过多时可能影响渲染
5. **备份**：重要配置请保存历史版本
