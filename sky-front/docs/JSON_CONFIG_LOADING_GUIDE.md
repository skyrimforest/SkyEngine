# 工厂配置 JSON 加载指南

## 快速开始

### 1. 配置文件位置

工厂配置文件存放在 `public/configs/` 目录下，格式为 JSON。

```
public/
└── configs/
    ├── packet_factory.json          # 示例配置文件
    ├── your_new_factory.json        # 你的新工厂配置
    └── ...
```

### 2. 配置文件结构

参考 `docs/TOPOLOGY_CONFIG_SPECIFICATION.md` 了解完整规范。

最小化配置示例：
```json
{
  "id": "my_factory",
  "name": "我的工厂",
  "version": "1.0.0",
  "createdAt": "2025-12-28",
  "topology": {
    "zones": [...],
    "machines": {...},
    "waypoints": {...}
  }
}
```

### 3. 加载配置

系统会自动在应用启动时从 `public/configs/packet_factory.json` 加载默认配置。

如需加载不同的配置文件，在 `FactoryPlayerSSE.vue` 中修改：

```javascript
onMounted(() => {
  // 加载自定义配置
  initializeConfig('/configs/your_new_factory.json');
});
```

### 4. 编程加载配置

在组件中手动加载配置：

```vue
<script setup>
import { useFactoryStore } from '@/stores/factory';

const store = useFactoryStore();

// 方式 1: 直接设置拓扑
function setCustomTopology() {
  const topology = {
    zones: [
      { id: "zone1", name: "区域1", area: { x: 0, y: 0, w: 5, h: 5 }, type: "workarea", color: "rgba(0,0,0,0.1)" }
    ],
    machines: {
      "M1": { id: "M1", name: "机器1", location: [2, 2], status: "IDLE" }
    },
    waypoints: {
      "P1": { id: "P1", location: [1, 1], type: "dock", name: "点1" }
    }
  };
  
  store.setCurrentTopologyConfig(topology);
}

// 方式 2: 从 JSON 加载
async function loadFromJson() {
  const response = await fetch('/configs/my_factory.json');
  const config = await response.json();
  
  store.setCurrentTopologyConfig(config.topology);
}
</script>
```

---

## 上传新的工厂配置

### 步骤 1: 准备配置文件

创建一个 JSON 文件，按照规范定义你的工厂布局。参考 `public/configs/packet_factory.json`。

**示例**：
```json
{
  "id": "new_factory",
  "name": "新工厂",
  "version": "1.0.0",
  "createdAt": "2025-12-28",
  "description": "我的新工厂布局",
  "topology": {
    "zones": [
      {
        "id": "z1",
        "name": "生产区",
        "area": { "x": 0, "y": 0, "w": 10, "h": 10 },
        "type": "workarea",
        "color": "rgba(200, 200, 200, 0.2)"
      }
    ],
    "machines": {
      "ROBOT_1": {
        "id": "ROBOT_1",
        "name": "机械臂 1",
        "location": [5, 5],
        "size": [2, 2],
        "status": "IDLE"
      }
    },
    "waypoints": {
      "DOCK_1": {
        "id": "DOCK_1",
        "location": [2, 2],
        "type": "dock",
        "name": "装料点"
      }
    }
  },
  "renderConfig": {
    "baseGridSize": 40,
    "gridWidth": 20,
    "gridHeight": 14
  },
  "metadata": {
    "gridUnit": "米",
    "machineCount": 1,
    "waypointCount": 1,
    "notes": "这是我的第一个自定义工厂"
  }
}
```

### 步骤 2: 将文件上传到 `public/configs/`

```bash
# 复制文件到正确位置
cp your_factory.json sky-front/public/configs/
```

### 步骤 3: 在应用中使用

修改 `FactoryPlayerSSE.vue`：

```javascript
onMounted(() => {
  // 改为你的配置文件
  initializeConfig('/configs/your_factory.json');
});
```

或者在其他地方动态加载：

```javascript
const { initializeConfig } = useFactoryPlayer();
await initializeConfig('/configs/your_factory.json');
```

---

## 配置验证

系统会自动验证配置文件的有效性：

✅ 检查必要字段 (`topology`, `zones`, `machines`, `waypoints`)
✅ 验证坐标有效性（非负整数）
✅ 检查引用的机器和路点是否存在
❌ 如有错误会在控制台输出详细信息

---

## 常见问题

### Q: 如何快速修改坐标？

A: 推荐使用 VS Code 的 JSON 编辑功能，可以在树形视图中修改坐标。

### Q: 如何添加新的区域类型？

A: 系统支持 `restricted`, `workbench`, `obstacle`, `workarea` 四种类型。自定义类型需要在 `FactoryVisualization.vue` 中添加对应的绘制逻辑。

### Q: 我的配置文件加载失败了怎么办？

A: 1. 检查浏览器控制台的错误信息
2. 验证 JSON 文件格式是否正确（可用 jsonlint.com 验证）
3. 确保文件路径正确
4. 检查是否缺少必要字段

### Q: 如何支持多个工厂同时存在？

A: 为每个工厂创建一个 JSON 文件，然后通过不同的路由或选择器加载不同的配置。

---

## 最佳实践

1. **版本管理**：每次修改配置时递增 `version` 字段
2. **备份**：保存配置的历史版本
3. **命名规范**：使用有意义的 ID，如 `zone_production`, `dock_loading` 等
4. **颜色一致性**：同类型的区域使用接近的颜色
5. **文档记录**：在 `notes` 字段记录重要的设计决策

---

## 代码参考

### 在 Store 中获取配置

```javascript
import { useFactoryStore } from '@/stores/factory';

const store = useFactoryStore();

// 获取当前拓扑
const topology = store.currentTopologyConfig;

// 获取所有区域
console.log(topology.zones);

// 获取所有机器
console.log(topology.machines);

// 获取所有路点
console.log(topology.waypoints);
```

### 在组件中使用拓扑数据

```vue
<script setup>
import { useFactoryStore } from '@/stores/factory';

const store = useFactoryStore();

const zones = computed(() => store.currentTopologyConfig?.zones || []);
const machines = computed(() => store.currentTopologyConfig?.machines || {});
const waypoints = computed(() => store.currentTopologyConfig?.waypoints || {});

// 遍历机器
Object.entries(machines.value).forEach(([key, machine]) => {
  console.log(`${machine.name}: ${machine.status}`);
});
</script>
```

---

## 调试技巧

### 在浏览器控制台查看当前配置

```javascript
store = pinia.state.value.factory;
console.log(JSON.stringify(store.currentTopologyConfig, null, 2));
```

### 临时修改配置

```javascript
const store = useFactoryStore();
store.setCurrentTopologyConfig({
  zones: [...],
  machines: {...},
  waypoints: {...}
});
```

---

## 相关文件

- 配置规范: `docs/TOPOLOGY_CONFIG_SPECIFICATION.md`
- 示例配置: `public/configs/packet_factory.json`
- 加载逻辑: `src/components/FactoryPlayerSSE.vue`
- Store 定义: `src/stores/factory.js`
- 绘制组件: `src/components/FactoryVisualization.vue`
