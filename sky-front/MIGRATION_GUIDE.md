# Sky-Front 工厂管理系统 - 简化迁移版本

## 🎯 迁移完成

已成功将 `frontend` 中的工厂管理功能迁移到 `sky-front`，并进行了以下简化：

### ✨ 主要特性

1. **简化的工厂选择系统**
   - 无复杂的鉴权机制
   - 用户选择工厂直接保存到 localStorage
   - 刷新页面状态自动保留

2. **灵活的工厂管理页面**
   - 动态组件加载（FactoryManage / GridFactoryManage）
   - 用户可自由管理页面展示
   - 返回选择界面可重新选择工厂

3. **清晰的状态管理**
   - 基于 Pinia 的工厂状态 store
   - 存储当前选中工厂
   - 支持多工厂管理

### 📁 新增文件结构

```
sky-front/src/
├── stores/
│   └── factory.js              # 工厂状态管理 Store
├── views/
│   ├── FactoryView.vue         # 工厂主视图（选择 + 管理）
│   └── factory/
│       ├── FactoryManage.vue   # 标准工厂管理页面
│       └── GridFactoryManage.vue # 网格工厂管理页面
├── router/
│   └── index.js                # 路由配置（新增 /factory）
├── App.vue                     # 重写，仅路由出口
└── main.js                     # 新增 Element Plus 注册
```

### 🚀 快速开始

1. **安装依赖**
```bash
cd SkyEngine/sky-front
npm install
```

2. **启动开发服务器**
```bash
npm run dev
```

3. **访问应用**
- 首页：http://localhost:5173/
- 工厂管理：http://localhost:5173/#/factory

### 📖 页面说明

#### 主页 (/)
- 欢迎界面，显示系统信息
- 点击"工厂管理"卡片进入工厂选择界面

#### 工厂管理 (/factory)

**工厂选择界面：**
- 展示所有可用工厂
- 点击工厂卡片选中
- 点击"进入工厂管理"按钮进入具体工厂

**工厂管理界面：**
- 显示当前工厂信息
- 提供两种管理界面：
  - `FactoryManage.vue` - 用于配置管理工厂
  - `GridFactoryManage.vue` - 用于网格型工厂管理
- "返回工厂选择"按钮快速切换工厂

### 🎛️ 工厂数据

预定义的工厂列表（可在 `stores/factory.js` 中修改）：

1. **翼辉电池装配无人产线** (packet_factory)
   - 使用 FactoryManage 组件
   - 配置管理和工厂控制

2. **翼辉原料分拣仓** (grid_factory)
   - 使用 GridFactoryManage 组件
   - 网格任务监控和控制

3. **华东智能制造中心** (huadong_center)
4. **西南仓储物流中心** (southwest_logistics)
5. **北方无人化装配厂** (north_factory)

### 💾 数据持久化

- 当前选中的工厂 ID 自动保存到 `localStorage`
- 刷新页面时自动恢复用户上次选择的工厂

### 🔧 自定义

#### 添加新工厂

在 `src/stores/factory.js` 的 `factories` 数组中添加：

```javascript
{
  id: 'my_factory',
  name: '我的工厂',
  image: 'https://...',
  description: '工厂描述',
  component: 'FactoryManage' // 或 GridFactoryManage
}
```

#### 修改工厂管理页面

编辑对应的组件文件：
- `src/views/factory/FactoryManage.vue`
- `src/views/factory/GridFactoryManage.vue`

### 📦 依赖

- Vue 3.5+
- Vue Router 4.6+
- Pinia 3.0+
- Element Plus 2.8+

### ⚙️ 路由配置

```javascript
/                    # 首页
/factory            # 工厂选择和管理（单一页面）
/about              # 关于页面
```

### 🎨 样式

- 使用 SCSS，支持所有现代浏览器
- 响应式设计，支持移动端
- 渐变色背景和卡片式布局

### 📝 注意事项

1. **无鉴权机制** - 所有页面都可访问，适合内部工具
2. **本地存储** - 工厂选择基于 localStorage，切换浏览器会重置
3. **动态组件** - 支持灵活的组件切换，可根据工厂类型显示不同管理界面
4. **可扩展性** - 添加新的管理页面只需继承现有组件模式

### 🚦 下一步

1. 连接后端 API
2. 实现实际的工厂控制功能
3. 添加更多工厂类型和管理页面
4. 集成实时监控数据

---

**Version**: 1.0.0 简化版  
**Last Updated**: 2025-12-27
