<template>
  <div class="layout-container">

    <div class="main-content">
      <div v-if="!hideControlPanel" class="panel-area">
        <ControlPanel />
      </div>

      <div class="vis-area" :class="{ 'full-width': hideControlPanel }">
        <FactoryVisualization :static-config="topologyConfig" :baseGridSize="40">
          <template #header>
            <div class="floating-toolbar">
              <div class="toolbar-left">
                <span class="toolbar-title">🏭 仿真工作台</span>
                <span class="divider">|</span>
                <span class="toolbar-label">当前场景: {{ currentScenario === 'safety' ? '安全巡检' : '未选择' }}</span>
              </div>

              <div class="toolbar-right">
                <button v-if="onLoadData" @click="onLoadData" class="glass-btn" title="加载测试数据">
                  📂 加载数据
                </button>
                <button @click="loadSafetyInspection" class="glass-btn"
                  :class="{ active: currentScenario === 'safety' }">
                  📂 加载安全巡检案例
                </button>
              </div>
            </div>
          </template>
        </FactoryVisualization>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue';
import { useFactoryStore } from '@/stores/factory';
import ControlPanel from './ControlPanel.vue';
import FactoryVisualization from './FactoryVisualization.vue';

const props = defineProps({
  hideControlPanel: {
    type: Boolean,
    default: false
  },
  onLoadData: {
    type: Function,
    default: null
  }
});

const store = useFactoryStore();
const currentScenario = ref('');

// --- 1. 静态拓扑配置 (Static Topology) ---
// 这是完全硬编码的地图数据，属于业务配置
const topologyConfig = {
  // 保持之前的直角共线优化布局
  zones: [
    { id: "zone_pickup", name: "⚠ 隔离区", area: { x: 1, y: 2, w: 3, h: 10 }, type: "restricted", color: "rgba(255, 235, 59, 0.15)" }
  ],
  machines: {
    TABLE_1: { id: "TABLE_1", name: "作业台 01", location: [8, 5], size: [2, 6], status: 'WORKING' },
    TABLE_2: { id: "TABLE_2", name: "作业台 02", location: [14, 5], size: [2, 6], status: 'IDLE' }
  },
  waypoints: {
    // 严格对齐的网格点
    AGV_LOAD: { location: [5, 2], type: 'dock', name: '上货' },
    R_T1_TL: { location: [5, 4], type: 'route', name: 'R1' },
    T1_HEAD: { location: [8, 4], type: 'dock', name: 'T1顶' },
    R_T1_ML: { location: [5, 6], type: 'route', name: 'R2' },
    T1_SIDE_U: { location: [7, 6], type: 'dock', name: 'T1侧上' },
    T1_SIDE_L: { location: [7, 9], type: 'dock', name: 'T1侧下' },
    R_T1_BL: { location: [5, 11], type: 'route', name: 'R3' },
    R_MID: { location: [11, 11], type: 'route', name: 'RM' },
    T2_HEAD: { location: [14, 4], type: 'dock', name: 'T2顶' },
    T2_SIDE_U: { location: [13, 6], type: 'dock', name: 'T2侧上' },
    T2_SIDE_L: { location: [13, 9], type: 'dock', name: 'T2侧下' },
    R_T2_TR: { location: [17, 4], type: 'route', name: 'R4' },
    R_T2_BR: { location: [17, 11], type: 'route', name: 'R5' }
  }
};

// --- 2. 动态任务数据 (Test Cases) ---
// 也是业务数据，定义了 AGV 怎么跑
const safetyTestCase = [
  { x: 5, y: 2, label: "1. 初始上货 (Loading)", wait: 1000 },
  { x: 5, y: 4, label: "2. 前往 R1 路由点", wait: 0 },
  { x: 8, y: 4, label: "3. T1 顶部供料", wait: 800 },
  { x: 5, y: 4, label: "4. 退回 R1 路由点", wait: 0 },
  { x: 5, y: 6, label: "5. 前往 R2 路由点", wait: 0 },
  { x: 7, y: 6, label: "6. T1 左上工位", wait: 800 },
  { x: 7, y: 9, label: "7. T1 左下工位", wait: 800 },
  { x: 5, y: 9, label: "8. 退回主通道", wait: 0 },
  { x: 5, y: 11, label: "9. 前往底部通道", wait: 0 },
  { x: 13, y: 9, label: "10. T2 左下工位", wait: 800 },
  { x: 13, y: 6, label: "11. T2 左上工位", wait: 800 },
  { x: 17, y: 6, label: "12. 绕行右侧路由", wait: 0 },
  { x: 17, y: 4, label: "13. 准备进入顶部", wait: 0 },
  { x: 14, y: 4, label: "14. T2 顶部供料", wait: 1000 },
  { x: 5, y: 2, label: "15. 返回上货点", wait: 0 }
];

// --- 3. 业务逻辑方法 ---

function loadSafetyInspection() {
  currentScenario.value = 'safety';

  // 重置 Store 状态
  store.reset();

  // 注入命令队列 (Command Queue)
  store.loadCommandQueue(safetyTestCase);
}

// 页面加载时不自动播放，但可以预加载默认配置
onMounted(() => {
  // 可选：初始化时不加载任何 Case，或者默认选中一个
  // loadSafetyInspection(); 
});
</script>

<style scoped>
.layout-container {
  display: flex;
  width: 100vw;
  height: 100vh;
  background: #f5f5f5;
  overflow: hidden;
}

.main-content {
  flex: 1;
  display: flex;
  width: 100%;
  height: 100%;
}

.panel-area {
  width: 340px;
  flex-shrink: 0;
  border-right: 1px solid #ddd;
  background: white;
  z-index: 20; /* 提高层级 */
  box-shadow: 4px 0 15px rgba(0,0,0,0.05);
}

.vis-area {
  flex: 1;
  position: relative;
  background: #ECEFF1;
}

.vis-area.full-width {
  width: 100%;
}

/* --- 新增：玻璃拟态工具栏样式 --- */
.floating-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
  padding: 12px 20px;
  
  /* 玻璃拟态核心样式 */
  background: rgba(255, 255, 255, 0.85);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 255, 255, 0.3);
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
  border-radius: 16px;
  
  transition: all 0.3s ease;
}

.toolbar-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.toolbar-title {
  font-weight: 800;
  color: #2c3e50;
  font-size: 16px;
  letter-spacing: 0.5px;
}

.divider {
  color: #bdc3c7;
  font-size: 14px;
}

.toolbar-label {
  font-size: 13px;
  color: #7f8c8d;
  font-weight: 500;
}

.toolbar-right {
  display: flex;
  gap: 10px;
}

/* 漂亮的按钮样式 */
.glass-btn {
  padding: 8px 16px;
  font-size: 13px;
  border: 1px solid rgba(0,0,0,0.1);
  background: rgba(255,255,255,0.5);
  border-radius: 8px;
  cursor: pointer;
  color: #555;
  font-weight: 600;
  transition: all 0.2s;
  display: flex;
  align-items: center;
  gap: 6px;
}

.glass-btn:hover {
  background: white;
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(0,0,0,0.1);
  color: #2196F3;
}

.glass-btn.active {
  background: #2196F3;
  color: white;
  border-color: #2196F3;
  box-shadow: 0 4px 12px rgba(33, 150, 243, 0.3);
}
</style>
