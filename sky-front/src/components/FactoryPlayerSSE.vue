<template>
  <div class="layout-container">

    <div class="main-content">
      <div v-if="!hideControlPanel" class="panel-area">
        <ControlPanel />
      </div>

      <div class="vis-area" :class="{ 'full-width': hideControlPanel }">
        <FactoryVisualization :static-config="topologyConfig" :baseGridSize="40" :defaultGridWidth="20"
          :defaultGridHeight="14">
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
import { ref, computed, onMounted } from 'vue';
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

// --- 默认硬编码配置（向后兼容）---
const defaultTopologyConfig = {
  zones: [
    // 业务区域
    { id: "zone_pickup", name: "⚠ 取货区", area: { x: 1, y: 2, w: 3, h: 10 }, type: "restricted", color: "rgba(255, 235, 59, 0.15)" },
    { id: "workbench_1", name: "作业台 1", area: { x: 9, y: 5, w: 3, h: 6 }, type: "workbench", color: "rgba(0, 20, 150, 0.5)" },
    { id: "workbench_2", name: "作业台 2", area: { x: 15, y: 5, w: 3, h: 6 }, type: "workbench", color: "rgba(0, 20, 150, 0.5)" },
    { id: "obstacle_1", name: "墙", area: { x: 6, y: 1, w: 1, h: 7 }, type: "obstacle", color: "rgba(0, 20, 150, 0.5)" },
  ],
  machines: {
    MACHINE_1_1: { id: "TABLE_1_MACHINE_1", name: "PLC 1-2", location: [10, 6], status: 'WORKING' },
    MACHINE_1_2: { id: "TABLE_1_MACHINE_2", name: "PLC 1-1", location: [10, 9], status: 'WORKING' },
    MACHINE_2_1: { id: "TABLE_2_MACHINE_1", name: "PLC 2-2", location: [16, 6], status: 'IDLE' },
    MACHINE_2_2: { id: "TABLE_2_MACHINE_2", name: "PLC 2-1", location: [16, 9], status: 'IDLE' },
  },
  waypoints: {
    AGV_LOAD: { id: "AGV_LOAD", location: [5, 2], type: 'dock', name: '上货' },
    T1_HEAD: { id: "T1_HEAD", location: [10, 4], type: 'dock', name: 'T1顶' },
    T1_SIDE_U: { id: "T1_SIDE_U", location: [8, 6], type: 'dock', name: 'T1侧上' },
    T1_SIDE_L: { id: "T1_SIDE_L", location: [8, 9], type: 'dock', name: 'T1侧下' },
    T2_HEAD: { id: "T2_HEAD", location: [16, 4], type: 'dock', name: 'T2顶' },
    T2_SIDE_U: { id: "T2_SIDE_U", location: [14, 6], type: 'dock', name: 'T2侧上' },
    T2_SIDE_L: { id: "T2_SIDE_L", location: [14, 9], type: 'dock', name: 'T2侧下' },


    R_T6: { id: "R_T2_BR", location: [5, 11], type: 'route', name: 'R6' },
    R_T7: { id: "R_T2_BR", location: [8, 11], type: 'route', name: 'R7' },
    R_T8: { id: "R_T2_TR", location: [8, 4], type: 'route', name: 'R8' },
    R_T9: { id: "R_T2_TR", location: [14, 4], type: 'route', name: 'R9' },
    R_T10: { id: "R_T2_TR", location: [14, 11], type: 'route', name: 'R10' },

  }
};

// --- 1. 响应式拓扑配置 ---
// 优先使用已加载的配置，否则使用默认配置
const topologyConfig = computed(() => {
  return store.currentTopologyConfig || defaultTopologyConfig;
});

// --- 2. 动态任务数据 (Test Cases) ---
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
  store.reset();
  store.loadCommandQueue(safetyTestCase);
}

onMounted(() => {
  // 可选：初始化时不加载任何 Case，或者默认选中一个
  // loadSafetyInspection(); 
});
</script>

<style scoped>
@import './styles/FactoryPlayerSSE.css';
</style>
