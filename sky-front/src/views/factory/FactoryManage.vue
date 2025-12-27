<template>
  <div class="factory-manage-container">
    <!-- 左侧：控制面板 -->
    <div class="left-panel">
      <ControlPanel />
    </div>

    <!-- 中间：工厂可视化 -->
    <div class="middle-panel">
      <FactoryPlayerSSE :hide-control-panel="true" :on-load-data="loadTestData" />
    </div>

    <!-- 右侧：打包面板 -->
    <RightSidePanel
      ref="rightPanelRef"
      config-panel-title="配置选项"
      :playback-speed="playbackSpeed"
      :lerp-factor="lerpFactor"
      :show-paths="showPaths"
      :show-grid="showGrid"
      :show-labels="showLabels"
      :show-status="showStatus"
      @update:playback-speed="playbackSpeed = $event"
      @update:lerp-factor="lerpFactor = $event"
      @update:show-paths="showPaths = $event"
      @update:show-grid="showGrid = $event"
      @update:show-labels="showLabels = $event"
      @update:show-status="showStatus = $event"
      metrics-panel-title="关键指标"
      :metrics="metricsData"
      :show-chart="true"
      :chart-data="chartData"
      event-panel-title="📋 系统事件"
    />
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useFactoryStore } from '@/stores/factory'
import FactoryPlayerSSE from '@/components/FactoryPlayerSSE.vue'
import ControlPanel from '@/components/ControlPanel.vue'
import ConfigPanel from '@/components/ConfigPanel.vue'
import MetricsPanel from '@/components/MetricsPanel.vue'
import EventPanel from '@/components/EventPanel.vue'
import RightSidePanel from '@/components/RightSidePanel.vue'

const store = useFactoryStore()
const rightPanelRef = ref(null)

// 加载测试数据
const loadTestData = () => {
  const testCase = [
    { x: 5, y: 2, label: "初始上货", wait: 1000 },
    { x: 8, y: 4, label: "T1 顶部供料", wait: 800 },
    { x: 7, y: 6, label: "T1 左上工位", wait: 800 },
    { x: 7, y: 9, label: "T1 左下工位", wait: 800 },
    { x: 13, y: 9, label: "T2 左下工位", wait: 800 },
    { x: 14, y: 4, label: "T2 顶部供料", wait: 1000 },
    { x: 5, y: 2, label: "返回上货点", wait: 0 }
  ]
  store.loadCommandQueue(testCase)
  if (rightPanelRef.value?.eventPanelRef?.value) {
    rightPanelRef.value.eventPanelRef.value.addEvent('数据已加载', '已加载默认测试用例', 'success')
  }
}

// 配置状态
const playbackSpeed = ref(1000)
const lerpFactor = ref(0.15)
const showPaths = ref(true)
const showGrid = ref(true)
const showLabels = ref(true)
const showStatus = ref(true)

// 计算关键指标
const metricsData = computed(() => {
  const state = store.currentState || {}
  const gridState = state.grid_state || {}
  const machines = state.machines || []
  
  const activeAGVs = gridState.is_active?.filter(Boolean).length || 0
  const totalAGVs = gridState.positions_xy?.length || 1
  const machineList = Array.isArray(machines) ? machines : Object.values(machines)
  const workingMachines = machineList.filter(m => m.status === 'WORKING').length
  const totalMachines = machineList.length || 1
  const brokenMachines = machineList.filter(m => m.status === 'BROKEN').length
  const activeTasks = state.active_transfers?.length || 0
  
  const efficiency = Math.round(
    ((activeAGVs / totalAGVs) * 0.6 + (workingMachines / totalMachines) * 0.4) * 100
  )
  
  const utilization = Math.round((workingMachines / totalMachines) * 100)
  
  return {
    efficiency: {
      icon: '⚡',
      label: '系统效率',
      value: efficiency + '%',
      type: 'primary'
    },
    utilization: {
      icon: '📈',
      label: '设备利用率',
      value: utilization + '%',
      type: 'success'
    },
    throughput: {
      icon: '🚀',
      label: '任务吞吐量',
      value: activeTasks,
      type: 'info'
    },
    agvStatus: {
      icon: '🚛',
      label: '活跃AGV',
      value: `${activeAGVs}/${totalAGVs}`,
      detail: '活跃设备',
      type: 'info'
    },
    idleRate: {
      icon: '💤',
      label: 'AGV闲置率',
      value: Math.round(((totalAGVs - activeAGVs) / totalAGVs) * 100) + '%',
      type: 'warning'
    },
    errorRate: {
      icon: '⚠️',
      label: '故障率',
      value: totalMachines > 0 ? Math.round((brokenMachines / totalMachines) * 100) + '%' : '0%',
      type: 'danger'
    }
  }
})

// 图表数据
const chartData = computed(() => {
  const state = store.currentState || {}
  const gridState = state.grid_state || {}
  const machines = state.machines || []
  
  const activeAGVs = gridState.is_active?.filter(Boolean).length || 0
  const totalAGVs = gridState.positions_xy?.length || 1
  const machineList = Array.isArray(machines) ? machines : Object.values(machines)
  const workingMachines = machineList.filter(m => m.status === 'WORKING').length
  const totalMachines = machineList.length || 1
  
  const agvUtilization = Math.round((activeAGVs / totalAGVs) * 100)
  const machineUtilization = Math.round((workingMachines / totalMachines) * 100)
  const systemHealth = 100 - Math.round((machineList.filter(m => m.status === 'BROKEN').length / totalMachines) * 100)
  
  return [
    { label: '系统效率', value: Math.round((agvUtilization * 0.6 + machineUtilization * 0.4)), color: 'linear-gradient(90deg, #667eea, #764ba2)' },
    { label: '设备利用率', value: machineUtilization, color: 'linear-gradient(90deg, #4CAF50, #81C784)' },
    { label: '系统健康度', value: systemHealth, color: 'linear-gradient(90deg, #2196F3, #64B5F6)' }
  ]
})
</script>

<style scoped>
.factory-manage-container {
  display: flex;
  height: 100vh;
  background: #f5f7fa;
  gap: 12px;
  padding: 12px;
  box-sizing: border-box;
  overflow: hidden;
}

/* 左侧：控制面板 */
.left-panel {
  width: 280px;
  flex-shrink: 0;
  height: 100%;
  overflow-y: auto;
}

/* 中间：工厂可视化 */
.middle-panel {
  flex: 1;
  background: white;
  border-radius: 12px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
  height: 100%;
  overflow: hidden;
}

/* 滚动条美化 */
.left-panel::-webkit-scrollbar {
  width: 8px;
}

.left-panel::-webkit-scrollbar-track {
  background: transparent;
  margin: 4px 0;
}

.left-panel::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
  border-radius: 4px;
  border: 2px solid transparent;
  background-clip: content-box;
}

.left-panel::-webkit-scrollbar-thumb:hover {
  background: linear-gradient(180deg, #5568d3 0%, #6a3f8f 100%);
  background-clip: content-box;
}
</style>

