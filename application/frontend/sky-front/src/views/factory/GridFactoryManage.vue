<template>
  <div class="grid-factory-manage-container">
    <!-- 左侧：控制面板 -->
    <div class="left-panel">
      <ControlPanel />
    </div>

    <!-- 中间：工厂可视化 -->
    <div class="middle-panel">
      <FactoryPlayerSSE :hide-control-panel="true" :on-load-data="loadTestData" />
    </div>

    <!-- 右侧：配置和指标 -->
    <RightSidePanel
      ref="rightPanelRef"
      config-panel-title="⚙️ 网格配置"
      :playback-speed="playbackSpeed"
      :lerp-factor="smoothness"
      :show-paths="showPaths"
      :show-grid="showGrid"
      :show-labels="showLabels"
      :show-status="showStatus"
      @update:playback-speed="playbackSpeed = $event"
      @update:lerp-factor="smoothness = $event"
      @update:show-paths="showPaths = $event"
      @update:show-grid="showGrid = $event"
      @update:show-labels="showLabels = $event"
      @update:show-status="showStatus = $event"
      metrics-panel-title="📊 性能指标"
      :metrics="metricsData"
      :show-chart="true"
      :chart-data="chartData"
      event-panel-title="📋 系统事件"
    >
      <template #config-extra>
        <div class="extra-config-section">
          <h4>网格参数</h4>

          <div class="config-item">
            <label>网格尺寸</label>
            <div class="slider-group">
              <input
                type="range"
                v-model="gridSize"
                min="20"
                max="80"
                step="5"
                class="config-slider"
              />
              <span class="slider-value">{{ gridSize }}px</span>
            </div>
          </div>

          <div class="config-item">
            <label>高级选项</label>
            <div class="checkbox-group">
              <label class="checkbox-label">
                <input type="checkbox" v-model="collisionDetection" />
                <span>碰撞检测</span>
              </label>
              <label class="checkbox-label">
                <input type="checkbox" v-model="safetyZones" />
                <span>安全区域警告</span>
              </label>
            </div>
          </div>
        </div>
      </template>

      <template #metrics-extra>
        <div class="extra-metrics-section">
          <h4>统计摘要</h4>
          <div class="summary-item">
            <span>总运行时间</span>
            <span class="summary-value">{{ metrics.runtime }}s</span>
          </div>
          <div class="summary-item">
            <span>总路径长度</span>
            <span class="summary-value">{{ metrics.totalDistance }}m</span>
          </div>
          <div class="summary-item">
            <span>能耗估算</span>
            <span class="summary-value">{{ metrics.energyUsage }}kWh</span>
          </div>
        </div>
      </template>
    </RightSidePanel>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useFactoryStore } from '@/stores/factory'
import { apiGet, API_ROUTES } from '@/utils/api'

import FactoryPlayerSSE from '@/components/FactoryPlayerSSE.vue'
import ControlPanel from '@/components/ControlPanel.vue'
import RightSidePanel from '@/components/RightSidePanel.vue'

const store = useFactoryStore()
const rightPanelRef = ref(null)

onMounted(() => {
  console.log('✅ GridFactoryManage 已挂载')
})

// 加载网格测试数据
const loadTestData = () => {
  const gridTestCase = [
    { x: 5, y: 5, label: '网格初始位置', wait: 500 },
    { x: 10, y: 5, label: '向右移动', wait: 600 },
    { x: 10, y: 10, label: '向下移动', wait: 600 },
    { x: 5, y: 10, label: '向左移动', wait: 600 },
    { x: 5, y: 5, label: '返回起点', wait: 500 },
  ]
  store.loadCommandQueue(gridTestCase)
  if (rightPanelRef.value?.eventPanelRef?.value) {
    rightPanelRef.value.eventPanelRef.value.addEvent(
      '网格数据已加载',
      '已加载网格测试用例',
      'success',
    )
  }
}

// 配置状态
const playbackSpeed = ref(1000)
const gridSize = ref(40)
const smoothness = ref(0.15)
const showPaths = ref(true)
const showGrid = ref(true)
const showLabels = ref(true)
const showStatus = ref(true)
const collisionDetection = ref(false)
const safetyZones = ref(true)

// 计算指标
const metrics = computed(() => {
  const state = store.currentState || {}
  const gridState = state.grid_state || {}
  const machines = state.machines || []
  const timeline = state.env_timeline || 0

  const activeAgvs = gridState.is_active?.filter(Boolean).length || 0
  const totalAgvs = gridState.positions_xy?.length || 1
  const machineList = Array.isArray(machines) ? machines : Object.values(machines)
  const workingMachines = machineList.filter((m) => m.status === 'WORKING').length
  const totalMachines = machineList.length || 1
  const activeTasks = state.active_transfers?.length || 0
  const brokenMachines = machineList.filter((m) => m.status === 'BROKEN').length

  const agvEfficiency = Math.round((activeAgvs / totalAgvs) * 100)
  const machineEfficiency = Math.round((workingMachines / totalMachines) * 100)
  const overall = Math.round(
    agvEfficiency * 0.5 + machineEfficiency * 0.3 + Math.min(activeTasks * 10, 100) * 0.2,
  )

  const runtime = timeline
  const totalDistance = Math.round(timeline * activeAgvs * 0.8)
  const energyUsage = (totalDistance * 0.05).toFixed(2)

  return {
    overall,
    agvEfficiency,
    machineEfficiency,
    activeAgvs,
    totalAgvs,
    workingMachines,
    activeTasks,
    runtime,
    totalDistance,
    energyUsage,
  }
})

// 指标数据
const metricsData = computed(() => {
  return {
    overall: {
      icon: '🎯',
      label: '总体效率',
      value: metrics.value.overall + '%',
      type: 'primary',
    },
    agvEfficiency: {
      icon: '🚛',
      label: 'AGV效率',
      value: metrics.value.agvEfficiency + '%',
      detail: `${metrics.value.activeAgvs}/${metrics.value.totalAgvs} 活跃`,
      type: 'success',
    },
    machineEfficiency: {
      icon: '🏭',
      label: '设备效率',
      value: metrics.value.machineEfficiency + '%',
      detail: `${metrics.value.workingMachines} 台工作中`,
      type: 'success',
    },
    throughput: {
      icon: '📦',
      label: '任务处理',
      value: metrics.value.activeTasks,
      detail: '活跃任务',
      type: 'info',
    },
    responseSpeed: {
      icon: '⏱️',
      label: '平均耗时',
      value: (playbackSpeed.value / 100).toFixed(1),
      detail: '每任务(s)',
      type: 'info',
    },
    warnings: {
      icon: '⚠️',
      label: '异常事件',
      value: metrics.value.machineEfficiency < 50 ? '2' : '0',
      detail: metrics.value.machineEfficiency < 50 ? '2 严重' : '正常',
      type: 'warning',
    },
  }
})

// 图表数据
const chartData = computed(() => {
  const resourceUtilization = Math.round(
    metrics.value.agvEfficiency * 0.5 + metrics.value.machineEfficiency * 0.5,
  )
  const systemLoad = Math.min(
    Math.round(metrics.value.activeTasks * 15 + metrics.value.activeAgvs * 8),
    100,
  )
  const responseSpeed = Math.round(100 - (playbackSpeed.value - 100) / 29)

  return [
    {
      label: '资源利用率',
      value: resourceUtilization,
      color: 'linear-gradient(90deg, #667eea, #764ba2)',
    },
    { label: '系统负载', value: systemLoad, color: 'linear-gradient(90deg, #f093fb, #f5576c)' },
    { label: '响应速度', value: responseSpeed, color: 'linear-gradient(90deg, #4facfe, #00f2fe)' },
  ]
})
</script>
<style scoped>
@import '../styles/GridFactoryManage.css';
</style>
