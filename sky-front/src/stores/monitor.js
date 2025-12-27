// src/stores/monitor.js
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export const useMonitorStore = defineStore('monitor', () => {
  // --- 1. 事件日志 State ---
  const events = ref([])
  const totalEventCount = ref(0)
  const MAX_EVENTS = 50 // 前端只保留最近 50 条，避免 DOM 卡顿

  // --- 2. 图表/指标 State ---
  // 假设数据结构是 ECharts 需要的数组
  const chartData = ref({
    machine: { labels: [], data: [] },
    agv: { labels: [], data: [] },
    job: { labels: [], data: [] }
  })
  
  // 关键指标 (用于卡片显示)
  const keyMetrics = ref({
    efficiency: { label: '系统效率', value: '0%', icon: '⚡', type: 'primary' },
    utilization: { label: '设备利用率', value: '0%', icon: '📈', type: 'success' },
    // ... 其他指标
  })

  // --- Actions: 事件处理 ---
  /**
   * 添加事件
   * @param {Object} payload - { title, message, type, idx }
   */
  function addEvent(payload) {
    const { title, message = '', type = 'info', idx = 0 } = payload
    
    // 构造新事件
    const newEvent = {
      id: Date.now() + Math.random(), // 唯一ID
      timestamp: new Date(),
      idx, // 时间步
      title,
      message,
      type
    }

    events.value.push(newEvent)
    totalEventCount.value++

    // 维持队列长度
    if (events.value.length > MAX_EVENTS) {
      events.value.shift()
    }
  }

  function clearEvents() {
    events.value = []
    // totalEventCount.value = 0 // 通常不清空历史总数
  }

  // --- Actions: 图表更新 ---
  /**
   * 更新图表数据 (通常在 SSE 回调中调用)
   * @param {Object} data - { machine: [], agv: [], job: [] }
   */
  function updateMetrics(data) {
    if (data.machine) chartData.value.machine = data.machine
    if (data.agv) chartData.value.agv = data.agv
    if (data.job) chartData.value.job = data.job
    
    if (data.keyMetrics) {
        keyMetrics.value = { ...keyMetrics.value, ...data.keyMetrics }
    }
  }

  return {
    events,
    totalEventCount,
    chartData,
    keyMetrics,
    addEvent,
    clearEvents,
    updateMetrics
  }
})