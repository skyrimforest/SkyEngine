<template>
    <div class="metrics-panel">
        <div class="panel-header">
            <h3>📊 {{ title }}</h3>
        </div>

        <div class="metrics-grid">
            <div v-for="metric in metricsArray" :key="metric.label" class="metric-card"
                :class="metric.type || 'default'">
                <div class="metric-icon">{{ metric.icon }}</div>
                <div class="metric-content">
                    <div class="metric-label">{{ metric.label }}</div>
                    <div class="metric-value">{{ metric.value }}</div>
                    <div v-if="metric.detail" class="metric-detail">{{ metric.detail }}</div>
                </div>
            </div>
        </div>

        <div class="chart-section" v-if="showChart">
            <h4>实时监控图表</h4>
            <div class="chart-list">

                <div class="chart-item" @click="openBigChart('machine')">
                    <div class="chart-info">
                        <span class="chart-title">机器负载分布</span>
                        <span class="chart-tag">Load</span>
                    </div>
                    <div class="mini-chart-wrapper">
                        <v-chart class="chart-canvas" :option="miniMachineOption" autoresize />
                    </div>
                </div>

                <div class="chart-item" @click="openBigChart('agv')">
                    <div class="chart-info">
                        <span class="chart-title">AGV 任务统计</span>
                        <span class="chart-tag success">Transport</span>
                    </div>
                    <div class="mini-chart-wrapper">
                        <v-chart class="chart-canvas" :option="miniAgvOption" autoresize />
                    </div>
                </div>

                <div class="chart-item" @click="openBigChart('job')">
                    <div class="chart-info">
                        <span class="chart-title">任务延迟趋势</span>
                        <span class="chart-tag warning">Latency</span>
                    </div>
                    <div class="mini-chart-wrapper">
                        <v-chart class="chart-canvas" :option="miniJobOption" autoresize />
                    </div>
                </div>
            </div>
        </div>

        <slot></slot>

        <el-dialog v-model="dialogVisible" :title="currentBigChartTitle" width="60%" align-center append-to-body
            class="chart-dialog">
            <div class="big-chart-container">
                <v-chart class="big-chart" :option="currentBigChartOption" autoresize />
            </div>
        </el-dialog>
    </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { useMonitorStore } from '@/stores/monitor'
// --- ECharts 引入 ---
import VChart from "vue-echarts";
import { use } from "echarts/core";
import { LineChart, BarChart } from "echarts/charts";
import { CanvasRenderer } from "echarts/renderers";
import {
    TitleComponent,
    TooltipComponent,
    LegendComponent,
    GridComponent,
} from "echarts/components";

use([
    CanvasRenderer,
    LineChart,
    BarChart,
    TitleComponent,
    TooltipComponent,
    LegendComponent,
    GridComponent,
]);

// --- Props (只保留纯 UI 控制的 Props) ---
const props = defineProps({
    title: { type: String, default: '关键指标' },
    showChart: { type: Boolean, default: true }
})

// --- Store ---
const monitorStore = useMonitorStore()

// --- 1. 修复 metricsArray 计算 ---
// 从 store.keyMetrics 转换数组
const metricsArray = computed(() => {
    if (!monitorStore.keyMetrics) return []
    return Object.values(monitorStore.keyMetrics)
})

// --- ECharts 配置生成器 ---
const createMiniOption = (type, data, color) => {
    const isLine = type === 'line'
    return {
        grid: { top: 5, bottom: 5, left: 5, right: 5 },
        xAxis: { type: 'category', show: false },
        yAxis: { type: 'value', show: false },
        series: [{
            data: data || [], // 防空保护
            type: type,
            smooth: true,
            showSymbol: false,
            itemStyle: { color: color },
            areaStyle: isLine ? { opacity: 0.2, color: color } : undefined,
            barWidth: '60%'
        }],
        animationDuration: 500
    }
}

const createBigOption = (type, data, labels, title, color) => {
    return {
        title: { text: title, left: 'center' },
        tooltip: { trigger: 'axis' },
        grid: { top: 50, bottom: 30, left: 50, right: 20 },
        xAxis: { type: 'category', data: labels || [] },
        yAxis: { type: 'value' },
        series: [{
            data: data || [],
            type: type,
            smooth: true,
            itemStyle: { color: color },
            barWidth: '40%',
            markLine: type === 'line' ? { data: [{ type: 'average', name: 'Avg' }] } : undefined
        }]
    }
}

// --- 2. 修复迷你图 Options (全部从 Store 读取) ---

// 机器负载
const miniMachineOption = computed(() =>
    createMiniOption('bar', monitorStore.chartData.machine.data, '#667eea')
)

// AGV 负载 (之前报错是因为用了 props.agvData，现在改为 store)
const miniAgvOption = computed(() =>
    createMiniOption('bar', monitorStore.chartData.agv.data, '#4CAF50')
)

// 任务延迟 (改为 store)
const miniJobOption = computed(() =>
    createMiniOption('line', monitorStore.chartData.job.data, '#FF9800')
)

// --- 3. 修复弹窗大图逻辑 ---
const dialogVisible = ref(false)
const currentBigChartTitle = ref('')
const currentBigChartOption = ref({})

const openBigChart = (type) => {
    // 从 Store 获取完整数据 (data + labels)
    const chartData = monitorStore.chartData[type] || { data: [], labels: [] }

    if (type === 'machine') {
        currentBigChartTitle.value = '机器负载详情'
        currentBigChartOption.value = createBigOption('bar', chartData.data, chartData.labels, 'Machine Load', '#667eea')
    } else if (type === 'agv') {
        currentBigChartTitle.value = 'AGV 运输统计'
        currentBigChartOption.value = createBigOption('bar', chartData.data, chartData.labels, 'AGV Load', '#4CAF50')
    } else if (type === 'job') {
        currentBigChartTitle.value = '任务处理延迟趋势'
        currentBigChartOption.value = createBigOption('line', chartData.data, chartData.labels, 'Job Latency (ms)', '#FF9800')
    }
    dialogVisible.value = true
}
</script>

<style scoped>
.metrics-grid {
    display: grid;
    /* 强制两列，且宽度相等 */
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    padding: 16px;
    /* 让所有格子的高度自动对齐到最高的那一个 */
    align-items: stretch;
}

.metric-card {
    /* 关键点：让卡片占满格子的全部高度 */
    height: 100%;
    /* 关键点：设置一个最小高度，保证视觉统一 */
    min-height: 80px;

    /* 加上 box-sizing 防止 padding 撑大 */
    box-sizing: border-box;

    display: flex;
    align-items: center;
    /* 垂直居中图标和文字 */
    gap: 12px;
    padding: 14px;
    border-radius: 10px;
    background: #f8f9fa;
    border-left: 4px solid #667eea;
    transition: all 0.3s ease;
}

.metric-content {
    flex: 1;
    /* 关键点：防止长文字撑破布局 */
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
    /* 内容垂直居中 */
}

.metric-label {
    font-size: 11px;
    color: #666;
    margin-bottom: 4px;
    /* 单行省略号 */
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.metric-value {
    font-size: 18px;
    font-weight: bold;
    color: #333;
    line-height: 1.2;
}

.metric-detail {
    font-size: 10px;
    color: #999;
    margin-top: 2px;
    /* 如果有的卡片没 detail，会导致高度不一，这里可以固定高度占位，或者允许高度自适应但卡片整体对齐 */
    min-height: 14px;
}

/* 样式保持不变，直接复用你之前的 CSS */
.metrics-panel {
    flex-shrink: 0;
    background: white;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    overflow: hidden;
    display: flex;
    flex-direction: column;
}

.panel-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 16px;
}

.panel-header h3 {
    margin: 0;
    font-size: 16px;
    font-weight: bold;
}


.metric-card.primary {
    border-left-color: #667eea;
    grid-column: 1 / -1;
}

.metric-card.success {
    border-left-color: #4CAF50;
}

.metric-card.warning {
    border-left-color: #FF9800;
}

.metric-card.danger {
    border-left-color: #F44336;
}

.metric-card.info {
    border-left-color: #2196F3;
}

.metric-icon {
    font-size: 20px;
    flex-shrink: 0;
}

.metric-content {
    flex: 1;
    overflow: hidden;
}

.metric-label {
    font-size: 11px;
    color: #666;
    margin-bottom: 2px;
}

.metric-value {
    font-size: 18px;
    font-weight: bold;
    color: #333;
}

.metric-detail {
    font-size: 10px;
    color: #999;
}

.chart-section {
    padding: 0 16px 16px 16px;
    border-top: 1px solid #e8e8e8;
}

.chart-section h4 {
    margin: 12px 0;
    font-size: 13px;
    font-weight: 600;
    color: #666;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.chart-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.chart-item {
    background: white;
    border: 1px solid #eee;
    border-radius: 8px;
    padding: 10px;
    cursor: pointer;
    transition: all 0.2s ease;
    position: relative;
}

.chart-item:hover {
    border-color: #667eea;
    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.15);
    transform: translateY(-2px);
}

.chart-info {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.chart-title {
    font-size: 12px;
    font-weight: 600;
    color: #333;
}

.chart-tag {
    font-size: 10px;
    padding: 2px 6px;
    background: #f0f2ff;
    color: #667eea;
    border-radius: 4px;
    font-weight: 500;
}

.chart-tag.success {
    background: #f0f9eb;
    color: #67c23a;
}

.chart-tag.warning {
    background: #fdf6ec;
    color: #e6a23c;
}

.mini-chart-wrapper {
    height: 60px;
    width: 100%;
    pointer-events: none;
}

.chart-canvas {
    width: 100%;
    height: 100%;
}

.big-chart-container {
    height: 400px;
    width: 100%;
}

.big-chart {
    width: 100%;
    height: 100%;
}
</style>