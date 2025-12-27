<template>
    <div class="event-panel">
        <div class="event-header">
            <div class="header-left">
                <h3>{{ title }}</h3>
                <span class="event-counter" v-if="monitorStore.totalEventCount > 0">
                    Total: {{ monitorStore.totalEventCount }}
                </span>
            </div>
            <button @click="monitorStore.clearEvents" class="clear-btn" title="清空">×</button>
        </div>

        <div class="event-list" ref="eventListRef">
            <div v-if="monitorStore.events.length === 0" class="no-events">
                <span>暂无系统日志</span>
            </div>

            <transition-group name="event-list-anim" tag="div" v-else>
                <div v-for="event in monitorStore.events" :key="event.id" class="event-item"
                    :class="['event-' + event.type]">
                    <div class="event-meta">
                        <span class="event-time">{{ formatTime(event.timestamp) }}</span>
                        <span class="event-idx">#{{ event.idx }}</span>
                    </div>
                    <div class="event-content">
                        <span class="event-icon">{{ getEventIcon(event.type) }}</span>
                        <div class="event-text">
                            <div class="event-title">{{ event.title }}</div>
                            <div v-if="event.message" class="event-message">{{ event.message }}</div>
                        </div>
                    </div>
                </div>
            </transition-group>
        </div>
    </div>
</template>

<script setup>
import { ref, watch, nextTick } from 'vue'
import { useMonitorStore } from '@/stores/monitor' // 引入新 Store

defineProps({
    title: { type: String, default: '📋 系统事件' }
})

const monitorStore = useMonitorStore()
const eventListRef = ref(null)

// 工具函数保持不变...
const eventTypeMap = { success: '✅', warning: '⚠️', error: '❌', info: 'ℹ️', task: '📌', agv: '🚛', machine: '⚙️' }
function getEventIcon(type) { return eventTypeMap[type] || 'ℹ️' }
function formatTime(ts) { return new Date(ts).toLocaleTimeString('zh-CN', { hour12: false }) }

// 监听 Store 变化实现自动滚动
watch(
    () => monitorStore.events.length,
    () => {
        nextTick(() => {
            if (eventListRef.value) {
                eventListRef.value.scrollTo({
                    top: eventListRef.value.scrollHeight,
                    behavior: 'smooth'
                })
            }
        })
    }
)
</script>
<style scoped>
.event-panel {
    display: flex;
    flex-direction: column;
    /* 关键：占据父容器剩余空间，并设置最小高度 */
    flex: 1;
    min-height: 200px;
    background: white;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    overflow: hidden;
}

/* 顶部 Header */
.event-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    flex-shrink: 0;
}

.header-left {
    display: flex;
    align-items: baseline;
    gap: 8px;
}

.event-header h3 {
    margin: 0;
    font-size: 14px;
    font-weight: 600;
}

.event-counter {
    font-size: 11px;
    opacity: 0.8;
    background: rgba(0, 0, 0, 0.2);
    padding: 1px 6px;
    border-radius: 10px;
}

.clear-btn {
    background: rgba(255, 255, 255, 0.2);
    border: none;
    color: white;
    width: 24px;
    height: 24px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 16px;
    line-height: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: all 0.2s;
}

.clear-btn:hover {
    background: rgba(255, 255, 255, 0.4);
}

/* 列表区域 */
.event-list {
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    /* 正常的向下排列 */
    gap: 8px;
    scroll-behavior: smooth;
    /* 平滑滚动 */
}

.no-events {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    color: #999;
    font-size: 13px;
}

/* 单个事件项 */
.event-item {
    display: flex;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    background: #f8f9fa;
    border-left: 3px solid #ccc;
    font-size: 12px;
    animation: slideIn 0.3s ease-out;
}

@keyframes slideIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* 左侧元数据 (时间 + IDX) */
.event-meta {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    min-width: 55px;
    text-align: right;
    gap: 2px;
    padding-top: 2px;
}

.event-time {
    color: #999;
    font-size: 10px;
    font-family: monospace;
}

.event-idx {
    font-family: 'Consolas', 'Monaco', monospace;
    font-size: 10px;
    color: #667eea;
    background: rgba(102, 126, 234, 0.1);
    padding: 1px 4px;
    border-radius: 3px;
    font-weight: 600;
}

/* 右侧内容 */
.event-content {
    flex: 1;
    display: flex;
    gap: 8px;
    min-width: 0;
    /* 防止 flex 子项溢出 */
}

.event-icon {
    font-size: 14px;
    padding-top: 1px;
}

.event-text {
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.event-title {
    font-weight: 600;
    color: #333;
    line-height: 1.4;
}

.event-message {
    color: #666;
    font-size: 11px;
    line-height: 1.3;
}

/* 状态颜色 */
.event-success {
    border-left-color: #4CAF50;
    background: #f1f8f4;
}

.event-warning {
    border-left-color: #ff9800;
    background: #fff8f0;
}

.event-error {
    border-left-color: #f44336;
    background: #fef5f5;
}

.event-info {
    border-left-color: #2196f3;
    background: #f0f7ff;
}

.event-task {
    border-left-color: #9c27b0;
    background: #f8f0ff;
}

.event-agv {
    border-left-color: #00bcd4;
    background: #f0fffe;
}

.event-machine {
    border-left-color: #795548;
    background: #faf5f2;
}

/* 滚动条美化 */
.event-list::-webkit-scrollbar {
    width: 6px;
}

.event-list::-webkit-scrollbar-track {
    background: transparent;
}

.event-list::-webkit-scrollbar-thumb {
    background: #d0d0d0;
    border-radius: 3px;
}

.event-list::-webkit-scrollbar-thumb:hover {
    background: #b0b0b0;
}

/* 列表过渡动画 (Vue transition-group) */
.event-list-anim-enter-active,
.event-list-anim-leave-active {
    transition: all 0.3s ease;
}

.event-list-anim-enter-from {
    opacity: 0;
    transform: translateX(-10px);
}

.event-list-anim-leave-to {
    opacity: 0;
    transform: translateX(10px);
}
</style>