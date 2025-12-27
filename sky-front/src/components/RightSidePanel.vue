<template>
  <div class="right-side-panel">
    <div class="panel-content">
      
      <ConfigPanel
        :title="configPanelTitle"
        :playback-speed="playbackSpeed"
        :lerp-factor="lerpFactor"
        :show-paths="showPaths"
        :show-grid="showGrid"
        :show-labels="showLabels"
        :show-status="showStatus"
        @update:playback-speed="$emit('update:playback-speed', $event)"
        @update:lerp-factor="$emit('update:lerp-factor', $event)"
        @update:show-paths="$emit('update:show-paths', $event)"
        @update:show-grid="$emit('update:show-grid', $event)"
        @update:show-labels="$emit('update:show-labels', $event)"
        @update:show-status="$emit('update:show-status', $event)"
      >
        <slot name="config-extra"></slot>
      </ConfigPanel>

      <MetricsPanel :show-chart="showChart">
        <slot name="metrics-extra"></slot>
      </MetricsPanel>

      <EventPanel :title="eventPanelTitle" />
      
    </div>
  </div>
</template>

<script setup>
// 不需要引入 ref(null) 给 eventPanel 了
import ConfigPanel from './ConfigPanel.vue'
import MetricsPanel from './MetricsPanel.vue'
import EventPanel from './EventPanel.vue'

defineProps({
  // ConfigPanel 相关 Props 保持不变 (UI 控制类)
  configPanelTitle: { type: String, default: '配置选项' },
  playbackSpeed: { type: Number, default: 1000 },
  lerpFactor: { type: Number, default: 0.15 },
  showPaths: { type: Boolean, default: true },
  showGrid: { type: Boolean, default: true },
  showLabels: { type: Boolean, default: true },
  showStatus: { type: Boolean, default: true },

  // MetricsPanel 相关 (只剩 UI 开关)
  showChart: { type: Boolean, default: true },

  // EventPanel 相关 (只剩标题)
  eventPanelTitle: { type: String, default: '📋 系统事件' }
})

defineEmits([
  'update:playback-speed', 'update:lerp-factor', 
  'update:show-paths', 'update:show-grid', 
  'update:show-labels', 'update:show-status'
])
</script>

<style scoped>
.right-side-panel {
  width: 340px;
  height: 100%;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
  box-sizing: border-box;
  /* 移除 overflow-y: auto，由内部 panel-content 负责滚动 */
  overflow: hidden; 
}

.panel-content {
  display: flex;
  flex-direction: column;
  gap: 16px;
  flex: 1;
  min-height: 0; 
  padding: 12px 12px 20px 8px; /* 留出阴影空间 */
  overflow-y: auto;
  overflow-x: hidden;
}

/* 滚动条美化 */
.panel-content::-webkit-scrollbar {
  width: 6px;
}
.panel-content::-webkit-scrollbar-track {
  background: transparent;
}
.panel-content::-webkit-scrollbar-thumb {
  background: #ccc;
  border-radius: 3px;
}
</style>