<template>
  <div class="factory-manage-container">
    <div class="left-panel">
      <ControlPanel />
    </div>

    <div class="middle-panel">
      <FactoryPlayerSSE :hide-control-panel="true" />

      <div class="floating-toolbar-wrapper">
        <div class="floating-toolbar">
          <div class="toolbar-left">
            <span class="toolbar-title">🏭 仿真工作台</span>
            <span class="divider">|</span>
            <span class="toolbar-label">状态: {{ isRunningTest ? '运行中...' : '就绪' }}</span>
          </div>
          <div class="toolbar-right">
            <select v-model="selectedEnvironment" class="plan-select" :disabled="isRunningTest">
              <option value="simulation">仿真环境</option>
              <option value="real">真实现场环境</option>
            </select>
            <select v-model="selectedAlgorithm" class="plan-select" :disabled="isRunningTest">
              <option value="default">默认生产运输</option>
              <option value="greedy">贪心算法优化</option>
            </select>
            <button 
              @click="handleExecutePlan" 
              class="glass-btn primary" 
              :disabled="isRunningTest" 
              title="执行选中的方案"
            >
              🚀 执行
            </button>
          </div>
        </div>
      </div>
    </div>

    <RightSidePanel 
      config-panel-title="⚙️ 仿真配置" 
      :show-chart="true" 
      event-panel-title="📋 系统日志" 
    />
  </div>
</template>

<script setup>
import { ref, onUnmounted } from 'vue'
import { useFactoryStore } from '@/stores/factory'
import { useMonitorStore } from '@/stores/monitor'
// 引入刚才写的测试脚本
import { runFullSystemTest } from '@/scenarios/fullSystemTest'

import FactoryPlayerSSE from '@/components/FactoryPlayerSSE.vue'
import ControlPanel from '@/components/ControlPanel.vue'
import RightSidePanel from '@/components/RightSidePanel.vue'

const store = useFactoryStore()
const monitorStore = useMonitorStore()

const isRunningTest = ref(false)
const selectedEnvironment = ref('simulation') // 环境类型：仿真/真实
const selectedAlgorithm = ref('default') // 算法类型：默认/贪心
let stopTest = null // 用来存储停止函数
let eventSource = null // SSE 连接

/**
 * 执行选中的方案
 */
const handleExecutePlan = () => {
  if (isRunningTest.value) return;

  const environment = selectedEnvironment.value;
  const algorithm = selectedAlgorithm.value;

  console.log(`执行方案: 环境=${environment}, 算法=${algorithm}`);

  isRunningTest.value = true;

  if (environment === 'simulation') {
    // 仿真环境：使用本地打桩数据
    if (algorithm === 'default') {
      handleRunSimulationDefault();
    } else if (algorithm === 'greedy') {
      handleRunSimulationGreedy();
    }
  } else if (environment === 'real') {
    // 真实现场环境：连接后端 SSE
    if (algorithm === 'default') {
      handleRunRealDefault();
    } else if (algorithm === 'greedy') {
      handleRunRealGreedy();
    }
  }
}

/**
 * 仿真环境 - 默认生产运输
 */
const handleRunSimulationDefault = () => {
  console.log('执行: [仿真环境] 默认生产运输');
  
  stopTest = runFullSystemTest(store, monitorStore, () => {
    isRunningTest.value = false;
    stopTest = null;
  });
}

/**
 * 仿真环境 - 贪心算法优化
 */
const handleRunSimulationGreedy = () => {
  console.log('执行: [仿真环境] 贪心算法优化');
  
  stopTest = runFullSystemTest(store, monitorStore, () => {
    isRunningTest.value = false;
    stopTest = null;
  });
}

/**
 * 真实现场环境 - 默认生产运输
 */
const handleRunRealDefault = () => {
  console.log('执行: [真实现场环境] 默认生产运输');
  
  const sseUrl = '/api/factory/schedule/default/stream';
  connectToSSE(sseUrl, () => {
    isRunningTest.value = false;
  });
}

/**
 * 真实现场环境 - 贪心算法优化
 */
const handleRunRealGreedy = () => {
  console.log('执行: [真实现场环境] 贪心算法优化');
  
  const sseUrl = '/api/factory/schedule/greedy/stream';
  connectToSSE(sseUrl, () => {
    isRunningTest.value = false;
  });
}

/**
 * SSE 连接处理函数
 * @param {string} url - SSE 端点 URL
 * @param {Function} onComplete - 完成回调
 */
const connectToSSE = (url, onComplete) => {
  // 清理之前的连接
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }

  // 重置状态
  store.reset();
  monitorStore.clear();

  try {
    eventSource = new EventSource(url);

    // 处理快照数据（工厂环境）
    eventSource.addEventListener('snapshot', (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log('[SSE-snapshot]', data);
        store.pushSnapshot(data);
      } catch (err) {
        console.error('[SSE-snapshot] 解析失败:', err);
      }
    });

    // 处理指标数据（监控）
    eventSource.addEventListener('metrics', (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log('[SSE-metrics]', data);
        monitorStore.pushMetrics(data);
      } catch (err) {
        console.error('[SSE-metrics] 解析失败:', err);
      }
    });

    // 处理事件数据（日志）
    eventSource.addEventListener('event', (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log('[SSE-event]', data);
        monitorStore.pushEvent(data);
      } catch (err) {
        console.error('[SSE-event] 解析失败:', err);
      }
    });

    // 处理完成信号
    eventSource.addEventListener('complete', (e) => {
      console.log('[SSE] 流完成');
      closeSSE();
      if (onComplete) onComplete();
    });

    // 处理错误
    eventSource.addEventListener('error', (e) => {
      console.error('[SSE] 连接错误:', e);
      closeSSE();
      if (onComplete) onComplete();
    });

    console.log(`[SSE] 已连接到: ${url}`);
  } catch (err) {
    console.error('[SSE] 连接失败:', err);
    if (onComplete) onComplete();
  }
}

/**
 * 关闭 SSE 连接
 */
const closeSSE = () => {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
    console.log('[SSE] 连接已关闭');
  }
}

onUnmounted(() => {
  // 页面销毁时，清理所有连接
  if (stopTest) stopTest();
  closeSSE();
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
  /* 关键：防止左侧面板本身产生滚动条，而是让内部的 ControlPanel 处理滚动 */
  overflow: hidden; 
}

/* 中间：工厂可视化 */
.middle-panel {
  flex: 1;
  background: white;
  border-radius: 12px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
  height: 100%;
  overflow: hidden;
  position: relative; /* 确保 absolute 子元素相对于此定位 */
}

/* 浮动工具栏容器 */
.floating-toolbar-wrapper {
  position: absolute;
  top: 20px;
  left: 20px;
  right: 20px;
  z-index: 100; /* 确保在 Canvas 之上 */
  pointer-events: none; /* 让点击穿透，不挡住下方 Canvas 的拖拽 */
}

/* 浮动工具栏本体 */
.floating-toolbar {
  pointer-events: auto; /* 恢复工具栏内部按钮的点击 */
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 12px 20px;
  background: rgba(255, 255, 255, 0.85);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 255, 255, 0.3);
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
  border-radius: 16px;
  transition: all 0.3s ease;
}

.toolbar-left,
.toolbar-right {
  display: flex;
  align-items: center;
  gap: 12px;
}

.toolbar-title {
  font-weight: 800;
  color: #2c3e50;
  font-size: 16px;
}

.divider {
  color: #ccc;
  font-size: 14px;
}

.toolbar-label {
  font-size: 13px;
  color: #666;
  font-weight: 500;
}

/* 玻璃拟态按钮 */
.glass-btn {
  padding: 8px 16px;
  border: 1px solid rgba(0, 0, 0, 0.1);
  background: white;
  border-radius: 8px;
  cursor: pointer;
  font-weight: 600;
  color: #555;
  transition: all 0.2s;
  display: flex;
  align-items: center;
  gap: 6px;
}

.glass-btn:hover:not(:disabled) {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
}

.glass-btn.primary {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border: none;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}

.glass-btn.primary:hover:not(:disabled) {
  box-shadow: 0 6px 16px rgba(102, 126, 234, 0.5);
}

.glass-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
  background: #ccc;
  box-shadow: none;
  transform: none;
}

/* 方案选择下拉框 */
.plan-select {
  padding: 8px 12px;
  border: 1px solid rgba(0, 0, 0, 0.15);
  background: white;
  border-radius: 8px;
  cursor: pointer;
  font-weight: 500;
  color: #333;
  font-size: 13px;
  transition: all 0.2s;
  min-width: 200px;
}

.plan-select:hover:not(:disabled) {
  border-color: rgba(102, 126, 234, 0.5);
  box-shadow: 0 2px 8px rgba(102, 126, 234, 0.2);
}

.plan-select:focus {
  outline: none;
  border-color: #667eea;
  box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

.plan-select:disabled {
  opacity: 0.6;
  cursor: not-allowed;
  background: #f5f5f5;
}
</style>