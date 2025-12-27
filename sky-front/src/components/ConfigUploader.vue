<template>
  <div class="config-uploader">
    <div class="uploader-header">
      <h3>📋 配置管理</h3>
      <p class="subtitle">上传工厂地图配置文件 (JSON)</p>
    </div>

    <!-- 文件选择区域 -->
    <div class="upload-area" @dragover.prevent="dragover = true" @dragleave.prevent="dragover = false"
      @drop.prevent="handleDrop" :class="{ 'drag-active': dragover }">
      <input type="file" ref="fileInput" accept=".json" @change="handleFileSelect" style="display: none" />

      <div class="upload-icon">📁</div>
      <p class="upload-text">
        <span class="browse-link" @click="$refs.fileInput.click()">
          点击上传
        </span>
        或拖拽 JSON 文件到此处
      </p>
      <p class="upload-hint">支持的格式: .json (配置文件)</p>
    </div>

    <!-- 文件预览 -->
    <div v-if="selectedFile" class="file-preview">
      <div class="preview-item">
        <span class="preview-label">文件名:</span>
        <span class="preview-value">{{ selectedFile.name }}</span>
      </div>
      <div class="preview-item">
        <span class="preview-label">文件大小:</span>
        <span class="preview-value">{{ (selectedFile.size / 1024).toFixed(2) }} KB</span>
      </div>
    </div>

    <!-- 操作按钮 -->
    <div class="action-buttons">
      <button 
        v-if="selectedFile" 
        class="btn btn-secondary"
        @click="resetFile"
      >
        ✕ 清除
      </button>
      <button 
        class="btn btn-primary"
        :disabled="!selectedFile || isLoading"
        @click="uploadConfig"
      >
        {{ isLoading ? '处理中...' : '✓ 上传配置' }}
      </button>
    </div>

    <!-- 验证错误提示 -->
    <div v-if="validationError" class="error-message">
      <div class="error-icon">⚠️</div>
      <div class="error-content">
        <p class="error-title">配置验证失败</p>
        <p class="error-detail">{{ validationError }}</p>
      </div>
      <button class="error-close" @click="validationError = null">✕</button>
    </div>

    <!-- 成功提示 -->
    <div v-if="successMessage" class="success-message">
      <div class="success-icon">✓</div>
      <div class="success-content">
        <p class="success-title">配置加载成功</p>
        <p class="success-detail">{{ successMessage }}</p>
      </div>
      <button class="success-close" @click="successMessage = null">✕</button>
    </div>

    <!-- 已加载配置列表 -->
    <div v-if="loadedConfigs.length > 0" class="loaded-configs">
      <h4>📦 已加载的配置</h4>
      <ul class="config-list">
        <li v-for="config in loadedConfigs" :key="config.id" class="config-item">
          <div class="config-info">
            <span class="config-name">{{ config.name }}</span>
            <span class="config-version">v{{ config.version || '1.0' }}</span>
          </div>
          <button 
            class="btn-use"
            :class="{ active: currentConfigId === config.id }"
            @click="selectConfig(config.id)"
          >
            {{ currentConfigId === config.id ? '✓ 使用中' : '使用' }}
          </button>
        </li>
      </ul>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useFactoryStore } from '@/stores/factory'
import { validateAndNormalizeConfig } from '@/utils/configValidator'
import { ElMessage } from 'element-plus'

// ============ State ============
const store = useFactoryStore()
const fileInput = ref(null)
const selectedFile = ref(null)
const dragover = ref(false)
const isLoading = ref(false)
const validationError = ref(null)
const successMessage = ref(null)

// ============ Computed ============
const loadedConfigs = computed(() => {
  return Object.values(store.factoryConfigs || {})
})

const currentConfigId = computed(() => store.currentConfigId)

// ============ Methods ============
function handleFileSelect(event) {
  const files = event.target.files
  if (files && files.length > 0) {
    selectedFile.value = files[0]
    validationError.value = null
  }
}

function handleDrop(event) {
  dragover.value = false
  const files = event.dataTransfer.files
  if (files && files.length > 0) {
    // 只取第一个文件
    const file = files[0]
    if (file.type === 'application/json' || file.name.endsWith('.json')) {
      selectedFile.value = file
      validationError.value = null
    } else {
      validationError.value = '请上传 JSON 文件'
    }
  }
}

function resetFile() {
  selectedFile.value = null
  validationError.value = null
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

function uploadConfig() {
  if (!selectedFile.value) return

  isLoading.value = true
  validationError.value = null
  successMessage.value = null

  const reader = new FileReader()
  
  reader.onload = (e) => {
    try {
      const jsonData = JSON.parse(e.target.result)
      const config = validateAndNormalizeConfig(jsonData)
      
      // 加载到 Store
      store.loadConfigFromFile(config)
      
      successMessage.value = `成功加载配置: ${config.name}`
      resetFile()
      
      // 自动隐藏成功信息
      setTimeout(() => {
        successMessage.value = null
      }, 3000)
    } catch (error) {
      validationError.value = error.message || '未知错误'
      console.error('Configuration error:', error)
    } finally {
      isLoading.value = false
    }
  }

  reader.onerror = () => {
    validationError.value = '文件读取失败，请重试'
    isLoading.value = false
  }

  reader.readAsText(selectedFile.value)
}

function selectConfig(configId) {
  store.setCurrentConfig(configId)
  ElMessage.success('已切换配置')
}
</script>

<style scoped>
.config-uploader {
  display: flex;
  flex-direction: column;
  gap: 16px;
  padding: 16px;
  background: #f9f9f9;
  border-radius: 8px;
}

.uploader-header h3 {
  margin: 0;
  font-size: 16px;
  color: #333;
  font-weight: 600;
}

.subtitle {
  margin: 4px 0 0 0;
  font-size: 12px;
  color: #999;
}

/* ===== 上传区域 ===== */
.upload-area {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  padding: 32px;
  border: 2px dashed #ddd;
  border-radius: 8px;
  background: #fafafa;
  cursor: pointer;
  transition: all 0.2s ease;
}

.upload-area:hover {
  border-color: #667eea;
  background: #f0f4ff;
}

.upload-area.drag-active {
  border-color: #667eea;
  background: #f0f4ff;
  box-shadow: 0 0 12px rgba(102, 126, 234, 0.2);
}

.upload-icon {
  font-size: 40px;
}

.upload-text {
  margin: 0;
  font-size: 14px;
  color: #666;
  text-align: center;
}

.browse-link {
  color: #667eea;
  font-weight: 600;
  cursor: pointer;
  text-decoration: underline;
}

.browse-link:hover {
  color: #5568d3;
}

.upload-hint {
  margin: 0;
  font-size: 12px;
  color: #999;
}

/* ===== 文件预览 ===== */
.file-preview {
  padding: 12px;
  background: #fff;
  border: 1px solid #e0e0e0;
  border-radius: 6px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.preview-item {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
}

.preview-label {
  color: #666;
  font-weight: 500;
}

.preview-value {
  color: #333;
  font-family: 'Monaco', monospace;
}

/* ===== 按钮 ===== */
.action-buttons {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
}

.btn {
  padding: 8px 16px;
  border: none;
  border-radius: 4px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s ease;
}

.btn-primary {
  background: #667eea;
  color: white;
}

.btn-primary:hover:not(:disabled) {
  background: #5568d3;
  box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
}

.btn-primary:disabled {
  background: #bbb;
  cursor: not-allowed;
}

.btn-secondary {
  background: #e0e0e0;
  color: #333;
}

.btn-secondary:hover {
  background: #d0d0d0;
}

/* ===== 错误提示 ===== */
.error-message {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 12px;
  background: #ffebee;
  border: 1px solid #ffcdd2;
  border-radius: 6px;
  animation: slideIn 0.3s ease;
}

.error-icon {
  font-size: 20px;
  flex-shrink: 0;
}

.error-content {
  flex: 1;
  min-width: 0;
}

.error-title {
  margin: 0 0 4px 0;
  font-size: 13px;
  font-weight: 600;
  color: #c62828;
}

.error-detail {
  margin: 0;
  font-size: 12px;
  color: #d32f2f;
  word-break: break-word;
}

.error-close {
  background: none;
  border: none;
  color: #d32f2f;
  cursor: pointer;
  font-size: 16px;
  flex-shrink: 0;
  padding: 0;
}

/* ===== 成功提示 ===== */
.success-message {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 12px;
  background: #e8f5e9;
  border: 1px solid #c8e6c9;
  border-radius: 6px;
  animation: slideIn 0.3s ease;
}

.success-icon {
  font-size: 20px;
  flex-shrink: 0;
}

.success-content {
  flex: 1;
  min-width: 0;
}

.success-title {
  margin: 0 0 4px 0;
  font-size: 13px;
  font-weight: 600;
  color: #2e7d32;
}

.success-detail {
  margin: 0;
  font-size: 12px;
  color: #388e3c;
}

.success-close {
  background: none;
  border: none;
  color: #388e3c;
  cursor: pointer;
  font-size: 16px;
  flex-shrink: 0;
  padding: 0;
}

/* ===== 已加载配置列表 ===== */
.loaded-configs {
  padding: 12px;
  background: #fff;
  border: 1px solid #e0e0e0;
  border-radius: 6px;
}

.loaded-configs h4 {
  margin: 0 0 12px 0;
  font-size: 13px;
  color: #333;
  font-weight: 600;
}

.config-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.config-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px;
  background: #f9f9f9;
  border-radius: 4px;
  border: 1px solid #eee;
}

.config-info {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}

.config-name {
  font-size: 13px;
  font-weight: 500;
  color: #333;
}

.config-version {
  font-size: 11px;
  color: #999;
}

.btn-use {
  padding: 4px 12px;
  background: #f0f0f0;
  border: 1px solid #ddd;
  border-radius: 3px;
  font-size: 12px;
  cursor: pointer;
  transition: all 0.2s ease;
}

.btn-use:hover {
  background: #e8e8e8;
}

.btn-use.active {
  background: #667eea;
  color: white;
  border-color: #667eea;
}

/* ===== 动画 ===== */
@keyframes slideIn {
  from {
    opacity: 0;
    transform: translateY(-8px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}
</style>
