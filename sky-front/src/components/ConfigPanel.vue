<template>
  <div class="data-panel">
    <div class="panel-header">
      <h3>⚙️ 数据与配置</h3>
    </div>

    <div class="panel-content">
      
      <!-- ===== 生产线配置管理 ===== -->
      <div class="section-block">
        <div class="section-title">
          <i class="el-icon-upload"></i> 生产线配置管理
        </div>
        
        <!-- 文件上传区域 -->
        <div class="upload-area" @dragover.prevent="dragover = true" @dragleave.prevent="dragover = false"
          @drop.prevent="handleDrop" :class="{ 'drag-active': dragover }">
          <input type="file" ref="fileInput" accept=".json" @change="handleFileSelect" style="display: none" />

          <div class="upload-icon">📋</div>
          <p class="upload-text">
            <span class="browse-link" @click="$refs.fileInput.click()">
              点击上传
            </span>
            或拖拽配置文件到此处
          </p>
          <p class="upload-hint">支持格式: .json (工厂配置文件)</p>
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
          <el-button 
            v-if="selectedFile" 
            size="small"
            @click="resetFile"
          >
            ✕ 清除
          </el-button>
          <el-button 
            size="small"
            type="success" 
            plain
            @click="downloadTemplate"
          >
            📥 下载模板
          </el-button>
          <el-button 
            size="small"
            type="primary"
            :loading="isLoading"
            :disabled="!selectedFile || isLoading"
            @click="uploadConfig"
          >
            {{ isLoading ? '处理中...' : '✓ 上传配置' }}
          </el-button>
        </div>

        <!-- 错误提示 -->
        <div v-if="validationError" class="error-alert">
          <div class="error-icon">⚠️</div>
          <div class="error-content">
            <p class="error-title">配置验证失败</p>
            <p class="error-detail">{{ validationError }}</p>
          </div>
          <button class="error-close" @click="validationError = null">✕</button>
        </div>

        <!-- 成功提示 -->
        <div v-if="successMessage" class="success-alert">
          <div class="success-icon">✓</div>
          <div class="success-content">
            <p class="success-title">配置加载成功</p>
            <p class="success-detail">{{ successMessage }}</p>
          </div>
          <button class="success-close" @click="successMessage = null">✕</button>
        </div>
      </div>

      <!-- ===== 已加载配置列表 ===== -->
      <div class="section-block" v-if="loadedConfigs.length > 0">
        <div class="section-title">
          <i class="el-icon-s-grid"></i> 已加载的配置
        </div>
        <div class="config-list">
          <div v-for="config in loadedConfigs" :key="config.id" class="config-item">
            <div class="config-info">
              <div class="config-name">{{ config.name }}</div>
              <div class="config-meta">
                <span class="config-version">v{{ config.version || '1.0' }}</span>
                <span class="config-id">ID: {{ config.id }}</span>
              </div>
            </div>
            <el-button 
              size="small"
              :type="currentConfigId === config.id ? 'primary' : 'default'"
              @click="selectConfig(config.id)"
            >
              {{ currentConfigId === config.id ? '✓ 使用中' : '使用' }}
            </el-button>
          </div>
        </div>
      </div>

      <!-- ===== 工厂节点资产 ===== -->
      <div class="section-block flex-grow">
        <div class="section-title">
          <i class="el-icon-s-grid"></i> 
          工厂节点资产
          <el-tooltip content="包含逻辑节点与物理设备" placement="top">
            <span class="info-icon">ⓘ</span>
          </el-tooltip>
        </div>

        <div class="services-list-container">
           <ul class="services-list">
            <li v-for="(service, index) in services" :key="index" class="service-item">
              <el-tooltip 
                placement="left" 
                :open-delay="500" 
                effect="dark"
              >
                <template #content>
                  <div class="tooltip-content">{{ service.description }}</div>
                </template>
                <div 
                  class="draggable-node"
                  draggable="true"
                  @dragstart="onDragStart($event, service)"
                >
                  <span class="node-icon">📦</span>
                  <span class="node-name">{{ service.name }}</span>
                  <span class="drag-handle">⋮⋮</span>
                </div>
              </el-tooltip>
            </li>
          </ul>
        </div>
      </div>

    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { useFactoryStore } from '@/stores/factory'
import { validateAndNormalizeConfig } from '@/utils/configValidator'

// --- Store ---
const store = useFactoryStore()

// --- Props & Emits ---
const props = defineProps({
  services: {
    type: Array,
    default: () => [
      { name: 'AGV_01', description: '自动导引车 1号' },
      { name: 'Arm_Robot_A', description: '机械臂 A' },
      { name: 'Storage_Unit', description: '仓储单元' },
      { name: 'Quality_Cam', description: '质检相机' }
    ]
  }
})

// --- Upload State ---
const fileInput = ref(null)
const selectedFile = ref(null)
const dragover = ref(false)
const isLoading = ref(false)
const validationError = ref(null)
const successMessage = ref(null)

// --- Computed ---
const loadedConfigs = computed(() => {
  return Object.values(store.factoryConfigs || {})
})

const currentConfigId = computed(() => store.currentConfigId)

// --- Methods ---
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

function downloadTemplate() {
  // 创建示例模板
  const template = {
    id: 'my_factory',
    name: '我的工厂',
    version: '1.0.0',
    description: '工厂描述',
    topology: {
      zones: [
        {
          id: 'zone_1',
          name: '示例禁区',
          area: { x: 1, y: 1, w: 3, h: 3 },
          type: 'restricted',
          color: 'rgba(255, 235, 59, 0.15)'
        }
      ],
      machines: {
        'MACHINE_1': {
          id: 'MACHINE_1',
          name: '机器 01',
          location: [5, 5],
          size: [2, 2],
          status: 'IDLE'
        }
      },
      waypoints: {
        'WP_1': { location: [1, 1], type: 'dock', name: '上货点' }
      }
    }
  }
  
  // 下载为 JSON 文件
  const dataStr = JSON.stringify(template, null, 2)
  const dataBlob = new Blob([dataStr], { type: 'application/json' })
  const url = URL.createObjectURL(dataBlob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'factory_config_template.json'
  link.click()
  URL.revokeObjectURL(url)
  
  ElMessage.success('模板下载成功')
}

// --- Drag Logic ---
const onDragStart = (event, service) => {
  event.dataTransfer.setData('application/node-data', JSON.stringify(service))
  event.dataTransfer.effectAllowed = 'copy'
}
</script>

<style scoped>
@import './styles/ConfigPanel.css';

/* ===== 新增样式 ===== */

.upload-area {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  padding: 24px;
  border: 2px dashed #ddd;
  border-radius: 6px;
  background: #fafafa;
  cursor: pointer;
  transition: all 0.2s ease;
  margin-bottom: 12px;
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
  font-size: 32px;
}

.upload-text {
  margin: 0;
  font-size: 13px;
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
  font-size: 11px;
  color: #999;
}

.file-preview {
  padding: 12px;
  background: #fff;
  border: 1px solid #e0e0e0;
  border-radius: 4px;
  margin-bottom: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.preview-item {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
}

.preview-label {
  color: #666;
  font-weight: 500;
}

.preview-value {
  color: #333;
  font-family: 'Monaco', monospace;
}

.action-buttons {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
  margin-bottom: 12px;
}

.error-alert,
.success-alert {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 12px;
  border-radius: 4px;
  margin-bottom: 12px;
  animation: slideIn 0.3s ease;
}

.error-alert {
  background: #ffebee;
  border: 1px solid #ffcdd2;
}

.success-alert {
  background: #e8f5e9;
  border: 1px solid #c8e6c9;
}

.error-icon {
  font-size: 18px;
  flex-shrink: 0;
}

.success-icon {
  font-size: 18px;
  flex-shrink: 0;
}

.error-content,
.success-content {
  flex: 1;
}

.error-title,
.success-title {
  margin: 0 0 4px 0;
  font-size: 12px;
  font-weight: 600;
}

.error-title {
  color: #c62828;
}

.success-title {
  color: #2e7d32;
}

.error-detail {
  margin: 0;
  font-size: 11px;
  color: #d32f2f;
  word-break: break-word;
}

.success-detail {
  margin: 0;
  font-size: 11px;
  color: #388e3c;
}

.error-close,
.success-close {
  background: none;
  border: none;
  cursor: pointer;
  font-size: 16px;
  flex-shrink: 0;
  padding: 0;
}

.error-close {
  color: #d32f2f;
}

.success-close {
  color: #388e3c;
}

.config-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.config-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px;
  background: #f9f9f9;
  border: 1px solid #eee;
  border-radius: 4px;
}

.config-info {
  flex: 1;
}

.config-name {
  font-size: 13px;
  font-weight: 500;
  color: #333;
  margin-bottom: 4px;
}

.config-meta {
  display: flex;
  gap: 12px;
  font-size: 11px;
  color: #999;
}

.config-version,
.config-id {
  font-family: 'Monaco', monospace;
}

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