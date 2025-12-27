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
            size="small"
            :disabled="!selectedFile"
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

        <!-- 资产统计 -->
        <div v-if="store.currentConfigId" class="assets-stats">
          <div class="stat-item">
            <span class="stat-label">区域:</span>
            <span class="stat-value">{{ assetsStats.zoneCount }}</span>
          </div>
          <div class="stat-item">
            <span class="stat-label">机器:</span>
            <span class="stat-value">{{ assetsStats.machineCount }}</span>
          </div>
          <div class="stat-item">
            <span class="stat-label">路由点:</span>
            <span class="stat-value">{{ assetsStats.waypointCount }}</span>
          </div>
          <div class="stat-item">
            <span class="stat-label">总计:</span>
            <span class="stat-value">{{ assetsStats.totalAssets }}</span>
          </div>
        </div>

        <!-- 资产列表 -->
        <div class="services-list-container">
          <div v-if="assetsList.length === 0" class="empty-state">
            <div class="empty-icon">📦</div>
            <p>请先选择或上传配置文件</p>
          </div>
          <ul v-else class="services-list">
            <li v-for="(asset, index) in assetsList" :key="index" class="service-item" :class="`asset-type-${asset.type}`">
              <el-tooltip 
                placement="left" 
                :open-delay="500" 
                effect="dark"
              >
                <template #content>
                  <div class="tooltip-content">{{ asset.description }}</div>
                </template>
                <div 
                  class="draggable-node"
                  draggable="true"
                  @dragstart="onDragStart($event, asset)"
                >
                  <span class="node-icon">{{ asset.icon }}</span>
                  <span class="node-name">{{ asset.name }}</span>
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

// 动态生成工厂资产列表（根据当前选中的配置）
const assetsList = computed(() => {
  if (!store.currentConfigId) {
    return []
  }
  return store.formatAssetsList()
})

// 资产统计信息
const assetsStats = computed(() => {
  return store.getAssetsStats()
})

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
      gridWidth: 20,
      gridHeight: 14,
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
    },
    agvs: [
      {
        id: 0,
        name: 'AGV-01',
        initialLocation: [5, 2],
        velocity: 1.0,
        capacity: 100,
        status: 'IDLE'
      },
      {
        id: 1,
        name: 'AGV-02',
        initialLocation: [15, 12],
        velocity: 1.0,
        capacity: 100,
        status: 'IDLE'
      }
    ],
    renderConfig: {
      baseGridSize: 40,
      colors: {}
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

/* ===== 资产统计样式 ===== */
.assets-stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(80px, 1fr));
  gap: 8px;
  padding: 12px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 6px;
  margin-bottom: 12px;
}

.stat-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px;
  background: rgba(255, 255, 255, 0.15);
  border-radius: 4px;
  color: white;
}

.stat-label {
  font-size: 11px;
  opacity: 0.9;
}

.stat-value {
  font-size: 16px;
  font-weight: bold;
}

/* ===== 资产列表样式 ===== */
.services-list-container {
  flex: 1;
  overflow-y: auto;
  border: 1px solid #eee;
  border-radius: 6px;
  padding: 8px;
  background: #fafafa;
  max-height: 300px;
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 40px 20px;
  color: #ccc;
}

.empty-icon {
  font-size: 48px;
  opacity: 0.5;
  margin-bottom: 12px;
}

.empty-state p {
  margin: 0;
  font-size: 12px;
  color: #999;
}

.services-list {
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.service-item {
  animation: slideIn 0.3s ease;
}

.service-item.asset-type-zone .draggable-node {
  border-left: 3px solid #ff9800;
}

.service-item.asset-type-machine .draggable-node {
  border-left: 3px solid #2196f3;
}

.service-item.asset-type-waypoint .draggable-node {
  border-left: 3px solid #4caf50;
}

.draggable-node {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: white;
  border: 1px solid #ddd;
  border-radius: 4px;
  cursor: grab;
  transition: all 0.2s ease;
  user-select: none;
}

.draggable-node:hover {
  background: #f5f5f5;
  border-color: #667eea;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.draggable-node:active {
  cursor: grabbing;
  transform: scale(0.98);
}

.node-icon {
  font-size: 14px;
  flex-shrink: 0;
}

.node-name {
  flex: 1;
  font-size: 12px;
  color: #333;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.drag-handle {
  font-size: 10px;
  color: #ccc;
  flex-shrink: 0;
  opacity: 0;
  transition: opacity 0.2s;
}

.draggable-node:hover .drag-handle {
  opacity: 1;
}

.tooltip-content {
  font-size: 12px;
  padding: 4px 0;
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