<template>
  <div class="data-panel">
    <div class="panel-header">
      <h3>⚙️ 数据与配置</h3>
    </div>

    <div class="panel-content">
      
      <div class="section-block">
        <div class="section-title">
          <i class="el-icon-upload"></i> 生产线配置集管理
        </div>
        
        <div class="upload-area">
          <el-upload
            ref="uploadRef"
            drag
            multiple
            :auto-upload="false"
            :on-change="handleChange"
            :file-list="fileList"
            action="#"
            class="custom-upload"
          >
            <div class="upload-icon">☁️</div>
            <div class="upload-text">拖拽文件或 <em>点击上传</em></div>
            <template #tip>
              <div class="upload-tip">
                需包含 3 个标准配置文件
              </div>
            </template>
          </el-upload>
          
          <div class="upload-actions">
            <el-input 
              v-model="configName" 
              placeholder="输入配置集名称" 
              size="small"
              class="config-name-input"
            />
            <div class="btn-group">
               <el-button size="small" type="success" plain @click="getStandardConfig">
                 下载模板
               </el-button>
               <el-button size="small" type="primary" @click="uploadConfigSet">
                 上传配置
               </el-button>
            </div>
          </div>
        </div>
      </div>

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
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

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
  },
  targetUrl: {
    type: String,
    default: '/api/config/upload'
  }
})

// --- Upload Logic ---
const uploadRef = ref(null)
const fileList = ref([])
const configName = ref('')

const handleChange = (file, fileListRef) => {
  fileList.value = fileListRef
}

const getStandardConfig = () => {
  ElMessage.info('正在下载标准配置文件模板...')
  // 实际下载逻辑...
}

const uploadConfigSet = () => {
  if (!configName.value) {
    ElMessage.warning('请先输入配置集名称')
    return
  }
  if (fileList.value.length === 0) {
    ElMessage.warning('请先添加文件')
    return
  }
  ElMessage.success(`正在上传配置集: ${configName.value}`)
  // 模拟上传成功后清空
  setTimeout(() => {
    fileList.value = []
    configName.value = ''
    uploadRef.value.clearFiles()
  }, 1000)
}

// --- Drag Logic ---
const onDragStart = (event, service) => {
  event.dataTransfer.setData('application/node-data', JSON.stringify(service))
  event.dataTransfer.effectAllowed = 'copy'
}
</script>

<style scoped>
.data-panel {
  /* 基础面板样式 */
  background: white;
  border-radius: 12px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
  overflow: hidden;
  border: 1px solid #e0e0e0;
  display: flex;
  flex-direction: column;
  /* 确保在父容器中不被压缩，且能撑满高度（如果需要） */
  flex-shrink: 0;
  height: 100%; 
}

.panel-header {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  padding: 12px 16px;
  flex-shrink: 0;
}

.panel-header h3 {
  margin: 0;
  font-size: 16px;
  font-weight: bold;
}

.panel-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  padding: 16px;
  gap: 20px;
  overflow-y: auto; /* 内容过长可滚动 */
  min-height: 0;
}

/* 通用区块样式 */
.section-block {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.section-block.flex-grow {
  flex: 1; /* 让列表区域占据剩余空间 */
  min-height: 0;
  display: flex;
  flex-direction: column;
}

.section-title {
  font-size: 13px;
  font-weight: 600;
  color: #555;
  display: flex;
  align-items: center;
  gap: 6px;
}

.info-icon {
  font-size: 12px;
  color: #999;
  cursor: help;
}

/* --- 上传区域样式 --- */
.upload-area {
  border: 1px dashed #dcdfe6;
  border-radius: 8px;
  padding: 12px;
  background: #f8f9fa;
  transition: border-color 0.3s;
}

.upload-area:hover {
  border-color: #667eea;
}

/* 覆盖 Element Upload 的默认样式，使其更紧凑 */
:deep(.el-upload-dragger) {
  padding: 10px;
  height: auto;
  border: none;
  background: transparent;
}

.upload-icon {
  font-size: 24px;
  margin-bottom: 4px;
}

.upload-text {
  font-size: 12px;
  color: #606266;
}
.upload-text em {
  color: #667eea;
  font-style: normal;
  font-weight: 600;
}

.upload-tip {
  font-size: 10px;
  color: #909399;
  text-align: center;
  margin-top: 4px;
}

.upload-actions {
  margin-top: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.config-name-input {
  width: 100%;
}

.btn-group {
  display: flex;
  justify-content: space-between;
  gap: 8px;
}
.btn-group .el-button {
  flex: 1;
}

/* --- 工厂节点列表样式 --- */
.services-list-container {
  flex: 1;
  border: 1px solid #e0e0e0;
  border-radius: 8px;
  background: #fafafa;
  overflow-y: auto; /* 列表内部滚动 */
  min-height: 150px; /* 最小高度 */
  padding: 8px;
}

.services-list {
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.draggable-node {
  background: white;
  border: 1px solid #e0e0e0;
  border-radius: 6px;
  padding: 8px 12px;
  display: flex;
  align-items: center;
  gap: 10px;
  cursor: grab;
  transition: all 0.2s;
  user-select: none;
}

.draggable-node:hover {
  border-color: #667eea;
  box-shadow: 0 2px 6px rgba(102, 126, 234, 0.15);
  transform: translateY(-1px);
}

.draggable-node:active {
  cursor: grabbing;
}

.node-icon {
  font-size: 14px;
}

.node-name {
  flex: 1;
  font-size: 13px;
  color: #333;
  font-weight: 500;
}

.drag-handle {
  color: #ccc;
  font-size: 12px;
  letter-spacing: 1px;
}

.tooltip-content {
  max-width: 200px;
  font-size: 12px;
  line-height: 1.4;
}

/* 滚动条美化 */
.panel-content::-webkit-scrollbar,
.services-list-container::-webkit-scrollbar {
  width: 6px;
}
.panel-content::-webkit-scrollbar-track,
.services-list-container::-webkit-scrollbar-track {
  background: transparent;
}
.panel-content::-webkit-scrollbar-thumb,
.services-list-container::-webkit-scrollbar-thumb {
  background: #ccc;
  border-radius: 3px;
}
</style>