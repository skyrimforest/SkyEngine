<template>
  <div class="home">
    <div class="bg-overlay"></div>

    <div class="home-container">
      <div class="home-header">
        <div class="logo-area">
          <h1 class="glitch-text" data-text="TianGong">TianGong</h1>
          <div class="version-badge">VER 2.0</div>
        </div>
        <p class="subtitle">天工数字孪生算力底座</p>
        <div class="deco-line"></div>
      </div>

      <div class="home-cards">
        <div class="card main-card" @click="navigateToFactory">
          <div class="card-glow"></div>
          <div class="card-content">
            <div class="icon-wrapper">
              <span class="icon">🏭</span>
            </div>
            <h2>数字车间</h2>
            <p class="en-text">Digital Factory Workspace</p>
            <p class="desc">进入工厂可视化管理，实时监控与资源配置。</p>
            <button class="btn-entry">
              立即接入
              <span class="arrow">→</span>
            </button>
          </div>
        </div>

        <div class="card info-card">
          <div class="card-content">
            <div class="icon-wrapper secondary">
              <span class="icon">📡</span>
            </div>
            <h2>系统状态</h2>
            <p class="en-text">System Status</p>

            <div class="status-list">
              <div class="status-item">
                <span class="label">当前版本</span>
                <span class="value">2.0.1 LTS</span>
              </div>
              <div class="status-item">
                <span class="label">运行模式</span>
                <span class="value success">Lite / Local</span>
              </div>
              <div class="status-item">
                <span class="label">后端活性</span>
                <span
                  class="value"
                  :class="backendStatus === null ? 'warning' : backendStatus ? 'success' : 'error'"
                  >{{
                    backendStatus === null ? '检测中...' : backendStatus ? '在线' : '离线'
                  }}</span
                >
              </div>
              <div class="status-item">
                <span class="label">真实场景</span>
                <span
                  class="value"
                  :class="
                    scenarioConnected === null ? 'warning' : scenarioConnected ? 'success' : 'error'
                  "
                  >{{
                    scenarioConnected === null
                      ? '检测中...'
                      : scenarioConnected
                        ? '已连接'
                        : '未连接'
                  }}</span
                >
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="footer">&copy; 2025 TianGong Industrial. All rights reserved.</div>
    </div>
  </div>
</template>

<script setup>
import { useRouter } from 'vue-router'
import { ref, onMounted } from 'vue'
import { apiGet, API_ROUTES } from '../utils/api'
import './styles/HomeView.scss'

const router = useRouter()
const backendStatus = ref(null)
const scenarioConnected = ref(null)

const navigateToFactory = () => {
  router.push('/factory')
}

const checkBackendStatus = async () => {
  try {
    await apiGet(API_ROUTES.HEALTH)
    backendStatus.value = true
  } catch (error) {
    backendStatus.value = false
  }
}

const checkScenarioConnection = async () => {
  try {
    await apiGet(API_ROUTES.SCENARIO_STATUS)
    scenarioConnected.value = true
  } catch (error) {
    scenarioConnected.value = false
  }
}

onMounted(() => {
  checkBackendStatus()
  checkScenarioConnection()
})
</script>
<style scoped>
@import './styles/HomeView.scss';
</style>
