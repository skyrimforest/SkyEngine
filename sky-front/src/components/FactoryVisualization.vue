<template>
  <div class="factory-visualization">
    <div class="hud-header">
      <slot name="header"></slot>
    </div>
    <div class="canvas-wrapper" ref="containerRef" @mousedown="handleMouseDown" @mousemove="handleMouseMove"
      @mouseup="handleMouseUp" @mouseleave="handleMouseUp" @wheel.prevent="handleWheel">
      <canvas ref="canvasRef"></canvas>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onBeforeUnmount, watch } from 'vue';
import { useFactoryStore } from '@/stores/factory';

// --- Props ---
const props = defineProps({
  // 静态配置由父组件传入 (墙、机器、点位)
  staticConfig: {
    type: Object,
    required: false,
    default: () => ({ machines: {}, zones: [], waypoints: {} })
  },
  baseGridSize: { type: Number, default: 40 }
});

// --- Store & State ---
const store = useFactoryStore();
const containerRef = ref(null);
const canvasRef = ref(null);

// 视觉状态 (用于平滑插值，不存入 Store)
const agvVisuals = ref([]);

// --- 1. 响应式拓扑结构 (Reactive Topology) ---
// 使用 computed，这样当父组件切换 staticConfig 时，这里会自动更新
const topology = computed(() => {
  const config = props.staticConfig || {};

  // 这里可以做一些数据防御或默认值合并
  return {
    zones: config.zones || [],
    machines: config.machines || {},
    waypoints: config.waypoints || {}
  };
});

// 视图配置 (Zoom/Pan)
const view = ref({ scale: 1, offsetX: 0, offsetY: 0, gridWidth: 20, gridHeight: 14 });
const interaction = { isDragging: false, lastX: 0, lastY: 0 };

let ctx = null;
let animationFrameId = null;

// --- Lifecycle ---
onMounted(() => {
  initCanvas();
  animationFrameId = requestAnimationFrame(loop);
  window.addEventListener('resize', initCanvas);
});

onBeforeUnmount(() => {
  cancelAnimationFrame(animationFrameId);
  window.removeEventListener('resize', initCanvas);
});

// 监听拓扑变化，重置视图或重新计算布局
watch(() => props.staticConfig, () => {
  calculateLayout();
}, { deep: true });

// --- 渲染循环 (Render Loop) ---
let lastTime = 0;
let waitTimeLeft = 0;
const STEP_WAIT_TIME = 800; // 节点停留时间

function loop(timestamp) {
  if (!ctx || !canvasRef.value) return;
  const deltaTime = timestamp - lastTime;
  lastTime = timestamp;

  updatePhysics(deltaTime);
  draw();

  animationFrameId = requestAnimationFrame(loop);
}

/**
 * 物理引擎：负责计算插值和驱动 Store 步进
 */
function updatePhysics(deltaTime) {
  // 1. 从 Store 获取当前帧的目标位置
  const currentState = store.currentState;
  const targets = currentState?.grid_state?.positions_xy || [];

  // 如果视觉对象数量不匹配（例如重置了或刚加载），重置视觉对象
  if (agvVisuals.value.length !== targets.length) {
    agvVisuals.value = targets.map(p => ({ x: p[0], y: p[1] }));
    return;
  }

  // 2. 计算插值移动
  let allArrived = true;

  targets.forEach((targetArr, i) => {
    const target = { x: targetArr[0], y: targetArr[1] };
    const current = agvVisuals.value[i];

    const dx = target.x - current.x;
    const dy = target.y - current.y;
    const dist = Math.hypot(dx, dy);

    // 动态调整速度：如果是手动拖拽进度条(非播放状态)，速度要极快以便跟手
    const speed = store.isPlaying ? 0.15 : 0.5;

    if (dist > 0.05) {
      current.x += dx * speed;
      current.y += dy * speed;
      allArrived = false;
    } else {
      // 吸附
      current.x = target.x;
      current.y = target.y;
    }
  });

  // 3. 自动播放逻辑 (仅在 Playing 模式下触发)
  if (store.isPlaying && allArrived) {
    if (waitTimeLeft > 0) {
      waitTimeLeft -= deltaTime;
    } else {
      const hasNext = store.nextStep();
      if (hasNext) {
        waitTimeLeft = STEP_WAIT_TIME;
      }
    }
  }
}

// --- 绘图函数 ---
function draw() {
  const canvas = canvasRef.value;
  // 清空
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#ECEFF1';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.restore();

  // 视图变换
  ctx.save();
  ctx.translate(view.value.offsetX, view.value.offsetY);
  ctx.scale(view.value.scale, view.value.scale);

  // 绘制层级
  drawGrid();
  drawZones();
  drawWaypoints();
  drawMachines();
  drawAGVs();

  ctx.restore();
}

function drawWaypoints() {
  const wps = topology.value.waypoints;
  const { baseGridSize } = props;
  Object.values(wps).forEach(wp => {
    const [gx, gy] = wp.location;
    const cx = gx * baseGridSize + baseGridSize / 2;
    const cy = gy * baseGridSize + baseGridSize / 2;
    if (wp.type === 'dock') {
      ctx.beginPath(); ctx.fillStyle = '#1565C0'; ctx.arc(cx, cy, baseGridSize * 0.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(21,101,192,0.3)'; ctx.lineWidth = 2; ctx.stroke();
    } else {
      ctx.beginPath(); ctx.fillStyle = '#4CAF50'; ctx.arc(cx, cy, baseGridSize * 0.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(76,175,80,0.3)'; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = '#FFF'; ctx.font = '9px Arial'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('R', cx, cy);
    }
  });
}

function drawAGVs() {
  const { baseGridSize } = props;
  agvVisuals.value.forEach((v, i) => {
    const cx = v.x * baseGridSize + baseGridSize / 2;
    const cy = v.y * baseGridSize + baseGridSize / 2;
    ctx.beginPath(); ctx.fillStyle = '#FF5722'; ctx.arc(cx, cy, baseGridSize * 0.3, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#FFF'; ctx.lineWidth = 2; ctx.stroke();
    ctx.beginPath(); ctx.fillStyle = 'rgba(0,0,0,0.2)'; ctx.arc(cx + 2, cy + 2, baseGridSize * 0.3, 0, Math.PI * 2); ctx.fill();
  });
}

function drawMachines() {
  const machines = Object.values(topology.value.machines);
  const { baseGridSize } = props;
  machines.forEach(m => {
    const [gx, gy] = m.location;
    const [mw, mh] = m.size || [2, 2]; // 默认大小
    const w = mw * baseGridSize * 0.95, h = mh * baseGridSize * 0.95;
    const x = gx * baseGridSize + (mw * baseGridSize - w) / 2, y = gy * baseGridSize + (mh * baseGridSize - h) / 2;
    ctx.fillStyle = m.status === 'WORKING' ? '#42A5F5' : '#A5D6A7';
    ctx.fillRect(x, y, w, h); ctx.strokeStyle = '#37474F'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = '#FFF'; ctx.font = `bold ${baseGridSize * 0.25}px Arial`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(m.name, x + w / 2, y + h / 2);
  });
}

function drawGrid() {
  const { baseGridSize } = props;
  const w = view.value.gridWidth * baseGridSize;
  const h = view.value.gridHeight * baseGridSize;
  ctx.beginPath(); ctx.strokeStyle = '#CFD8DC'; ctx.lineWidth = 1 / view.value.scale;
  for (let x = 0; x <= view.value.gridWidth; x++) { ctx.moveTo(x * baseGridSize, 0); ctx.lineTo(x * baseGridSize, h); }
  for (let y = 0; y <= view.value.gridHeight; y++) { ctx.moveTo(0, y * baseGridSize); ctx.lineTo(w, y * baseGridSize); }
  ctx.stroke();
}

function drawZones() {
  const zones = topology.value.zones;
  const { baseGridSize } = props;
  zones.forEach(z => {
    ctx.fillStyle = z.color; ctx.fillRect(z.area.x * baseGridSize, z.area.y * baseGridSize, z.area.w * baseGridSize, z.area.h * baseGridSize);
    if (z.type === 'restricted') {
      ctx.save(); ctx.beginPath(); ctx.rect(z.area.x * baseGridSize, z.area.y * baseGridSize, z.area.w * baseGridSize, z.area.h * baseGridSize); ctx.clip();
      ctx.strokeStyle = 'rgba(255,152,0,0.4)'; ctx.lineWidth = 4;
      for (let i = -z.area.h * baseGridSize; i < z.area.w * baseGridSize + z.area.h * baseGridSize; i += 20) {
        ctx.moveTo(z.area.x * baseGridSize + i, z.area.y * baseGridSize); ctx.lineTo(z.area.x * baseGridSize + i - z.area.h * baseGridSize, z.area.y * baseGridSize + z.area.h * baseGridSize);
      }
      ctx.stroke(); ctx.restore();
    }
  });
}

// --- 交互 & 初始化 ---
function initCanvas() {
  const canvas = canvasRef.value; const container = containerRef.value; if (!canvas || !container) return;
  const dpr = window.devicePixelRatio || 1; const rect = container.getBoundingClientRect();
  canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
  canvas.style.width = `${rect.width}px`; canvas.style.height = `${rect.height}px`;
  ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  calculateLayout();
}

function calculateLayout() {
  const container = containerRef.value; if (!container) return;
  const rect = container.getBoundingClientRect();

  // 简单计算边界
  let maxW = 20, maxH = 14;
  // 这里可以根据 topology.value 动态计算 maxW/maxH

  view.value.gridWidth = maxW;
  view.value.gridHeight = maxH;
  view.value.scale = Math.min(rect.width / ((maxW + 2) * props.baseGridSize), rect.height / ((maxH + 2) * props.baseGridSize)) * 0.9;
  const contentW = maxW * props.baseGridSize * view.value.scale; const contentH = maxH * props.baseGridSize * view.value.scale;
  view.value.offsetX = (rect.width - contentW) / 2; view.value.offsetY = (rect.height - contentH) / 2;
}

function handleWheel(e) {
  const factor = e.deltaY > 0 ? 0.9 : 1.1;
  const newScale = Math.max(0.2, Math.min(view.value.scale * factor, 6.0));
  const rect = containerRef.value.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  view.value.offsetX = mx - (mx - view.value.offsetX) * (newScale / view.value.scale);
  view.value.offsetY = my - (my - view.value.offsetY) * (newScale / view.value.scale);
  view.value.scale = newScale;
}

function handleMouseDown(e) { interaction.isDragging = true; interaction.lastX = e.clientX; interaction.lastY = e.clientY; containerRef.value.style.cursor = 'grabbing'; }
function handleMouseMove(e) { if (interaction.isDragging) { view.value.offsetX += e.clientX - interaction.lastX; view.value.offsetY += e.clientY - interaction.lastY; interaction.lastX = e.clientX; interaction.lastY = e.clientY; } }
function handleMouseUp() { interaction.isDragging = false; containerRef.value.style.cursor = 'default'; }
</script>

<style scoped>
.factory-visualization {
  width: 100%;
  height: 100%;
  background: #ECEFF1;
  position: relative;
  overflow: hidden;
}

/* --- 新增：悬浮头部样式 --- */
.hud-header {
  position: absolute;
  top: 20px;
  left: 20px;
  right: 20px;
  height: 60px;
  z-index: 100;
  /* 确保在 Canvas 之上 */
  pointer-events: none;
  /* 让鼠标事件穿透空白区域直达 Canvas */
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

/* 让插槽里的内容恢复鼠标交互 */
.hud-header :deep(*) {
  pointer-events: auto;
}

.canvas-wrapper {
  width: 100%;
  height: 100%;
}
</style>
