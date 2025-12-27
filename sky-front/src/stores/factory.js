import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

/**
 * 工厂管理和动画状态
 * 整合了工厂列表管理和工厂仿真动画播放功能
 */
export const useFactoryStore = defineStore('factory', () => {
    // ============ 工厂列表管理 (Factory Management) ============
    // 工厂列表
    const factories = ref([
        {
            id: 'packet_factory',
            name: '翼辉电池装配无人产线',
            image: 'https://images.unsplash.com/photo-1565514020176-db7933dc7889?q=80&w=1000&auto=format&fit=crop',
            description: '地处华东核心制造区，配备智能 AGV 运输与全自动机器人电池装配流水线。',
            component: 'FactoryPlayerSSE'
        },
        {
            id: 'grid_factory',
            name: '翼辉原料分拣仓',
            image: 'https://images.unsplash.com/photo-1586528116311-ad8dd3c8310d?q=80&w=1000&auto=format&fit=crop',
            description: '坐落于华东关键物流节点，拥有 AGV 智能分拣与自动化货物存储管理系统。',
            component: 'FactoryPlayerSSE'
        },
        {
            id: 'huadong_center',
            name: '东北钢铁制造中心',
            image: 'https://images.unsplash.com/photo-1581091226825-a6a2a5aee158?q=80&w=1000&auto=format&fit=crop',
            description: '位于东北地区的原材料制造基地，拥有成熟的钢材生产线。',
            component: 'FactoryPlayerSSE'
        },
        {
            id: 'southwest_logistics',
            name: '西南铝业生成中心',
            image: 'https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?q=80&w=1000&auto=format&fit=crop',
            description: '地处西南核心制造区，拥有先进的铝材生产线。',
            component: 'FactoryPlayerSSE'
        },
    ])

    // 当前选中的工厂ID
    const selectedFactoryId = ref(localStorage.getItem('selectedFactoryId') || 'packet_factory')

    // 当前工厂信息
    const currentFactory = computed(() => {
        return factories.value.find(f => f.id === selectedFactoryId.value)
    })

    // 设置当前工厂
    const setCurrentFactory = (factoryId) => {
        const factory = factories.value.find(f => f.id === factoryId)
        if (factory) {
            selectedFactoryId.value = factoryId
            localStorage.setItem('selectedFactoryId', factoryId)
        }
    }

    // 获取工厂列表
    const getFactories = () => {
        return factories.value
    }

    // ============ 工厂仿真动画状态 (Factory Animation State) ============
    // 核心数据源：存储完整的状态序列
    const historyData = ref([])
    // 当前时间步索引
    const currentIndex = ref(0)
    // 是否正在播放
    const isPlaying = ref(false)
    // 播放速度 (毫秒/步)
    const playbackSpeed = ref(1000)

    // 总步数 (给进度条用)
    const totalSteps = computed(() => historyData.value.length)

    // 当前帧的详细状态数据 (给画布渲染用)
    const currentState = computed(() => {
        if (historyData.value.length === 0) return {}
        // 确保索引不越界
        const index = Math.min(currentIndex.value, historyData.value.length - 1)
        return historyData.value[index] || {}
    })

    // ============ 动画播放方法 (Animation Actions) ============

    // 1. 加载完整的历史数据 (通常用于回放录像)
    // data 格式: Array<FactoryState>
    function loadData(data) {
        isPlaying.value = false
        historyData.value = data
        currentIndex.value = 0
    }

    // 2. 加载命令队列 (用于安全巡检等仿真案例)
    // queue 格式: Array<{ x, y, label, wait? }>
    function loadCommandQueue(queue) {
        isPlaying.value = false

        if (!queue || queue.length === 0) {
            historyData.value = []
            return
        }

        // 转换逻辑：将每个 Step 包装成一个标准的 FactoryState
        const convertedHistory = queue.map((step, index) => {
            return {
                env_timeline: index + 1,
                label: step.label || `Step ${index + 1}`,
                grid_state: {
                    positions_xy: [[step.x, step.y]],
                    is_active: [true]
                },
                machines: [],
                active_transfers: [],
                _meta: { wait: step.wait || 0 }
            }
        })

        historyData.value = convertedHistory
        currentIndex.value = 0
    }

    // 切换播放/暂停
    function togglePlay() {
        if (historyData.value.length === 0) return

        // 如果已经在最后一步，点击播放则重置到开始
        if (!isPlaying.value && currentIndex.value >= totalSteps.value - 1) {
            currentIndex.value = 0
        }
        isPlaying.value = !isPlaying.value
    }

    // 设置当前索引 (用于拖拽滑块)
    function setIndex(index) {
        let val = parseInt(index)
        if (isNaN(val)) val = 0
        if (val < 0) val = 0
        if (val >= totalSteps.value) val = totalSteps.value - 1
        currentIndex.value = val
    }

    // 前进一帧 (由 Visualization 组件在动画循环中调用)
    // 返回值: true = 成功进入下一帧; false = 已结束或暂停
    function nextStep() {
        // 如果暂停了，不再推进
        if (!isPlaying.value) return false

        if (currentIndex.value < totalSteps.value - 1) {
            currentIndex.value++
            return true
        } else {
            isPlaying.value = false // 播放结束
            return false
        }
    }

    // 重置
    function reset() {
        isPlaying.value = false
        currentIndex.value = 0
    }

    return {
        // Factory Management
        factories,
        selectedFactoryId,
        currentFactory,
        setCurrentFactory,
        getFactories,

        // Animation State
        historyData,
        currentIndex,
        isPlaying,
        playbackSpeed,

        // Animation Computed
        totalSteps,
        currentState,

        // Animation Actions
        loadData,
        loadCommandQueue,
        togglePlay,
        setIndex,
        nextStep,
        reset
    }
})
