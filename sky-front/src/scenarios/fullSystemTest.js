// src/scenarios/fullSystemTest.js

/**
 * 模拟完整的系统运行剧本
 * 包含：AGV移动、机器状态变化、指标波动、事件触发
 */
const SCENARIO_FRAMES = [
    // --- 第 0 步：初始化 ---
    {
        step: 0,
        // 环境快照
        env: {
            agvs: [{ x: 5, y: 2, active: true }, { x: 14, y: 4, active: true }],
            machines: {
                'M1': { id: 'M1', status: 'IDLE', load: 0 },
                'M2': { id: 'M2', status: 'IDLE', load: 0 }
            }
        },
        // 指标快照
        metrics: {
            machineData: { data: [0, 0, 0, 0, 0] },
            agvData: { data: [0, 0, 0, 0] },
            jobData: { data: [0, 0, 0, 0, 0] },
            keyMetrics: {
                efficiency: { value: '0%', type: 'info' },
                utilization: { value: '0%', type: 'info' }
            }
        },
        // 事件 (可选)
        event: { title: '测试启动', message: '系统初始化完成', type: 'success' }
    },
    // --- Frame 1 ---
    {
        step: 1,
        env: {
            agvs: [{ x: 5, y: 3, active: true }, { x: 14, y: 5, active: true }], // AGV 移动了
            machines: {
                'M1': { id: 'M1', status: 'WORKING', load: 20 },
                'M2': { id: 'M2', status: 'IDLE', load: 0 }
            }
        },
        metrics: {
            machineData: { data: [20, 0, 0, 0, 0] },
            keyMetrics: { efficiency: '20%', type: 'primary' }
        },
        event: { title: '任务下发', message: 'T-101 开始执行', type: 'task' }
    },

    // --- 第 2 步：运输中 ---
    {
        step: 2,
        env: {
            agvs: [
                { id: 1, x: 5, y: 4, active: true }, // 向下移动
                { id: 2, x: 14, y: 6, active: true }
            ],
            machines: [
                { id: 'M1', status: 'WORKING', load: 45 },
                { id: 'M2', status: 'WORKING', load: 10 },
                { id: 'M3', status: 'IDLE', load: 0 },
            ]
        },
        metrics: {
            machineData: { data: [45, 10, 0, 0, 0] },
            agvData: { data: [2, 2, 0, 0] },
            jobData: { data: [120, 0, 0, 0, 0] },
            keyMetrics: { efficiency: '60%', utilization: '40%' }
        }
        // 本帧无事件
    },

    // --- 第 3 步：机器高负载 & 报警模拟 ---
    {
        step: 3,
        env: {
            agvs: [
                { id: 1, x: 8, y: 4, active: true }, // 到达 M1
                { id: 2, x: 13, y: 6, active: true }
            ],
            machines: [
                { id: 'M1', status: 'BROKEN', load: 99 }, // 模拟故障
                { id: 'M2', status: 'WORKING', load: 30 },
                { id: 'M3', status: 'WORKING', load: 15 },
            ]
        },
        metrics: {
            machineData: { data: [99, 30, 15, 0, 0] }, // 图表飙升
            agvData: { data: [3, 2, 0, 0] },
            jobData: { data: [120, 240, 0, 0, 0] }, // 延迟增加
            keyMetrics: {
                efficiency: '45%', type: 'warning',
                utilization: '60%', type: 'success'
            }
        },
        event: {
            title: '设备故障',
            message: 'M1 负载过高导致停机，请求维护',
            type: 'error'
        }
    },

    // --- 第 4 步：故障恢复 ---
    {
        step: 4,
        env: {
            agvs: [
                { id: 1, x: 7, y: 6, active: true },
                { id: 2, x: 13, y: 9, active: true }
            ],
            machines: [
                { id: 'M1', status: 'IDLE', load: 0 }, // 恢复
                { id: 'M2', status: 'WORKING', load: 50 },
                { id: 'M3', status: 'WORKING', load: 60 },
            ]
        },
        metrics: {
            machineData: { data: [10, 50, 60, 20, 0] },
            agvData: { data: [4, 3, 0, 0] },
            keyMetrics: { efficiency: '75%', type: 'primary', utilization: '40%' }
        },
        event: {
            title: '故障恢复',
            message: 'M1 重启成功，恢复生产',
            type: 'success'
        }
    },

    // --- 第 5 步：完成 ---
    {
        step: 5,
        env: {
            agvs: [
                { id: 1, x: 5, y: 2, active: true }, // 回原点
                { id: 2, x: 14, y: 4, active: true }
            ],
            machines: [
                { id: 'M1', status: 'IDLE', load: 0 },
                { id: 'M2', status: 'IDLE', load: 0 },
                { id: 'M3', status: 'IDLE', load: 0 },
            ]
        },
        metrics: {
            machineData: { data: [5, 10, 20, 5, 5] },
            agvData: { data: [5, 5, 0, 0] },
            keyMetrics: { efficiency: '90%', type: 'success', utilization: '0%' }
        },
        event: {
            title: '任务完结',
            message: '所有批次处理完毕',
            type: 'success'
        }
    }
]
/**
 * 驱动器：负责按时间节拍将静态数据 "Push" 到 Store 中
 */
export function runFullSystemTest(factoryStore, monitorStore, onFinish) {
    let frameIndex = 0;

    // 1. 初始化
    factoryStore.reset();
    monitorStore.clear();
    factoryStore.isPlaying = true; // 开启播放状态，让 Store 知道我们在进行实时更新

    // 2. 启动定时器 (模拟时间流逝)
    const timer = setInterval(() => {
        // 结束条件
        if (frameIndex >= SCENARIO_FRAMES.length) {
            clearInterval(timer);
            factoryStore.isPlaying = false;
            if (onFinish) onFinish();
            return;
        }

        const frame = SCENARIO_FRAMES[frameIndex];

        // --- A. 推送环境快照 (To Factory Store) ---
        if (frame.env) {
            // 构造符合 Store 要求的 Snapshot 对象
            const snapshot = {
                timestamp: `T+${frame.step}s`,
                grid_state: {
                    positions_xy: frame.env.agvs.map(a => [a.x, a.y]),
                    is_active: frame.env.agvs.map(a => a.active)
                },
                machines: frame.env.machines,
                active_transfers: [] // 这里可以扩展
            };

            // 【关键】调用 Push 接口
            factoryStore.pushSnapshot(snapshot);
        }

        // --- B. 推送指标 (To Monitor Store) ---
        if (frame.metrics) {
            const metricsPayload = {
                machine: frame.metrics.machineData ? {
                    data: frame.metrics.machineData.data,
                    labels: ['M1', 'M2', 'M3', 'M4', 'M5']
                } : undefined,
                agv: frame.metrics.agvData ? { data: frame.metrics.agvData.data } : undefined,
                job: frame.metrics.jobData ? { data: frame.metrics.jobData.data } : undefined,
                keyMetrics: frame.metrics.keyMetrics
            };

            // 【关键】调用 Push 接口
            monitorStore.pushMetrics(metricsPayload);
        }

        // --- C. 推送事件 (To Monitor Store) ---
        if (frame.event) {
            // 【关键】调用 Push 接口
            monitorStore.pushEvent({
                title: frame.event.title,
                message: frame.event.message,
                type: frame.event.type,
                idx: frame.step
            });
        }

        frameIndex++;
    }, 1500); // 模拟每 1.5 秒产生一个新时间步

    // 返回停止句柄
    return () => clearInterval(timer);
}