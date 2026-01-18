import random


# ============ 工厂类函数 ============
class FactorySimulator:
    """工厂模拟器类，生成AGV轨迹和机器状态数据"""

    @staticmethod
    def generate_agv_data(step):
        """生成AGV轨迹数据"""
        agv_trajectories = [
            # --- 起始点 (5, 2) ---
            (5, 2),
            # --- 移动到 (5, 11) ---
            (5, 3),
            (5, 4),
            (5, 5),
            (5, 6),
            (5, 7),
            (5, 8),
            (5, 9),
            (5, 10),
            (5, 11),
            # --- 移动到 (8, 11) ---
            (6, 11),
            (7, 11),
            (8, 11),
            # --- 移动到 (8, 9) ---
            (8, 10),
            (8, 9),
            # --- 移动到 (8, 6) ---
            (8, 8),
            (8, 7),
            (8, 6),
            # --- 移动到 (8, 4) ---
            (8, 5),
            (8, 4),
            # --- 移动到 (10, 4) ---
            (9, 4),
            (10, 4),
            # --- 移动到 (14, 4) ---
            (11, 4),
            (12, 4),
            (13, 4),
            (14, 4),
            # --- 移动到 (16, 4) ---
            (15, 4),
            (16, 4),
            # --- 掉头返回到 (14, 4) ---
            (15, 4),
            (14, 4),
            # --- 移动到 (14, 6) ---
            (14, 5),
            (14, 6),
            # --- 移动到 (14, 9) ---
            (14, 7),
            (14, 8),
            (14, 9),
            # --- 移动到 (14, 11) ---
            (14, 10),
            (14, 11),
            # --- 移动到 (8, 11) ---
            (13, 11),
            (12, 11),
            (11, 11),
            (10, 11),
            (9, 11),
            (8, 11),
            # --- 移动到 (5, 11) ---
            (7, 11),
            (6, 11),
            (5, 11),
            # --- 返回起点 (5, 2) ---
            (5, 10),
            (5, 9),
            (5, 8),
            (5, 7),
            (5, 6),
            (5, 5),
            (5, 4),
            (5, 3),
            (5, 2),
        ]

        if step < len(agv_trajectories):
            x, y = agv_trajectories[step]
            return [{"x": x, "y": y, "active": True}]
        return [{"x": 5, "y": 2, "active": False}]

    @staticmethod
    def generate_machine_states(step):
        """生成机器状态数据"""
        m1 = {"id": "M1", "status": "IDLE", "load": 0}
        m2 = {"id": "M2", "status": "IDLE", "load": 0}
        m3 = {"id": "M3", "status": "IDLE", "load": 0}

        # 阶段1: 预热 (Step 5-15)
        if 5 <= step < 16:
            m1 = {"id": "M1", "status": "WORKING", "load": 10 + (step - 5) * 2}

        # 阶段2: 高负荷作业 (Step 16-35)
        if 16 <= step < 36:
            m1 = {"id": "M1", "status": "WORKING", "load": 60 + random.randint(0, 20)}
            m2 = {"id": "M2", "status": "WORKING", "load": 40 + random.randint(0, 10)}

        # 阶段3: 模拟故障 (Step 36-42)
        if 36 <= step <= 42:
            m1 = {"id": "M1", "status": "BROKEN", "load": 99}
            m2 = {"id": "M2", "status": "IDLE", "load": 0}
            m3 = {"id": "M3", "status": "WORKING", "load": 20}

        # 阶段4: 恢复与收尾 (Step 43-54)
        if step > 42:
            cooldown = max(0, 50 - (step - 42) * 5)
            m1 = {"id": "M1", "status": "WORKING", "load": cooldown}
            m2 = {"id": "M2", "status": "WORKING", "load": cooldown // 2}

        # 结束时刻归零
        if step == 54:
            m1 = {"id": "M1", "status": "IDLE", "load": 0}
            m2 = {"id": "M2", "status": "IDLE", "load": 0}

        return {"M1": m1, "M2": m2, "M3": m3}

    @staticmethod
    def generate_metrics_data(step):
        """生成性能指标数据"""
        machine_states = FactorySimulator.generate_machine_states(step)
        m_load = machine_states["M1"]["load"]

        # 效率计算
        if m_load > 0 and m_load < 80:
            eff_val = 60 + random.random() * 20
            eff_type = "success"
        elif m_load >= 80 and m_load < 99:
            eff_val = 90
            eff_type = "warning"
        elif m_load == 99:
            eff_val = 0
            eff_type = "danger"
        else:
            eff_val = 0
            eff_type = "info"

        # 利用率计算
        util_val = min(100, step * 2)
        if step > 40:
            util_val = max(0, 100 - (step - 40) * 10)

        return {
            "step": step,
            "machine": {
                "data": [
                    m_load,
                    machine_states["M2"]["load"],
                    machine_states["M3"]["load"],
                    random.randint(0, 10),
                    0,
                ],
                "labels": ["M1", "M2", "M3", "M4", "M5"],
            },
            "agv": {
                "data": [
                    min(int(step * 1.5), 100),  # 耗电量
                    2 if 0 < step < 54 else 0,  # 速度
                    step // 10,  # 任务数
                    1 if 36 <= step <= 42 else 0,  # 异常
                ]
            },
            "job": {"data": [100 + step * 5, step * 2, 0, 0, 0]},
            "keyMetrics": {
                "efficiency": {"value": f"{int(eff_val)}%", "type": eff_type},
                "utilization": {
                    "value": f"{int(util_val)}%",
                    "type": "warning" if util_val > 80 else "success",
                },
            },
        }

    @staticmethod
    def get_events(step):
        """获取该步骤的事件"""
        events_map = {
            0: {
                "title": "系统就绪",
                "message": "AGV #1 已上线，坐标 (5, 2)，等待指令",
                "type": "info",
            },
            10: {
                "title": "进入作业区",
                "message": "AGV 到达上料缓冲区 (Y=11)，M1 开始预热",
                "type": "success",
            },
            27: {
                "title": "折返点装载",
                "message": "AGV 到达最远端 (16, 4)，执行自动装载任务",
                "type": "task",
            },
            36: {
                "title": "设备告警",
                "message": "M1 主轴过载 (Load 99%)，触发安全停机",
                "type": "error",
            },
            43: {
                "title": "故障排除",
                "message": "M1 重启完成，系统恢复正常运行",
                "type": "success",
            },
            54: {
                "title": "任务完成",
                "message": "AGV 返回原点 (5, 2)，作业流程结束",
                "type": "success",
            },
        }
        return events_map.get(step)
