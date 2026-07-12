"""
Injector — 异常事件注入器（纯状态机）

================================================================================
设计原则
================================================================================

1. **纯状态机**：只维护故障状态，不修改 env，不调用 DiffEmitter，不知道 pogema。
   - 维护三类状态：failed_machines / failed_agvs / canceled_jobs / env_paused
   - 输出 mask dict + 事件信封列表

2. **外部驱动**：通过 inject(event) 接受外部触发（线程安全）。
   - 镜像 sim_server._pending_inserts 的 deque + Lock 模式
   - /sim/inject_event HTTP handler -> manager.inject_event(body) -> injector.inject(event)

3. **零侵入求解器**：Injector 不直接改 OBS，不直接改求解器输入。
   - mask 只是"环境状态的派生视图"
   - 外面（Coordinator）负责读 mask 后过滤候选集
   - 求解器看到的是"更小的问题"，不需要知道为什么变小

================================================================================
集成契约
================================================================================

SimulationManager 职责：
1. __init__ 中创建 Injector: self.injector = Injector(n_machines, n_agvs, n_jobs)
2. /sim/inject_event handler 调 self.injector.inject(body)
3. _run_loop 中，在 _drain_pending_inserts 之后、coordinator.decide 之前：
     mask, events = self.injector.apply(step)
     self._apply_mask_to_env(mask)            # 把 mask 落到 env 状态
     for ev in events:
         self._diff.emit_injection(ev)         # 路由到 SSE/JSONL
     coordinator.decide(self.obs)              # coordinator 看到的是已更新的状态

Coordinator 职责（"变换和回复"）：
- 读 mask["failed_machine_ids"]，从候选 machine 列表里减掉
- 读 mask["failed_agv_ids"]，从 idle AGV 池里减掉
- 或调 injector.is_machine_failed(mid) 等查询方法做细粒度判断

================================================================================
用法示例
================================================================================

    >>> inj = Injector(n_machines=6, n_agvs=4, n_jobs=10)

    # 外部触发（HTTP handler 调用，线程安全）
    >>> inj.inject({"event_type": "machine_fail", "target_id": 2, "duration": 10})
    'a1b2c3d4'
    >>> inj.inject({"event_type": "job_cancel", "target_id": 3})

    # _run_loop 每步调用
    >>> mask, events = inj.apply(step=50)
    >>> mask["failed_machine_ids"]
    [2]
    >>> mask["machine_available"]
    array([ True,  True, False,  True,  True,  True])
    >>> events[0]["event_type"]
    'machine_fail'

    # 第 60 步后自动恢复
    >>> mask, events = inj.apply(step=60)
    >>> events[0]["event_type"]
    'machine_recover'
    >>> events[0]["payload"]["auto"]
    True

================================================================================
"""

import collections
import logging
import threading
import uuid
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ==================== 事件类型常量 ====================

EVENT_MACHINE_FAIL = "machine_fail"
EVENT_MACHINE_RECOVER = "machine_recover"
EVENT_AGV_FAIL = "agv_fail"
EVENT_AGV_RECOVER = "agv_recover"
EVENT_JOB_CANCEL = "job_cancel"
EVENT_ENV_PAUSE = "env_pause"
EVENT_ENV_RESUME = "env_resume"

SUPPORTED_EVENTS = frozenset({
    EVENT_MACHINE_FAIL,
    EVENT_MACHINE_RECOVER,
    EVENT_AGV_FAIL,
    EVENT_AGV_RECOVER,
    EVENT_JOB_CANCEL,
    EVENT_ENV_PAUSE,
    EVENT_ENV_RESUME,
})

# 支持 duration 的类型（到期自动 recover/resume）
AUTO_RECOVERABLE = frozenset({
    EVENT_MACHINE_FAIL,
    EVENT_AGV_FAIL,
    EVENT_ENV_PAUSE,
})


class InjectorError(ValueError):
    """Injector 输入校验失败。"""


# ==================== Injector ====================


class Injector:
    """异常事件注入器 — 纯状态机。

    维护三类故障状态：
        - failed_machines: dict[mid -> {since_step, until_step, reason, event_id}]
        - failed_agvs:     dict[aid -> {since_step, until_step, reason, event_id}]
        - canceled_jobs:   set[jid]
        - env_paused_until: Optional[int]  (None=未暂停)

    每步 apply(step) 流程：
        1. 锁内排空 _pending 队列
        2. 应用每个 pending event，更新状态，产生事件信封
        3. 扫描 auto-recoverable 故障，duration 到期的自动 recover
        4. 从权威状态生成 mask dict
        5. 返回 (mask, events)
    """

    def __init__(
        self,
        n_machines: int,
        n_agvs: int,
        n_jobs: int,
    ):
        if n_machines < 0 or n_agvs < 0 or n_jobs < 0:
            raise InjectorError(
                f"维度不能为负: n_machines={n_machines}, n_agvs={n_agvs}, n_jobs={n_jobs}"
            )

        self.n_machines = n_machines
        self.n_agvs = n_agvs
        self.n_jobs = n_jobs

        # ---- 权威状态 ----
        self._failed_machines: dict[int, dict] = {}
        self._failed_agvs: dict[int, dict] = {}
        self._canceled_jobs: set[int] = set()
        self._env_paused_until: Optional[int] = None

        # ---- 待处理事件队列（线程安全）----
        self._pending: collections.deque = collections.deque()
        self._lock = threading.Lock()

        # ---- 当前 step（由 apply 更新，方便查询方法使用）----
        self._current_step: int = 0

    # ==================== 外部 API ====================

    def inject(self, event: dict) -> str:
        """外部触发：把事件加入待执行队列。线程安全。

        Args:
            event: dict，字段如下
                event_type (str): 必填，见 SUPPORTED_EVENTS
                target_id (int):   machine/agv/job 的 id；env_pause/resume 时可省略
                duration (int):    持续步数，默认 0
                                   - 0 = 瞬时事件（fail 需手动 recover，job_cancel 永久）
                                   - >0 = 到 step+duration 时自动 recover（仅对 AUTO_RECOVERABLE）
                reason (str):      可选，附加描述
                payload (dict):    可选，透传到事件信封

        Returns:
            event_id: str (uuid4 前 8 位)

        Raises:
            InjectorError: 校验失败
        """
        validated = self._validate_event(event)
        with self._lock:
            self._pending.append(validated)
        logger.debug(f"[Injector] queued event: {validated['event_id']} {validated['event_type']}")
        return validated["event_id"]

    def apply(self, step: int) -> tuple[dict, list[dict]]:
        """_run_loop 每步调用。返回 (mask, events)。

        - mask: dict，包含 bool 向量 + 失败 id 列表 + env_active 标志
        - events: list[dict]，本次 step 触发的事件信封（含手动 inject 触发的 + 自动 recover 的）
                  外部（SimulationManager）负责把 events 路由到 SSE / JSONL / DiffEmitter
        """
        self._current_step = step
        events_emitted: list[dict] = []

        # 1. 排空 pending 队列
        with self._lock:
            pending_snapshot = list(self._pending)
            self._pending.clear()
        for ev in pending_snapshot:
            events_emitted.extend(self._apply_event(ev, step))

        # 2. 自动恢复（duration 到期）
        events_emitted.extend(self._process_auto_recover(step))

        # 3. 生成 mask
        mask = self._build_mask()

        return mask, events_emitted

    def get_mask(self) -> dict:
        """读取当前 mask 快照（只读，不触发状态变更）。

        适用于：Coordinator 在 decide() 中途想再确认一次状态、或前端轮询展示。
        """
        return self._build_mask()

    def reset(self):
        """episode 边界清理。清空所有状态和待处理队列。"""
        with self._lock:
            self._pending.clear()
        self._failed_machines.clear()
        self._failed_agvs.clear()
        self._canceled_jobs.clear()
        self._env_paused_until = None
        self._current_step = 0
        logger.debug("[Injector] reset")

    # ==================== 查询方法（供 Coordinator 细粒度判断）====================

    def is_machine_failed(self, mid: int) -> bool:
        return mid in self._failed_machines

    def is_agv_failed(self, aid: int) -> bool:
        return aid in self._failed_agvs

    def is_job_canceled(self, jid: int) -> bool:
        return jid in self._canceled_jobs

    def is_env_active(self) -> bool:
        return self._env_paused_until is None

    def get_failed_machine_ids(self) -> list[int]:
        return sorted(self._failed_machines.keys())

    def get_failed_agv_ids(self) -> list[int]:
        return sorted(self._failed_agvs.keys())

    def get_canceled_job_ids(self) -> list[int]:
        return sorted(self._canceled_jobs)

    # ==================== 内部实现 ====================

    def _validate_event(self, event: dict) -> dict:
        """校验并标准化外部输入。失败抛 InjectorError。"""
        if not isinstance(event, dict):
            raise InjectorError(f"event 必须是 dict, 得到: {type(event).__name__}")

        event_type = event.get("event_type")
        if event_type not in SUPPORTED_EVENTS:
            raise InjectorError(
                f"未知 event_type: {event_type!r}, 支持: {sorted(SUPPORTED_EVENTS)}"
            )

        target_id = event.get("target_id")
        try:
            duration = int(event.get("duration", 0))
        except (TypeError, ValueError):
            raise InjectorError(f"duration 必须是 int, 得到: {event.get('duration')!r}")
        if duration < 0:
            raise InjectorError(f"duration 不能为负, 得到: {duration}")

        # target_id 校验（按事件类型）
        if event_type in (EVENT_MACHINE_FAIL, EVENT_MACHINE_RECOVER):
            if not isinstance(target_id, int) or not (0 <= target_id < self.n_machines):
                raise InjectorError(
                    f"machine event 需要 target_id 在 [0, {self.n_machines}), 得到: {target_id!r}"
                )
        elif event_type in (EVENT_AGV_FAIL, EVENT_AGV_RECOVER):
            if not isinstance(target_id, int) or not (0 <= target_id < self.n_agvs):
                raise InjectorError(
                    f"agv event 需要 target_id 在 [0, {self.n_agvs}), 得到: {target_id!r}"
                )
        elif event_type == EVENT_JOB_CANCEL:
            if not isinstance(target_id, int) or not (0 <= target_id < self.n_jobs):
                raise InjectorError(
                    f"job event 需要 target_id 在 [0, {self.n_jobs}), 得到: {target_id!r}"
                )
        # env_pause / env_resume: target_id 不需要

        # duration 仅对 AUTO_RECOVERABLE 有意义
        if duration > 0 and event_type not in AUTO_RECOVERABLE:
            logger.warning(
                f"event_type={event_type!r} 不支持 duration, 忽略 duration={duration}"
            )
            duration = 0

        return {
            "event_id": uuid.uuid4().hex[:8],
            "event_type": event_type,
            "target_id": target_id,
            "duration": duration,
            "reason": str(event.get("reason", "")),
            "payload": dict(event.get("payload", {})),
        }

    def _apply_event(self, ev: dict, step: int) -> list[dict]:
        """应用单个 pending event，更新内部状态。返回要发出的事件信封列表。"""
        et = ev["event_type"]
        tid = ev["target_id"]
        dur = ev["duration"]
        reason = ev["reason"]
        payload = ev["payload"]

        emitted: list[dict] = []

        if et == EVENT_MACHINE_FAIL:
            until = step + dur if dur > 0 else None  # None = 永久（需手动 recover）
            self._failed_machines[tid] = {
                "since_step": step,
                "until_step": until,
                "reason": reason,
                "event_id": ev["event_id"],
            }
            emitted.append(self._make_envelope(ev, step, level="ERROR"))

        elif et == EVENT_MACHINE_RECOVER:
            if tid in self._failed_machines:
                del self._failed_machines[tid]
                emitted.append(self._make_envelope(ev, step, level="SUCCESS"))
            else:
                logger.warning(f"[Injector] machine {tid} 未故障, recover 无效")

        elif et == EVENT_AGV_FAIL:
            until = step + dur if dur > 0 else None
            self._failed_agvs[tid] = {
                "since_step": step,
                "until_step": until,
                "reason": reason,
                "event_id": ev["event_id"],
            }
            emitted.append(self._make_envelope(ev, step, level="ERROR"))

        elif et == EVENT_AGV_RECOVER:
            if tid in self._failed_agvs:
                del self._failed_agvs[tid]
                emitted.append(self._make_envelope(ev, step, level="SUCCESS"))
            else:
                logger.warning(f"[Injector] agv {tid} 未故障, recover 无效")

        elif et == EVENT_JOB_CANCEL:
            self._canceled_jobs.add(tid)
            emitted.append(self._make_envelope(ev, step, level="WARNING"))

        elif et == EVENT_ENV_PAUSE:
            self._env_paused_until = step + dur if dur > 0 else None
            emitted.append(self._make_envelope(ev, step, level="WARNING"))

        elif et == EVENT_ENV_RESUME:
            self._env_paused_until = None
            emitted.append(self._make_envelope(ev, step, level="INFO"))

        else:
            # 理论上不会到这里（_validate_event 已过滤）
            logger.error(f"[Injector] 未处理的事件类型: {et}")

        return emitted

    def _process_auto_recover(self, step: int) -> list[dict]:
        """扫描所有 auto-recoverable 故障，duration 到期的自动转 recover。

        不需要外面手动 recover——这是 Injector 的内置行为。
        job_cancel 和 duration=0 的 fail 不在此列（永久，需手动恢复）。
        """
        emitted: list[dict] = []

        # machines
        for tid in list(self._failed_machines.keys()):
            entry = self._failed_machines[tid]
            until = entry.get("until_step")
            if until is not None and step >= until:
                del self._failed_machines[tid]
                emitted.append({
                    "event_id": uuid.uuid4().hex[:8],
                    "event_type": EVENT_MACHINE_RECOVER,
                    "target_id": tid,
                    "step": step,
                    "level": "SUCCESS",
                    "reason": f"auto-recovered (failed since step {entry['since_step']})",
                    "payload": {"auto": True, "original_event_id": entry["event_id"]},
                })

        # agvs
        for tid in list(self._failed_agvs.keys()):
            entry = self._failed_agvs[tid]
            until = entry.get("until_step")
            if until is not None and step >= until:
                del self._failed_agvs[tid]
                emitted.append({
                    "event_id": uuid.uuid4().hex[:8],
                    "event_type": EVENT_AGV_RECOVER,
                    "target_id": tid,
                    "step": step,
                    "level": "SUCCESS",
                    "reason": f"auto-recovered (failed since step {entry['since_step']})",
                    "payload": {"auto": True, "original_event_id": entry["event_id"]},
                })

        # env pause
        if self._env_paused_until is not None and step >= self._env_paused_until:
            self._env_paused_until = None
            emitted.append({
                "event_id": uuid.uuid4().hex[:8],
                "event_type": EVENT_ENV_RESUME,
                "target_id": None,
                "step": step,
                "level": "INFO",
                "reason": "auto-resumed",
                "payload": {"auto": True},
            })

        return emitted

    def _make_envelope(self, ev: dict, step: int, level: str) -> dict:
        """把内部事件包装成对外信封（不依赖 diff.py 的 make_envelope，保持纯状态机）。"""
        return {
            "event_id": ev["event_id"],
            "event_type": ev["event_type"],
            "target_id": ev["target_id"],
            "step": step,
            "level": level,
            "reason": ev["reason"],
            "payload": ev["payload"],
        }

    def _build_mask(self) -> dict:
        """从当前权威状态生成 mask dict。

        同时输出 bool 向量（供未来 RL 拼接 obs）和 id 列表（供 Coordinator 快速过滤）。
        两份信息是等价的，提供两种形式是为了外面用得舒服。
        """
        machine_mask = np.ones(self.n_machines, dtype=bool)
        for tid in self._failed_machines:
            machine_mask[tid] = False

        agv_mask = np.ones(self.n_agvs, dtype=bool)
        for tid in self._failed_agvs:
            agv_mask[tid] = False

        job_mask = np.ones(self.n_jobs, dtype=bool)
        for tid in self._canceled_jobs:
            job_mask[tid] = False

        return {
            # bool 向量（供未来 RL obs 拼接）
            "machine_available": machine_mask,
            "agv_available": agv_mask,
            "job_active": job_mask,
            # 标量
            "env_active": self._env_paused_until is None,
            # id 列表（供 Coordinator 快速过滤候选集）
            "failed_machine_ids": sorted(self._failed_machines.keys()),
            "failed_agv_ids": sorted(self._failed_agvs.keys()),
            "canceled_job_ids": sorted(self._canceled_jobs),
            # 元信息
            "step": self._current_step,
        }
