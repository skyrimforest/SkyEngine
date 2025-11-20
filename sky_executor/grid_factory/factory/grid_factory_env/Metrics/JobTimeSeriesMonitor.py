from gymnasium import Wrapper
import numpy as np


class TimeSeriesMonitor(Wrapper):
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.timeline = []
        self._record()
        return obs

    def step(self, action):
        obs, rew, ter, tru, info = self.env.step(action)
        self._record()
        return obs, rew, ter, tru, info

    def _record(self):
        self.timeline.append(
            {
                "jobs": [
                    (op.op_id, op.status, op.remaining, op.source, op.target)
                    for op in self.env.jobs
                ],
                "machines": [
                    (m.current_op_id, m.busy_flag, m.remaining_time)
                    for m in self.env.machines
                ],
                "agvs": [
                    (a.current_task_id, a.pos, a.dest, int(a.current_task is None))
                    for a in self.env.get_agv_info()
                ],
                "time": self.env.env_timeline,
            }
        )
