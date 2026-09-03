"""
@Project ：SkyEngine
@File    ：job.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/1 10:42
"""

import random
from typing import List
from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    Job,
    Operation,
)


def _apply_job_metadata(
    job: Job,
    meta: dict,
) -> None:
    """把 config 声明的 job 级元数据传播到 Job 与其全部 Operation。

    只覆盖 config 明确提供的键；缺失键保持构造默认值，
    保证随机策略等无 config 源路径的行为不变。
    """
    if "release" in meta and meta["release"] is not None:
        job.release = float(meta["release"])
    if "due" in meta and meta["due"] is not None:
        job.due = float(meta["due"])
    if "priority" in meta and meta["priority"] is not None:
        job.priority = int(meta["priority"])
    if "name" in meta and meta["name"] is not None:
        job.name = str(meta["name"])
    for op in job.ops:
        if "release" in meta and meta["release"] is not None:
            op.release = float(meta["release"])
        if "due" in meta and meta["due"] is not None:
            op.due = float(meta["due"])
        if "priority" in meta and meta["priority"] is not None:
            op.priority = int(meta["priority"])


def generate_jobs(job_config: JobConfig) -> List[Job]:
    """
    根据 JobConfig 随机生成一批 Job。
    """
    random.seed(job_config.seed)
    jobs: List[Job] = []

    metadata = job_config.custom_job_metadata
    if metadata is not None and job_config.custom_jobs is not None:
        if len(metadata) != len(job_config.custom_jobs):
            raise ValueError(
                "JobConfig.custom_job_metadata length "
                f"({len(metadata)}) must match custom_jobs length "
                f"({len(job_config.custom_jobs)})."
            )
    if metadata is not None and job_config.custom_jobs is None:
        raise ValueError(
            "JobConfig.custom_job_metadata requires custom_jobs to be set."
        )

    if job_config.strategy == "random":
        for j in range(job_config.num_jobs):
            # 随机工序数
            num_ops = random.randint(
                job_config.min_ops_per_job, job_config.max_ops_per_job
            )
            ops: List[Operation] = []

            for op_id in range(num_ops):
                # 随机处理时间
                proc_time = random.randint(
                    job_config.min_proc_time, job_config.max_proc_time
                )

                # 随机可用机器选项
                machine_options = random.sample(
                    range(job_config.total_machines),
                    k=min(job_config.machine_choices, job_config.total_machines),
                )

                op = Operation(
                    job_id=j,
                    op_id=op_id,
                    machine_options=machine_options,
                    proc_time=proc_time,
                    release=0.0,
                    due=None,
                )
                ops.append(op)

            jobs.append(Job(job_id=j, ops=ops))
    elif job_config.strategy == "custom":
        for j, job_info in enumerate(job_config.custom_jobs):
            ops: List[Operation] = []
            for op_id, op_info in enumerate(job_info):
                op = Operation(
                    job_id=j,
                    op_id=op_id,
                    machine_options=op_info[0],
                    proc_time=op_info[1],
                )
                ops.append(op)
            jobs.append(Job(job_id=j, ops=ops))
    elif job_config.strategy == "custom_time":
        for j, job_info in enumerate(job_config.custom_jobs):
            ops: List[Operation] = []
            for op_id, op_info in enumerate(job_info):
                options_with_time = op_info[0]  # [(machine_id, proc_time), ...]
                op_processing_time_config = op_info[2] if len(op_info) > 2 else None
                op = Operation(
                    job_id=j,
                    op_id=op_id,
                    machine_options=[mid for mid, _pt in options_with_time],
                    machine_options_with_time=options_with_time,
                    proc_time=op_info[1],
                    nominal_proc_time=op_info[1],
                    processing_time_config=op_processing_time_config,
                )
                ops.append(op)
            jobs.append(Job(job_id=j, ops=ops))
    if metadata is not None:
        for job, meta in zip(jobs, metadata):
            _apply_job_metadata(job, meta)
    return jobs
