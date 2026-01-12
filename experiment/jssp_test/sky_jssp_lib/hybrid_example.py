import random

num_jobs = 8
num_stages = 3
num_machines = [3, 2, 2]

random.seed(42)

PROCESSING_TIMES = {
    (job, stage): random.randint(5, 15)
    for job in range(num_jobs)
    for stage in range(num_stages)
}


from pyjobshop import Model

model = Model()


def machine_name(stage: int, machine: int):
    return f"$M_{{{stage}{machine}}}$"


def task_name(job: int, stage: int):
    return f"$T_{{{job}{stage}}}$"


machines = [
    [model.add_machine(name=machine_name(k, m)) for m in range(num)]
    for k, num in enumerate(num_machines)
]
jobs = [model.add_job() for _ in range(num_jobs)]
tasks = {}

for j, job in enumerate(jobs):
    for k in range(num_stages):
        tasks[j, k] = model.add_task(job, name=task_name(j, k))
for j in range(num_jobs):
    for k in range(num_stages):
        for machine in machines[k]:
            task = tasks[j, k]
            duration = PROCESSING_TIMES[j, k]
            model.add_mode(task, machine, duration)
for j in range(num_jobs):
    for k in range(num_stages - 1):
        first = tasks[j, k]
        second = tasks[j, k + 1]
        model.add_end_before_start(first, second)

result = model.solve(display=False)
print(result)
from pyjobshop.plot import plot_machine_gantt

data = model.data()
plot_machine_gantt(result.best, model.data(), plot_labels=True)
