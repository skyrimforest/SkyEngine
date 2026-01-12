from pyjobshop import Model

model = Model()

jobs = [model.add_job() for _ in range(4)]
tasks = [[model.add_task(job=job) for _ in range(2)] for job in jobs]
machines = [model.add_machine() for _ in range(2)]

for job in range(len(jobs)):
    for task in tasks[job]:
        for machine in machines:
            duration = job + 1
            model.add_mode(task, machine, duration)

print(model.summary())

result = model.solve(display=False)
print(result)
for task in result.best.tasks:
    print(task)
    
from pyjobshop.plot import plot_machine_gantt

plot_machine_gantt(result.best, model.data())