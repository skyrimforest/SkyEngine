# SkyEngine Version History

The development history of SkyEngine, starting from version 0.0.1.

---

## v0.0.1 — Project Init (March 31, 2025)

- Repository created, add `.gitignore` and `README.md`
- Project named "tiangong"

---

## v0.0.2 — Core Environment & Agent (May 2025)

- Implement RL environment (`sky_env`), core mechanisms for AGV, Machine, Job, and Operation
- Add `env_step` function for environment interaction (input: actions, step_time)
- Implement GreedAgent and RandomAgent
- Fix Timer logic: restrict timer to not exceed `final_time`, update all AGV/Machine timers
- Add AGV todo queue, fix operation status transfer, add component status management
- Add logging system
- Refactor step mechanism, basic test and reward calculation
- Package name updated

---

## v0.0.3 — Environment Refactoring (November 2025)

- Update new env structure, component creation mechanism
- Basic env can be used, task_step mechanism updated
- Implement assigner (need further work)
- Add pic draw functionality, now draws normally
- SkyGPT module integration, private model design refactored
- Focus on grid env and algorithm research

---

## v0.0.4 — Job Shop & Metrics System (November 2025)

- Update job shop algorithms research, rule-based algorithm
- Double tower model and job shop scheduling
- Metrics calculator, job metrics monitor, operation metrics recording
- Info collection and stat saving
- Fix: priority algorithm doesn't consider `op_id==1`
- Data collection for benchmark creation
- New structure update

---

## v0.0.5 — Experiment & Visualization (December 2025)

- Pre-experiment framework (can be used but results not yet correct)
- Packet factory environment update
- Benchmark results update, AGV blockage monitoring and visualization
- Fix: unit mismatch in AGV travel time calculation
- Migrate to monitor-based metrics collection system
- Add echarts visualization and factory management components
- Update version to v2.0.1 LTS
- Enhance configuration management with file upload and validation
- Enhance machine visualization with dynamic status and load display

---

## v0.0.6 — TianGong Platform (January 2026)

- Prepare for TianGong 1.0 release
- Update new server architecture
- Add SkyEngine system overview documentation
- Add quick start guides for developers and algorithm researchers
- Switch package manager to `uv`
- Add PacketFactoryProxy and enhance factory switching mechanism
- Static proxy done
- Online and offline frontend versions
- Refactor: remove `main.py` and `start.py` files
- Update new dataset

---

## v0.0.7 — Docker Compose Integration (May 2026)

- Docker Compose level system integration: engine, FJSP solver, MAPF solver services all working
- Engine can call FJSP/MAPF `/plan` API via Docker internal network and get 200 response
- `run.py` can be used
- Transition from "build/startup issues" to "simulation state and task completion debugging"
- Update env done, remove solver not needed
- Feature engineering completed with env check

---

## v0.0.8 — Training Pipeline (May 31, 2026) `feature0522`

- Update trainer module
- Add mask mechanism
- Update pro with network and other improvements

---

> Current branch: `feature0522` | Main branch: `main`
