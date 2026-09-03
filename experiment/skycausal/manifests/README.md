# 外部求解器 Manifest 接入状态

## 已接入（manifest + catalog 可加载）

### fjsp/（3 个，SkyEngine-FJSP 仓库）
- `fjsp.cp_sat` — CP-SAT (OR-Tools)，精确求解，`skyengine-fjsp-best`
- `fjsp.de` — 差分进化，`skyengine-fjsp-de`
- `fjsp.pso` — 粒子群，`skyengine-fjsp-pso`

### mapf/（9 个，SkyEngine-MAPF 仓库，2026-08-26 新增）
classical 镜像（同一 `skyengine-mapf-classical`，按 `MAPF_BACKEND` 区分）：
- `mapf.eecbs` / `mapf.pbs` / `mapf.lns2`（mapf_lns2）/ `mapf.lacam3`
- `mapf.rhcr_style_pbs`（rhcr_style_pbs）/ `mapf.cbsh2_rtc`（cbsh2_rtc）
- `mapf.lg_lacam`（lg_lacam）

独立镜像：
- `mapf.lacam` — `skyengine-mapf-lacam`（pylacam-pibt）
- `mapf.pibt` — `skyengine-mapf-pibt`（pypibt-main）

全部为 rolling session API（/init、/plan、/probe、/cancel、/session delete），
admission_tier=shadow，capability 证据标注为 compose/adapter 源码静态核对，
尚未做活服务一致性验证（活体验证属后续预注册工作）。

## 未接入（镜像未本地构建，需先 build 再记摘要）

- `mapf.astar`（docker 版；主仓进程内已有 `mapf.astar`/`reservation_astar` 可用）
- `mapf.gpt` — MAPF-GPT，需 CUDA 构建
- `fjsp.drl` — Multi-PPO，需 CUDA 构建

镜像构建后按 `skycausal.solver-manifest.v1` 补 manifest，
digest 取 `docker images --no-trunc` 的完整镜像 ID。
