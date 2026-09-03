# Phase 3 Counterfactual Demo

- Allowlist hash: `70c4470fc36ec872181e9b7ca482a59a23dbfb19d33d4ee5ac0a340952b963b1`
- ExogenousTape hash: `f0cf045844e0669bfb8e81fe47c57ee776ad2588087e092b65d07738dcc727c1`
- Deterministic repetition: `True`

## Terminal Normal

| Recipe | Certified | Status | Fallback | Score | Solver Time ms | Rollout Time ms |
|---|---:|---|---:|---:|---:|---:|
| recipe.greedy_nearest_resastar | Y | TERMINAL_SUCCESS | N | 91.000 | 24.711 | 231.748 |
| recipe.greedy_hungarian_resastar | Y | TERMINAL_SUCCESS | Y | 91.000 | 22.247 | 244.220 |
| recipe.greedy_adaptive_resastar | Y | TERMINAL_SUCCESS | Y | 91.000 | 20.235 | 206.303 |
| recipe.greedy_least_congestion_resastar | Y | TERMINAL_SUCCESS | N | 91.000 | 19.338 | 202.023 |
| recipe.greedy_coupling_hungarian_resastar | Y | TERMINAL_SUCCESS | Y | 91.000 | 38.014 | 219.948 |
| recipe.greedy_sjt_resastar | Y | TERMINAL_SUCCESS | N | 91.000 | 19.371 | 203.824 |
| recipe.greedy_urgency_resastar | Y | TERMINAL_SUCCESS | N | 91.000 | 19.082 | 201.640 |
| recipe.greedy_nearest_liveness | Y | TERMINAL_SUCCESS | Y | 90.000 | 18.990 | 200.223 |

Winner: recipe.greedy_nearest_liveness

## Truncated normal

| Recipe | Certified | Status | Fallback | Score | Solver Time ms | Rollout Time ms |
|---|---:|---|---:|---:|---:|---:|
| recipe.greedy_nearest_resastar | Y | HORIZON_REACHED | N | 373.100 | 3.234 | 26.326 |
| recipe.greedy_hungarian_resastar | Y | HORIZON_REACHED | Y | 373.100 | 3.002 | 26.417 |
| recipe.greedy_adaptive_resastar | Y | HORIZON_REACHED | Y | 373.100 | 3.098 | 25.973 |
| recipe.greedy_least_congestion_resastar | Y | HORIZON_REACHED | N | 373.100 | 2.938 | 25.604 |
| recipe.greedy_coupling_hungarian_resastar | Y | HORIZON_REACHED | Y | 373.100 | 3.415 | 26.858 |
| recipe.greedy_sjt_resastar | Y | HORIZON_REACHED | N | 373.100 | 3.273 | 26.798 |
| recipe.greedy_urgency_resastar | Y | HORIZON_REACHED | N | 373.100 | 3.130 | 26.913 |
| recipe.greedy_nearest_liveness | Y | HORIZON_REACHED | N | 363.500 | 3.519 | 26.666 |

Winner: recipe.greedy_nearest_liveness

## Truncated active_machine_failure

| Recipe | Certified | Status | Fallback | Score | Solver Time ms | Rollout Time ms |
|---|---:|---|---:|---:|---:|---:|

Winner: NONE

## Truncated active_agv_failure

| Recipe | Certified | Status | Fallback | Score | Solver Time ms | Rollout Time ms |
|---|---:|---|---:|---:|---:|---:|
| recipe.greedy_nearest_resastar | Y | HORIZON_REACHED | N | 354.600 | 4.544 | 28.618 |
| recipe.greedy_hungarian_resastar | Y | HORIZON_REACHED | Y | 354.600 | 4.278 | 28.042 |
| recipe.greedy_adaptive_resastar | Y | HORIZON_REACHED | Y | 354.600 | 4.331 | 28.715 |
| recipe.greedy_least_congestion_resastar | Y | HORIZON_REACHED | N | 354.600 | 4.277 | 28.081 |
| recipe.greedy_coupling_hungarian_resastar | Y | HORIZON_REACHED | Y | 354.600 | 4.630 | 28.891 |
| recipe.greedy_sjt_resastar | Y | HORIZON_REACHED | N | 354.600 | 6.462 | 39.560 |
| recipe.greedy_urgency_resastar | Y | HORIZON_REACHED | N | 354.600 | 5.517 | 34.042 |
| recipe.greedy_nearest_liveness | Y | HORIZON_REACHED | N | 373.400 | 3.068 | 28.180 |

Winner: recipe.greedy_nearest_resastar

## Truncated congested

| Recipe | Certified | Status | Fallback | Score | Solver Time ms | Rollout Time ms |
|---|---:|---|---:|---:|---:|---:|
| recipe.greedy_nearest_resastar | Y | HORIZON_REACHED | N | 368.600 | 4.385 | 37.362 |
| recipe.greedy_hungarian_resastar | Y | HORIZON_REACHED | Y | 368.600 | 3.338 | 35.434 |
| recipe.greedy_adaptive_resastar | Y | HORIZON_REACHED | Y | 368.600 | 3.317 | 34.900 |
| recipe.greedy_least_congestion_resastar | Y | HORIZON_REACHED | N | 368.600 | 3.066 | 34.285 |
| recipe.greedy_coupling_hungarian_resastar | Y | HORIZON_REACHED | Y | 368.600 | 3.726 | 35.378 |
| recipe.greedy_sjt_resastar | Y | HORIZON_REACHED | N | 368.600 | 3.248 | 35.022 |
| recipe.greedy_urgency_resastar | Y | HORIZON_REACHED | N | 368.600 | 3.433 | 35.531 |
| recipe.greedy_nearest_liveness | Y | HORIZON_REACHED | N | 368.600 | 2.033 | 35.028 |

Winner: recipe.greedy_nearest_resastar
