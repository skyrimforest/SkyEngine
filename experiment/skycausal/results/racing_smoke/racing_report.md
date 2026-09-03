# Budgeted Racing Search Report

- stop reason: `all_terminal`
- wall ms: `10698.0`  transitions: `50`  simulated steps: `1777`  branches: `30`  final horizon: `120`

## Round-by-round eliminations

| round | horizon | tapes | survivors | eliminated |
| ---: | ---: | ---: | --- | --- |
| 0 | 20 | 2 | keep-current, recipe.greedy_adaptive_resastar, recipe.greedy_coupling_hungarian_resastar, recipe.greedy_hungarian_resastar | recipe.greedy_least_congestion_resastar, recipe.greedy_nearest_resastar, recipe.greedy_sjt_resastar, recipe.greedy_urgency_resastar |
| 1 | 60 | 4 | keep-current, recipe.greedy_adaptive_resastar, recipe.greedy_coupling_hungarian_resastar | recipe.greedy_hungarian_resastar |
| 2 | 120 | 6 | recipe.greedy_adaptive_resastar, recipe.greedy_coupling_hungarian_resastar | keep-current |

## Final ranking (mean cost, lower is better)

| rank | action | mean | std | branches | eliminated at |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `recipe.greedy_adaptive_resastar` | 73.500 | 1.049 | 6 | - |
| 2 | `recipe.greedy_coupling_hungarian_resastar` | 73.500 | 1.049 | 6 | - |
| 3 | `keep-current` | 76.500 | 1.049 | 6 | 2 |
| 4 | `recipe.greedy_hungarian_resastar` | 1120.000 | 0.000 | 4 | 1 |
| 5 | `recipe.greedy_least_congestion_resastar` | 1120.000 | 0.000 | 2 | 0 |
| 6 | `recipe.greedy_nearest_resastar` | 1120.000 | 0.000 | 2 | 0 |
| 7 | `recipe.greedy_sjt_resastar` | 1120.000 | 0.000 | 2 | 0 |
| 8 | `recipe.greedy_urgency_resastar` | 1120.000 | 0.000 | 2 | 0 |

## Maintained top branch scenes

- rank 1: `recipe.greedy_adaptive_resastar::tape01`  cost `72.000`  status `TERMINAL`  terminal makespan `72.0`
- rank 2: `recipe.greedy_coupling_hungarian_resastar::tape01`  cost `72.000`  status `TERMINAL`  terminal makespan `72.0`
- rank 3: `recipe.greedy_adaptive_resastar::tape02`  cost `73.000`  status `TERMINAL`  terminal makespan `73.0`

```text
ROOT
+-- recipe.greedy_adaptive_resastar  mean=73.5  [SURVIVOR]
|   +-- best scene recipe.greedy_adaptive_resastar::tape02 cost=73.0 status=TERMINAL
+-- recipe.greedy_coupling_hungarian_resastar  mean=73.5  [SURVIVOR]
|   +-- best scene recipe.greedy_coupling_hungarian_resastar::tape01 cost=72.0 status=TERMINAL
+-- keep-current  mean=76.5  [ELIMINATED@round2]
+-- recipe.greedy_hungarian_resastar  mean=1120.0  [ELIMINATED@round1]
+-- recipe.greedy_least_congestion_resastar  mean=1120.0  [ELIMINATED@round0]
+-- recipe.greedy_nearest_resastar  mean=1120.0  [ELIMINATED@round0]
+-- recipe.greedy_sjt_resastar  mean=1120.0  [ELIMINATED@round0]
+-- recipe.greedy_urgency_resastar  mean=1120.0  [ELIMINATED@round0]
```
