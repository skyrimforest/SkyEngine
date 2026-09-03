# Structured State Representation V2: P0 State Inventory

## Scope

```text
Source population:              Phase 7.6B development roots
Roots inspected:                180 / 180
Confirmation root payloads:     NOT READ
Confirmation outcomes:          NOT READ
Shared root manifest index:      READ FOR SPLIT FILTER ONLY
Simulator transitions:          0
StructuredStateExporter built:  NO
```

The actual Phase 7.6B R0 input was a static aggregate vector derived from `FormalWorkload + FormalTopology`. It was not the dynamic monitoring `StateFeatureVector`.

## Population Facts

```text
Timeline counts:                {'0': 180}
All machines idle:              True
All operations pending:         True
All transfer sets empty:        True
All AGVs taskless:              True
All current paths absent:       True
```

These initialization roots can audit static operation-machine structure, configured job metadata, map topology, initial AGV layout, and initial solver runtime. They cannot identify running path conflicts, following relations, transfer interactions, or temporal aliasing.

## Source Consistency Finding

```text
Roots with config/runtime job metadata mismatch: 180
Configured/runtime processing matrix matches:    180 / 180
Job field mismatch counts:                        {'release': 368, 'due': 660, 'priority': 660}
```

Configured release/due/priority values are retained in `config.jobs.job_list`, while the frozen execution-layer `Job/Operation` objects contain defaults. P1 must reconcile this source contract before exporting production metadata.

## Field Mapping

| Domain | Raw field pattern | Phase 7.6B R0 use | V2 destination | Input status | Future? |
|---|---|---|---|---|---|
| global | `env_snapshot.env_timeline` | not_used | global_context.timestamp_sim | candidate_input | NO |
| production | `config.jobs.job_list[].{job_id,arrival_time,due_time,priority,name}` | aggregated release/due/priority distributions | production_graph.job_context | candidate_input | NO |
| production | `pogema_env.jobs[].{job_id,release,due,priority,request_id,name}` | not_used | source_consistency_validation; production_graph.job_context only after propagation is fixed | blocked_source_contract | NO |
| production | `pogema_env.jobs[].completion_time` | not_used | production_graph.job_context | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{job_id,op_id}` | counts only | production_graph.operation_node.identity | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].machine_options` | compatibility aggregates | production_graph.operation_machine_edges | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].machine_options_with_time` | processing/load/compatibility aggregates | production_graph.operation_machine_edges.processing_time | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{release,due,priority,request_id}` | not_used; R0 reads FormalWorkload job metadata | source_consistency_validation; operation metadata only after propagation is fixed | blocked_source_contract | NO |
| production | `pogema_env.jobs[].ops[].status` | not_used | production_graph.operation_node.status | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{assigned_machine,assigned_robot,assigned_node}` | not_used | production_graph.assignment_edges | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{proc_time,nominal_proc_time,sampled_proc_time}` | baseline option durations only | production_graph.operation_node.duration_state | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].processing_time_config` | not_used | production_graph.operation_node.known_uncertainty | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].processing_time_distribution` | not_used | production_graph.operation_node.known_uncertainty | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{created_at,arrive_machine_at,start_process_at,finish_process_at}` | not_used | production_graph.operation_node.temporal_state | candidate_input | NO |
| production | `pogema_env.jobs[].ops[].{wait_for_machine_time,remaining_proc_time,accumulated_process_time,preemption_count}` | not_used | production_graph.operation_node.execution_state | candidate_input | NO |
| production | `derived jobs[].ops[i] -> jobs[].ops[i+1]` | DAG depth/width/density aggregates | production_graph.precedence_edges | candidate_input | NO |
| machine | `pogema_env.machines[].{id,location}` | count and topology-distance aggregates | production_graph.machine_node | candidate_input | NO |
| machine | `pogema_env.machines[].{status,repair_remaining,down_reason}` | not_used | production_graph.machine_node.availability | candidate_input | NO |
| machine | `pogema_env.machines[].current_op` | not_used | production_graph.current_assignment_edge | candidate_input | NO |
| machine | `pogema_env.machines[].input_queue[]` | not_used | production_graph.machine_queue_edges | candidate_input | NO |
| machine | `pogema_env.machines[].{suspended_ops,urgent_reservations}` | not_used | production_graph.machine_node.control_state | candidate_input | NO |
| machine | `pogema_env.machines[].{total_work_time,processed_ops_count,history_ops}` | not_used | temporal_context.machine_history | candidate_input | NO |
| machine | `pogema_env.machine_process_time[machine_id]` | not_used | production_graph.machine_node.remaining_busy_time | candidate_input | NO |
| transport | `pogema_env.{pending_transfers,buffered_tasks,transfers_to_assign,active_transfers}[]` | estimated demand aggregate from static workload only | transport_graph.transfer_task_nodes | candidate_input | NO |
| transport | `RoutingTask.{task_id,job_id,op_id}` | not_used | transport_graph.task_operation_edges | candidate_input | NO |
| transport | `RoutingTask.{source,destination,candidate_machines,current_goal}` | static source-destination distance aggregates only | transport_graph.task_machine_edges | candidate_input | NO |
| transport | `RoutingTask.{ready_time,priority,request_id}` | not_used | transport_graph.transfer_task_node | candidate_input | NO |
| transport | `RoutingTask.{create_time,assign_time,pickup_time,finish_time}` | not_used | transport_graph.transfer_task_node.temporal_state | candidate_input | NO |
| transport | `RoutingTask.{assigned_from,assigned_agent_id,pickup_at,is_loaded}` | not_used | transport_graph.task_agv_edges | candidate_input | NO |
| agv_mapf | `pogema_env.grid_state.positions_xy[]` | not_used | agv_nodes.current_vertex | candidate_input | NO |
| agv_mapf | `pogema_env.grid_state.finishes_xy[]` | not_used | agv_nodes.observation_goal_vertex | candidate_input | NO |
| agv_mapf | `pogema_env.grid_state.{is_active,was_on_goal}` | not_used | agv_nodes.activity_state | candidate_input | NO |
| agv_mapf | `pogema_env.{agv_current_task,agv_finished_tasks}` | not_used | transport_graph.task_agv_edges | candidate_input | NO |
| agv_mapf | `pogema_env.{agv_status,agv_repair_remaining,agv_down_reason}` | not_used | agv_nodes.availability | candidate_input | NO |
| agv_mapf | `pogema_env.agv_stats[agent_id].{dist,loaded,empty,idle}` | not_used | temporal_context.agv_history | candidate_input | NO |
| map | `pogema_env.grid_state.obstacles` | static topology aggregates | map_graph.adjacency_and_current_blocks | candidate_input | NO |
| map | `config.topology.{gridWidth,gridHeight,zones,machines,waypoints}` | topology and transport aggregates | map_graph.static_cache | candidate_input | NO |
| map | `derived map vertex degree/cut_vertex/dead_end/corridor_id` | density/corridor/betweenness aggregates only | map_graph.vertex_features | candidate_input | NO |
| mapf_runtime | `runtime_snapshot.mapf_state...{_paths,_assigned_goals,_active_mask,_expected_positions}` | not_used | agv_nodes.current_plan_context | candidate_input | NO |
| mapf_runtime | `derived deterministic shortest paths(current_position,current_goal,current_map)` | not_used | agv_nodes.reference_path_tokens | candidate_input | NO |
| mapf_runtime | `derived conflict/following edges from current reference paths` | not_used | mapf_interaction_graph.edges | candidate_input | NO |
| control | `runtime_snapshot.{recipe_id,recipe_hash}` | not_used | control_context.current_solver | candidate_input | NO |
| control | `runtime_snapshot.fjsp_state.solver_state.{initialized,fixed_plan,transfer_requests,time_stamp,task_idx,plan_revision_ledger}` | not_used | control_context.fjsp_runtime | candidate_input | NO |
| control | `runtime_snapshot.mapf_state...{query_count,failure_count,plan_count,last_plan_length,_steps_since_replan}` | not_used | control_context.mapf_runtime | candidate_input | NO |
| control | `runtime_snapshot.mapf_state...{fallback_count,planning_failure_count,no_path_count,last_no_path_agents}` | not_used | control_context.failure_state | candidate_input | NO |
| history | `env_snapshot.metrics_hub.{step,prev_positions,history,ideal_makespan}` | not_used | temporal_context.metrics_history | candidate_input | NO |
| history | `env_snapshot.animation_history` | not_used | temporal_context.positions_if_semantically_validated | candidate_input | NO |
| events | `pogema_env.{last_events,event_metrics,active_exception_obstacles}` | not_used | global_context.current_event_state | candidate_input | NO |
| infrastructure | `env_snapshot.{python_random_state,numpy_random_state}` | not_used | none | forbidden_infrastructure | NO |
| infrastructure | `pogema_env.grid_state.{grid_rng_state,random_generator_states,action_sampler_rng_state}` | not_used | none | forbidden_infrastructure | NO |
| telemetry | `runtime telemetry {query_time_seconds,solver_runtime_ms_total,wall_time,perf_counter}` | not_used | cost_telemetry_only | forbidden_telemetry | NO |
| future_label | `ExogenousTape.{exception_events,processing_times}` | forbidden | label_evaluation_only | forbidden_future | YES |
| future_label | `action_outcomes[].{evaluation_cost,terminal_status,simulated_steps}` | label_side_only | label_side_only | forbidden_future | YES |
| future_label | `{expected_q_action,oracle_headroom,practical_optimal_set}` | label_side_only | label_side_only | forbidden_future | YES |

## Boundary

Future Tapes, future processing/failure realizations, branch outcomes, Q values, oracle labels, terminal results, RNG state, and wall-clock telemetry are not V2 model inputs.
