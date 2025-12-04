"""
Example: Running Algorithm Benchmarks on Job Shop + MAPF Joint Task

This script demonstrates how to use the benchmark framework to evaluate different
algorithms (solvers/coordinators) on various problem scales and generate comparison reports.
"""

import sys
from pathlib import Path

# Add project root to path if needed
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sky_executor.grid_factory.factory.Benchmark import (
    BenchmarkManager,
    AlgorithmConfig,
    ScenarioBuilder,
    ProblemScale,
    MetricsAnalyzer,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator


# ============================================================================
# STEP 1: Define Algorithms to Evaluate
# ============================================================================

def make_baseline_coordinator():
    """Create a baseline (greedy/random) coordinator."""
    return Coordinator()  # Assuming Coordinator has a default greedy strategy


def make_rule_based_coordinator():
    """Create a rule-based coordinator (e.g., priority-based)."""
    # TODO: You can create a specialized version that uses specific rules
    return Coordinator()


# Define algorithm configurations
algorithms = [
    AlgorithmConfig(
        name="Greedy (Baseline)",
        solver_factory=make_baseline_coordinator,
        description="Simple greedy coordinator (FIFO scheduling + nearest AGV assignment)",
    ),
    AlgorithmConfig(
        name="Priority-based",
        solver_factory=make_rule_based_coordinator,
        description="Rule-based with machine/job priority heuristics",
    ),
    # TODO: Add your trained models here:
    # AlgorithmConfig(
    #     name="L2D (JSSP Tower)",
    #     solver_factory=lambda: L2DJobSolver(...),
    #     description="Deep RL solver for job scheduling (L2D)",
    # ),
    # AlgorithmConfig(
    #     name="MAPF-GPT (Route Tower)",
    #     solver_factory=lambda: MapfGPTRouteSolver(...),
    #     description="GPT-based path planning for MAPF",
    # ),
]


# ============================================================================
# STEP 2: Define Problem Scenarios
# ============================================================================

# Option A: Use predefined scales
scales = [
    ProblemScale.TINY,    # 2 machines, 2 jobs, 2 AGVs
    ProblemScale.SMALL,   # 4 machines, 3 jobs, 6 AGVs
    ProblemScale.MEDIUM,  # 8 machines, 6 jobs, 8 AGVs
]
seeds = [42, 123]  # Multiple seeds for robustness

scenarios = ScenarioBuilder.create_suite(scales, seeds)

# Option B: Create custom scenarios
# from sky_executor.grid_factory.factory.Benchmark import BenchmarkScenario
# custom_scenario = BenchmarkScenario(
#     name="custom_scenario",
#     grid_size=20,
#     num_machines=10,
#     num_jobs=8,
#     num_agvs=6,
#     max_episode_steps=500,
# )
# scenarios.append(custom_scenario)


# ============================================================================
# STEP 3: Run Benchmark
# ============================================================================

def main():
    """Run the complete benchmark."""
    print("\n" + "="*80)
    print("  JOB SHOP + MAPF ALGORITHM EVALUATION BENCHMARK")
    print("="*80)

    # Create benchmark manager
    results_dir = PROJECT_ROOT / "benchmark_results"
    manager = BenchmarkManager(
        env_factory=lambda: GridFactoryEnv(),  # Define your env factory here
        results_dir=str(results_dir),
    )

    print(f"\nAlgorithms to evaluate: {len(algorithms)}")
    for algo in algorithms:
        print(f"  - {algo.name}: {algo.description}")

    print(f"\nScenarios: {len(scenarios)}")
    print(f"  Scales: {[s.scale_name for s in scales]}")
    print(f"  Seeds: {seeds}")

    # Run benchmark
    print(f"\nTotal runs: {len(algorithms)} × {len(scenarios)} = {len(algorithms) * len(scenarios)}")
    print("\nStarting benchmark...\n")

    results_by_algo = manager.run_benchmark(
        algorithms,
        scenarios,
        export_format="both",  # Save as CSV and JSON
    )

    # ========================================================================
    # STEP 4: Analyze Results
    # ========================================================================

    print("\n" + "="*80)
    print("  ANALYSIS")
    print("="*80)

    analyzer = MetricsAnalyzer(manager.all_results)
    analyzer.print_summary()

    # Print detailed summary
    summary = analyzer.summary_by_algorithm()
    print("\n" + "="*80)
    print("  DETAILED STATISTICS")
    print("="*80)
    for algo_name in sorted(summary.keys()):
        stats = summary[algo_name]
        print(f"\n{algo_name}:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.3f}")
            else:
                print(f"  {key}: {value}")

    # Save detailed report
    report_path = results_dir / "benchmark_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(analyzer.comparison_table())
    print(f"\n✓ Report saved to: {report_path}")

    # Final summary
    print("\n" + "="*80)
    print(f"✓ Benchmark completed! Results saved to: {results_dir}")
    print("="*80 + "\n")

    return manager, analyzer


if __name__ == "__main__":
    # Quick check: import required modules
    try:
        from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv

        print("✓ Environment module imported successfully")
    except Exception as e:
        print(f"✗ Failed to import GridFactoryEnv: {e}")
        print("\nMake sure your environment is properly configured.")
        sys.exit(1)

    # Run benchmark
    try:
        manager, analyzer = main()
    except Exception as e:
        print(f"\n✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
