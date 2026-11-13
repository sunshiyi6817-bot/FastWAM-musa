#!/usr/bin/env python3
"""
Analyze benchmark step logs and generate performance report.

Reads per-step JSONL files from benchmark runs, computes:
- Window-level throughput (samples/s, steps/s)
- Step time statistics (mean, P50, P95)
- Memory usage (if available)
- Loss/grad_norm trends

Output: reports/performance_s5000.md
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

REPO_ROOT = Path(".")
RUNS_DIR = REPO_ROOT / "runs" / "benchmark"
REPORTS_DIR = REPO_ROOT / "reports"


def load_step_log(log_path: Path) -> list:
    """Load JSONL step log, return list of dicts."""
    entries = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def compute_window_stats(entries: list, warmup: int, measure: int,
                          micro_batch: int, num_ranks: int) -> dict:
    """
    Compute throughput from measurement window (after warmup).
    
    Window-level throughput = total_samples_in_window / window_duration
    where window_duration = timestamp[last_step] - timestamp[first_step_after_warmup]
    """
    if len(entries) < warmup + measure:
        print(f"Warning: only {len(entries)} entries, need {warmup + measure}")
        return None

    # Sort by step (in case of multi-rank interleaving)
    entries.sort(key=lambda e: (e["rank"], e["step"]))

    # Group by rank
    by_rank = defaultdict(list)
    for e in entries:
        by_rank[e["rank"]].append(e)

    # For each rank, extract measurement window
    rank_windows = {}
    for rank, rank_entries in by_rank.items():
        rank_entries.sort(key=lambda e: e["step"])
        if len(rank_entries) < warmup + measure:
            continue
        # Measurement window: steps [warmup+1, warmup+measure]
        window_entries = rank_entries[warmup:warmup + measure]
        if len(window_entries) < 2:
            continue
        t_start = window_entries[0]["timestamp"]
        t_end = window_entries[-1]["timestamp"]
        # Duration = time from first to last step in window
        # This covers (measure - 1) step intervals
        duration = t_end - t_start
        rank_windows[rank] = {
            "duration": duration,
            "steps": measure,
            "entries": window_entries,
        }

    if not rank_windows:
        return None

    # Multi-rank: use slowest rank's duration
    if num_ranks > 1:
        # All ranks should have similar duration; take max (slowest)
        window_duration = max(w["duration"] for w in rank_windows.values())
        total_samples = sum(
            len(w["entries"]) * micro_batch for w in rank_windows.values()
        )
    else:
        window_duration = list(rank_windows.values())[0]["duration"]
        total_samples = len(list(rank_windows.values())[0]["entries"]) * micro_batch

    # Throughput
    # steps/s = (measure - 1) intervals / duration (since we measure between steps)
    # But for reporting, we use measure / duration to get average step rate
    steps_per_sec = measure / window_duration if window_duration > 0 else 0
    samples_per_sec = total_samples / window_duration if window_duration > 0 else 0

    # Per-step time statistics (across all ranks, measurement window only)
    all_step_times = []
    for rank, w in rank_windows.items():
        entries = w["entries"]
        for i in range(1, len(entries)):
            dt = entries[i]["timestamp"] - entries[i-1]["timestamp"]
            all_step_times.append(dt)

    if not all_step_times:
        return None

    step_times = np.array(all_step_times)

    return {
        "window_duration_sec": window_duration,
        "total_samples": total_samples,
        "steps_per_sec": steps_per_sec,
        "samples_per_sec": samples_per_sec,
        "step_time_mean": float(np.mean(step_times)),
        "step_time_p50": float(np.percentile(step_times, 50)),
        "step_time_p95": float(np.percentile(step_times, 95)),
        "step_time_std": float(np.std(step_times)),
        "num_step_intervals": len(step_times),
    }


def analyze_experiment(exp_dir: Path, exp_name: str, exp_cfg: dict,
                        warmup: int, measure: int) -> dict:
    """Analyze all rounds for one experiment."""
    results = {
        "exp_name": exp_name,
        "config": exp_cfg,
        "rounds": [],
    }

    for round_idx in range(10):  # up to 10 rounds
        round_dir = exp_dir / f"round_{round_idx}"
        if not round_dir.exists():
            break

        step_log = round_dir / "step_log.jsonl"
        if not step_log.exists():
            print(f"Warning: {step_log} not found")
            continue

        entries = load_step_log(step_log)
        if not entries:
            print(f"Warning: {step_log} is empty")
            continue

        stats = compute_window_stats(
            entries, warmup, measure,
            exp_cfg["micro_batch"], exp_cfg["num_processes"]
        )
        if stats:
            stats["round"] = round_idx
            results["rounds"].append(stats)

    return results


def generate_report(all_results: dict, output_path: Path):
    """Generate markdown performance report."""
    lines = [
        "# FastWAM S5000 Performance Benchmark Report",
        "",
        f"**Generated**: {Path.ctime(output_path.parent / 'dummy')}",
        "",
        "## Configuration",
        "",
        "- **Task**: libero_uncond_2cam224_1e-4",
        "- **Mixed precision**: bf16",
        "- **DeepSpeed ZeRO**: stage 1",
        "- **compile_training_denoise**: false",
        "- **mot_checkpoint_mixed_attn**: false",
        "- **Data**: full 4-dataset LIBERO (libero_spatial, libero_object, libero_goal, libero_10)",
        "- **Measurement**: 50 warmup steps + 200 measure steps, 3 rounds per config",
        "",
        "## Experiment Matrix",
        "",
        "| Config | micro_batch | grad_accum | DP | global_batch |",
        "|--------|-------------|------------|----|--------------|",
        "| 1gpu   | 1           | 1          | 1  | 1            |",
        "| 8gpu   | 1           | 1          | 8  | 8            |",
        "",
        "## Results",
        "",
    ]

    for exp_name, exp_data in all_results.items():
        cfg = exp_data["config"]
        lines.append(f"### {exp_name.upper()}")
        lines.append("")
        lines.append(f"- **num_processes**: {cfg['num_processes']}")
        lines.append(f"- **micro_batch_per_gpu**: {cfg['micro_batch']}")
        lines.append(f"- **gradient_accumulation_steps**: {cfg['grad_accum']}")
        lines.append(f"- **global_batch_size**: {cfg['global_batch']}")
        lines.append("")

        if not exp_data["rounds"]:
            lines.append("**No valid measurement data.**")
            lines.append("")
            continue

        # Aggregate across rounds
        throughputs = [r["samples_per_sec"] for r in exp_data["rounds"]]
        step_rates = [r["steps_per_sec"] for r in exp_data["rounds"]]
        step_times = [r["step_time_mean"] for r in exp_data["rounds"]]

        lines.append("#### Throughput (measurement window, after 50-step warmup)")
        lines.append("")
        lines.append(f"- **Global samples/s**: {mean(throughputs):.2f} ± {np.std(throughputs):.2f}")
        lines.append(f"- **Optimizer steps/s**: {mean(step_rates):.3f} ± {np.std(step_rates):.3f}")
        lines.append(f"- **Mean step time**: {mean(step_times):.3f}s ± {np.std(step_times):.3f}s")
        lines.append("")

        # Per-round breakdown
        lines.append("#### Per-Round Breakdown")
        lines.append("")
        lines.append("| Round | Duration (s) | Samples/s | Steps/s | Step Time (s) | P50 (s) | P95 (s) |")
        lines.append("|-------|--------------|-----------|---------|---------------|---------|---------|")
        for r in exp_data["rounds"]:
            lines.append(
                f"| {r['round']} | {r['window_duration_sec']:.1f} | "
                f"{r['samples_per_sec']:.2f} | {r['steps_per_sec']:.3f} | "
                f"{r['step_time_mean']:.3f} | {r['step_time_p50']:.3f} | {r['step_time_p95']:.3f} |"
            )
        lines.append("")

        # Scaling efficiency (if both configs present)
        if exp_name == "8gpu" and "1gpu" in all_results and all_results["1gpu"]["rounds"]:
            single_throughput = mean([r["samples_per_sec"] for r in all_results["1gpu"]["rounds"]])
            multi_throughput = mean(throughputs)
            efficiency = multi_throughput / (8 * single_throughput) if single_throughput > 0 else 0
            lines.append("#### Scaling Efficiency")
            lines.append("")
            lines.append(f"- **1-card throughput**: {single_throughput:.2f} samples/s")
            lines.append(f"- **8-card throughput**: {multi_throughput:.2f} samples/s")
            lines.append(f"- **Scaling efficiency**: {efficiency:.1%}")
            lines.append(f"  - Formula: 8-card throughput / (8 × 1-card throughput)")
            lines.append(f"  - This measures weak scaling: global batch grows with card count")
            lines.append("")

    lines.append("## H20 Comparison")
    lines.append("")
    lines.append("**Status**: Pending")
    lines.append("")
    lines.append("H20 baseline results not yet available. Once obtained, comparison table will be added here.")
    lines.append("")
    lines.append("| Config | S5000 samples/s | H20 samples/s | Speedup (H20/S5000) |")
    lines.append("|--------|-----------------|---------------|---------------------|")
    lines.append("| 1gpu   | TBD             | TBD           | TBD                 |")
    lines.append("| 8gpu   | TBD             | TBD           | TBD                 |")
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- **Step definition**: One optimizer update (after gradient accumulation)")
    lines.append("- **Timing method**: Per-step `time.perf_counter()` in trainer loop, window-level aggregation")
    lines.append("- **Multi-rank sync**: For 8-card, window duration = max(rank durations) to account for slowest rank")
    lines.append("- **Sample definition**: One forward pass of micro_batch samples per GPU")
    lines.append("- **No CUDA Graph VAE**: MUSA adaptation uses eager VAE encoding (CUDA Graph not supported)")
    lines.append("")

    report_text = "\n".join(lines)
    output_path.write_text(report_text)
    print(f"Report written: {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default=str(RUNS_DIR))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measure", type=int, default=200)
    parser.add_argument("--output", type=str,
                        default=str(REPORTS_DIR / "performance_s5000.md"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.exists():
        print(f"Error: {runs_dir} not found")
        sys.exit(1)

    # Experiment configs (must match run_benchmark.py)
    exp_configs = {
        "1gpu": {
            "num_processes": 1,
            "micro_batch": 1,
            "grad_accum": 1,
            "global_batch": 1,
        },
        "8gpu": {
            "num_processes": 8,
            "micro_batch": 1,
            "grad_accum": 1,
            "global_batch": 8,
        },
    }

    all_results = {}
    for exp_name, exp_cfg in exp_configs.items():
        exp_dir = runs_dir / exp_name
        if not exp_dir.exists():
            print(f"Warning: {exp_dir} not found, skipping")
            continue
        results = analyze_experiment(exp_dir, exp_name, exp_cfg,
                                      args.warmup, args.measure)
        all_results[exp_name] = results

    if not all_results:
        print("No experiment data found")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    generate_report(all_results, output_path)


if __name__ == "__main__":
    main()
