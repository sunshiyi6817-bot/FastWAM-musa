#!/usr/bin/env python3
"""
FastWAM S5000 Benchmark Runner
实验矩阵：
- 单卡：batch=1, grad_accum=1, DP=1, global_batch=1
- 八卡：batch=1, grad_accum=1, DP=8, global_batch=8

每轮：50 步预热 + 200 步测量，重复 3 轮
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(".")
UPSTREAM = REPO_ROOT / "upstream"
BENCHMARK_ROOT = REPO_ROOT / "benchmarks"

# 固定配置
TASK = "libero_uncond_2cam224_1e-4"
MIXED_PRECISION = "bf16"
WARMUP_STEPS = 50
MEASURE_STEPS = 200
SMOKE_STEPS = 10
NUM_ROUNDS = 3
SEED = 42
NUM_WORKERS = 8

EXPERIMENTS = {
    "1gpu": {
        "num_processes": 1,
        "micro_batch": 1,
        "grad_accum": 1,
        "global_batch": 1,
        "dp": 1,
    },
    "8gpu": {
        "num_processes": 8,
        "micro_batch": 1,
        "grad_accum": 1,
        "global_batch": 8,
        "dp": 8,
    },
}


def generate_accelerate_config(exp_name: str, exp_cfg: dict) -> Path:
    """生成 accelerate 配置（ZeRO-1）"""
    config_dir = BENCHMARK_ROOT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"accelerate_{exp_name}_ze1.yaml"

    content = f"""compute_environment: LOCAL_MACHINE
debug: false
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_config_file: ./upstream/scripts/ds_configs/ds_zero1_config.json
  zero3_init_flag: false
mixed_precision: null
machine_rank: 0
main_training_function: main
num_machines: 1
num_processes: {exp_cfg['num_processes']}
rdzv_backend: static
same_network: true
use_cpu: false
"""
    config_path.write_text(content)
    return config_path


def build_train_command(exp_name: str, exp_cfg: dict, round_idx: int,
                         total_steps: int, run_dir: Path) -> tuple:
    """构建训练命令"""
    acc_config = generate_accelerate_config(exp_name, exp_cfg)
    step_log = run_dir / f"step_log_round{round_idx}.jsonl"

    env_overrides = {
        "BENCHMARK_STEP_LOG": str(step_log),
        "OMP_NUM_THREADS": "8",
    }

    cmd = ["accelerate", "launch",
           "--config_file", str(acc_config),
           "--num_processes", str(exp_cfg["num_processes"]),
           "--num_machines", "1",
           "--mixed_precision", MIXED_PRECISION,
           str(UPSTREAM / "scripts" / "train.py"),
           f"task={TASK}",
           f"batch_size={exp_cfg['micro_batch']}",
           f"gradient_accumulation_steps={exp_cfg['grad_accum']}",
           f"max_steps={total_steps}",
           f"save_every=0",
           f"eval_every=0",
           f"log_every=1",
           f"num_workers={NUM_WORKERS}",
           f"seed={SEED + round_idx}",
           "model.compile_training_denoise=false",
           "model.mot_checkpoint_mixed_attn=false",
           "resume=null",
           "data=libero_2cam_local",
           ]

    return cmd, env_overrides


def run_one_round(exp_name: str, exp_cfg: dict, round_idx: int,
                   total_steps: int, run_dir: Path, log_file: Path) -> dict:
    """执行一轮训练"""
    cmd, env_overrides = build_train_command(exp_name, exp_cfg, round_idx,
                                               total_steps, run_dir)

    env = os.environ.copy()
    env.update(env_overrides)

    print(f"\n{'='*60}")
    print(f"[{exp_name}] Round {round_idx}: {total_steps} steps")
    print(f"  cmd: {' '.join(cmd)}")
    print(f"  step_log: {env_overrides['BENCHMARK_STEP_LOG']}")
    print(f"  stdout/stderr: {log_file}")
    print(f"{'='*60}")

    start_time = time.time()
    with open(log_file, "w") as lf:
        lf.write(f"# Benchmark run: {exp_name} round={round_idx}\n")
        lf.write(f"# Started: {datetime.now().isoformat()}\n")
        lf.write(f"# Command: {' '.join(cmd)}\n")
        lf.write(f"# Env: BENCHMARK_STEP_LOG={env_overrides['BENCHMARK_STEP_LOG']}\n")
        lf.write(f"# {'='*60}\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=lf, env=env, cwd=str(REPO_ROOT))
    elapsed = time.time() - start_time

    return {
        "exp": exp_name,
        "round": round_idx,
        "total_steps": total_steps,
        "exit_code": proc.returncode,
        "elapsed_sec": elapsed,
        "step_log": env_overrides["BENCHMARK_STEP_LOG"],
        "log_file": str(log_file),
        "command": " ".join(cmd),
        "timestamp": datetime.now().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description="FastWAM S5000 Benchmark")
    parser.add_argument("--experiments", nargs="+", default=["1gpu", "8gpu"],
                        choices=["1gpu", "8gpu"])
    parser.add_argument("--skip-smoke", action="store_true",
                        help="Skip 10-step smoke test")
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--measure", type=int, default=MEASURE_STEPS)
    parser.add_argument("--output-dir", type=str,
                        default=str(REPO_ROOT / "runs" / "benchmark"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "benchmark_start": datetime.now().isoformat(),
        "experiments": {},
        "config": {
            "task": TASK,
            "mixed_precision": MIXED_PRECISION,
            "seed_base": SEED,
            "num_workers_per_rank": NUM_WORKERS,
            "warmup_steps": args.warmup,
            "measure_steps": args.measure,
            "num_rounds": args.rounds,
            "zero_stage": 1,
            "compile_training_denoise": False,
            "mot_checkpoint_mixed_attn": False,
        },
    }

    for exp_name in args.experiments:
        exp_cfg = EXPERIMENTS[exp_name]
        exp_dir = output_dir / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        manifest["experiments"][exp_name] = {
            "config": exp_cfg,
            "rounds": [],
        }

        # Smoke test
        if not args.skip_smoke:
            smoke_dir = exp_dir / "smoke"
            smoke_dir.mkdir(exist_ok=True)
            smoke_result = run_one_round(
                exp_name, exp_cfg, round_idx=-1,
                total_steps=SMOKE_STEPS,
                run_dir=smoke_dir,
                log_file=smoke_dir / "smoke.log",
            )
            manifest["experiments"][exp_name]["smoke"] = smoke_result
            if smoke_result["exit_code"] != 0:
                print(f"[ERROR] {exp_name} smoke test failed (exit={smoke_result['exit_code']})")
                print(f"  Check: {smoke_result['log_file']}")

        # Measurement rounds
        for r in range(args.rounds):
            round_dir = exp_dir / f"round_{r}"
            round_dir.mkdir(exist_ok=True)
            total = args.warmup + args.measure
            result = run_one_round(
                exp_name, exp_cfg, round_idx=r,
                total_steps=total,
                run_dir=round_dir,
                log_file=round_dir / "train.log",
            )
            manifest["experiments"][exp_name]["rounds"].append(result)
            if result["exit_code"] != 0:
                print(f"[ERROR] {exp_name} round {r} failed (exit={result['exit_code']})")

    manifest["benchmark_end"] = datetime.now().isoformat()

    manifest_path = output_dir / "benchmark_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written: {manifest_path}")


if __name__ == "__main__":
    main()
