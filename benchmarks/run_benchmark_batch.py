#!/usr/bin/env python3
import argparse, json, os, subprocess, time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(".")
UPSTREAM = REPO_ROOT / "upstream"
BENCHMARK_ROOT = REPO_ROOT / "benchmarks"

TASK = "libero_uncond_2cam224_1e-4"
MIXED_PRECISION = "bf16"
WARMUP_STEPS = 50
MEASURE_STEPS = 200
NUM_ROUNDS = 3
SEED = 42
NUM_WORKERS = 8

def generate_accelerate_config(num_processes: int) -> Path:
    config_dir = BENCHMARK_ROOT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"accelerate_{num_processes}gpu_ze1.yaml"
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
num_processes: {num_processes}
rdzv_backend: static
same_network: true
use_cpu: false
"""
    config_path.write_text(content)
    return config_path

def build_train_command(num_processes: int, batch_size: int, round_idx: int, total_steps: int, run_dir: Path):
    acc_config = generate_accelerate_config(num_processes)
    step_log = run_dir / f"step_log_round{round_idx}.jsonl"
    env_overrides = {"BENCHMARK_STEP_LOG": str(step_log), "OMP_NUM_THREADS": "8"}
    cmd = ["accelerate", "launch", "--config_file", str(acc_config), "--num_processes", str(num_processes), "--num_machines", "1", "--mixed_precision", MIXED_PRECISION, str(UPSTREAM / "scripts" / "train.py"), f"task={TASK}", f"batch_size={batch_size}", "gradient_accumulation_steps=1", f"max_steps={total_steps}", "save_every=0", "eval_every=0", "log_every=1", f"num_workers={NUM_WORKERS}", f"seed={SEED + round_idx}", "model.compile_training_denoise=false", "model.mot_checkpoint_mixed_attn=false", "resume=null", "data=libero_2cam_local"]
    return cmd, env_overrides

def run_one_round(num_processes: int, batch_size: int, round_idx: int, total_steps: int, run_dir: Path, log_file: Path):
    cmd, env_overrides = build_train_command(num_processes, batch_size, round_idx, total_steps, run_dir)
    env = os.environ.copy()
    env.update(env_overrides)
    separator = "=" * 60
    print(f"\n{separator}")
    print(f"[{num_processes}gpu batch={batch_size}] Round {round_idx}: {total_steps} steps")
    print(f"  cmd: {chr(32).join(cmd)}")
    print(f"  step_log: {env_overrides[chr(66)+chr(69)+chr(78)+chr(67)+chr(72)+chr(77)+chr(65)+chr(82)+chr(75)+chr(95)+chr(83)+chr(84)+chr(69)+chr(80)+chr(95)+chr(76)+chr(79)+chr(71)]}")
    print(f"  stdout/stderr: {log_file}")
    print(separator)
    start_time = time.time()
    with open(log_file, "w") as lf:
        lf.write(f"# Benchmark run: {num_processes}gpu batch={batch_size} round={round_idx}\n")
        lf.write(f"# Started: {datetime.now().isoformat()}\n")
        lf.write(f"# Command: {chr(32).join(cmd)}\n")
        lf.write(f"# Env: BENCHMARK_STEP_LOG={env_overrides[chr(66)+chr(69)+chr(78)+chr(67)+chr(72)+chr(77)+chr(65)+chr(82)+chr(75)+chr(95)+chr(83)+chr(84)+chr(69)+chr(80)+chr(95)+chr(76)+chr(79)+chr(71)]}\n")
        lf.write(f"# {separator}\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=lf, env=env, cwd=str(REPO_ROOT))
    elapsed = time.time() - start_time
    return {"num_processes": num_processes, "batch_size": batch_size, "round": round_idx, "total_steps": total_steps, "exit_code": proc.returncode, "elapsed_sec": elapsed, "step_log": env_overrides["BENCHMARK_STEP_LOG"], "log_file": str(log_file), "command": " ".join(cmd), "timestamp": datetime.now().isoformat()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--measure", type=int, default=MEASURE_STEPS)
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "runs" / "benchmark_batch"))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    exp_dir = output_dir / f"{args.num_processes}gpu_batch{args.batch_size}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"benchmark_start": datetime.now().isoformat(), "num_processes": args.num_processes, "batch_size": args.batch_size, "config": {"task": TASK, "mixed_precision": MIXED_PRECISION, "seed_base": SEED, "num_workers_per_rank": NUM_WORKERS, "warmup_steps": args.warmup, "measure_steps": args.measure, "num_rounds": args.rounds, "zero_stage": 1, "compile_training_denoise": False, "mot_checkpoint_mixed_attn": False}, "rounds": []}
    for r in range(args.rounds):
        round_dir = exp_dir / f"round_{r}"
        round_dir.mkdir(exist_ok=True)
        total = args.warmup + args.measure
        result = run_one_round(args.num_processes, args.batch_size, round_idx=r, total_steps=total, run_dir=round_dir, log_file=round_dir / "train.log")
        manifest["rounds"].append(result)
        if result["exit_code"] != 0:
            print(f"[ERROR] Round {r} failed (exit={result[chr(101)+chr(120)+chr(105)+chr(116)+chr(95)+chr(99)+chr(111)+chr(100)+chr(101)]})")
    manifest["benchmark_end"] = datetime.now().isoformat()
    manifest_path = exp_dir / "benchmark_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written: {manifest_path}")

if __name__ == "__main__":
    main()
