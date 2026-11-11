import os, sys, json, time, subprocess
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "./checkpoints/models")
os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
os.chdir(".")

def main():
    root = "."
    nproc = int(os.environ.get("NPROC", "8"))
    max_steps = int(os.environ.get("MAX_STEPS", "20"))
    batch_size = int(os.environ.get("BATCH_SIZE", "2"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "1"))
    accel_cfg = f"{root}/upstream/scripts/accelerate_configs/accelerate_zero2_ds.yaml"
    run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = f"{root}/runs/bench_8gpu_v21/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    log_file = f"{output_dir}/training.log"
    cmd = [
        "accelerate", "launch",
        "--config_file", accel_cfg,
        "--num_processes", str(nproc),
        f"{root}/upstream/scripts/train.py",
        f"output_dir={output_dir}",
        "task=libero_uncond_2cam224_1e-4",
        "data=libero_2cam_partial",
        "model=fastwam",
        f"batch_size={batch_size}",
        f"gradient_accumulation_steps={grad_accum}",
        f"max_steps={max_steps}",
        "num_epochs=1",
        "mixed_precision=bf16",
        "learning_rate=1e-4",
        "weight_decay=1e-2",
        "lr_scheduler_type=cosine",
        "max_grad_norm=1.0",
        "log_every=1",
        "save_every=500",
        "eval_every=0",
        "num_workers=2",
        "model.load_text_encoder=true",
        "model.skip_dit_load_from_pretrain=true",
        "model.redirect_common_files=false",
        "model.compile_training_denoise=false",
        "wandb.enabled=false",
    ]
    env = os.environ.copy()
    env["DIFFSYNTH_MODEL_BASE_PATH"] = f"{root}/checkpoints/models"
    env["DIFFSYNTH_DOWNLOAD_SOURCE"] = "modelscope"
    env["PYTHONPATH"] = f"{root}/upstream/src:" + env.get("PYTHONPATH", "")
    print(json.dumps({"cmd": " ".join(cmd), "nproc": nproc, "batch_size": batch_size,
                       "grad_accum": grad_accum, "max_steps": max_steps, "output_dir": output_dir,
                       "log_file": log_file}), flush=True)
    with open(log_file, "w") as f:
        proc = subprocess.run(cmd, env=env, cwd=root, stdout=f, stderr=subprocess.STDOUT)
    print(json.dumps({"exit_code": proc.returncode, "output_dir": output_dir, "log_file": log_file}), flush=True)

if __name__ == "__main__":
    main()
