import os, sys, json, time, subprocess
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "./checkpoints/models")
os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
os.chdir(".")

def main():
    root = "."
    nproc = int(os.environ.get("NPROC", "8"))
    resume_checkpoint = os.environ.get("RESUME_CHECKPOINT", "./runs/bench_8gpu_v21/2026-11-10_18-01-22/checkpoints/state/step_001000")
    
    accel_cfg = f"{root}/upstream/scripts/accelerate_configs/accelerate_zero2_ds.yaml"
    
    run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = f"{root}/runs/resume_test/{run_id}"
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
        "batch_size=1",
        "gradient_accumulation_steps=1",
        "max_steps=1020",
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
        f"resume={resume_checkpoint}",
    ]
    
    env = os.environ.copy()
    env["DIFFSYNTH_MODEL_BASE_PATH"] = f"{root}/checkpoints/models"
    env["DIFFSYNTH_DOWNLOAD_SOURCE"] = "modelscope"
    env["PYTHONPATH"] = f"{root}/upstream/src:" + env.get("PYTHONPATH", "")
    
    print(json.dumps({"cmd": " ".join(cmd), "nproc": nproc, "output_dir": output_dir,
                       "log_file": log_file, "resume": resume_checkpoint}), flush=True)
    
    with open(log_file, "w") as f:
        proc = subprocess.run(cmd, env=env, cwd=root, stdout=f, stderr=subprocess.STDOUT)
    
    print(json.dumps({"exit_code": proc.returncode, "output_dir": output_dir, "log_file": log_file}), flush=True)

if __name__ == "__main__":
    main()
