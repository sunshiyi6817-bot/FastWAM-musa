#!/usr/bin/env python3
"""Fail-closed real-data MUSA acceptance: inference, 20 updates, reload."""
from __future__ import annotations
import argparse, gc, json, os
from pathlib import Path
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import default_collate

def finite(x):
    if isinstance(x, torch.Tensor): return bool(torch.isfinite(x).all().item())
    if isinstance(x, dict): return all(finite(v) for v in x.values())
    if isinstance(x, (list, tuple)): return all(finite(v) for v in x)
    return True

def move(x, device):
    if isinstance(x, torch.Tensor): return x.to(device)
    if isinstance(x, dict): return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, list): return [move(v, device) for v in x]
    if isinstance(x, tuple): return tuple(move(v, device) for v in x)
    return x

def make_cfg(root):
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "upstream" / "configs")):
        return compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4", "data=libero_2cam",
            "model=fastwam", "EVALUATION.device=musa",
            "model.load_text_encoder=true", "model.skip_dit_load_from_pretrain=true",
            "model.redirect_common_files=false", "model.compile_training_denoise=false",
        ])

def params(model):
    out = list(model.dit.parameters())
    if getattr(model, "proprio_encoder", None) is not None: out += list(model.proprio_encoder.parameters())
    return [p for p in out if p.requires_grad]

def infer(model, batch):
    video, action = batch["video"], batch["action"]
    proprio = batch.get("proprio")
    if isinstance(proprio, torch.Tensor) and proprio.ndim == 3:
        proprio = proprio[:, 0, :]
    kw = {"prompt": batch.get("prompt"), "input_image": video[:, :, 0],
          "action_horizon": int(action.shape[1]), "proprio": proprio,
          "num_inference_steps": 2, "seed": 0, "rand_device": "cpu",
          "compile_action_infer": False}
    if kw["prompt"] is None:
        kw["context"], kw["context_mask"] = batch["context"], batch["context_mask"]
    with torch.no_grad(): out = model.infer_action(**kw)
    return out["action"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args()
    if not hasattr(torch, "musa") or not torch.musa.is_available(): raise SystemExit("FAIL: torch.musa unavailable")
    if a.steps < 20: raise SystemExit("FAIL: steps must be >=20")
    a.checkpoint = a.checkpoint.resolve()
    if not a.checkpoint.is_file(): raise SystemExit(f"FAIL: checkpoint missing: {a.checkpoint}")
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(a.root / "checkpoints" / "models"))
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", "modelscope")
    os.chdir(a.root)
    (a.root / "runs").mkdir(parents=True, exist_ok=True)
    cfg = make_cfg(a.root)
    wanted_dirs = [str(a.root / "data" / "lerobot_v30" / n) for n in [
        "libero_spatial_no_noops_lerobot", "libero_object_no_noops_lerobot",
        "libero_goal_no_noops_lerobot", "libero_10_no_noops_lerobot"]]
    cfg.data.train.dataset_dirs = [p for p in wanted_dirs if Path(p).is_dir()]
    if not cfg.data.train.dataset_dirs: raise SystemExit("FAIL: no extracted real LIBERO dataset directory")
    cfg.data.train.use_text_embed_cache = False
    device = torch.device("musa")
    print(json.dumps({"torch": torch.__version__, "musa_count": torch.musa.device_count(), "device": str(device)}), flush=True)
    print("MODEL_LOAD_START", flush=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(str(a.checkpoint)); model.eval(); print("MODEL_LOAD_OK", flush=True)
    ds = instantiate(cfg.data.train); batch = move(default_collate([ds[0]]), device)
    if not finite(batch): raise SystemExit("FAIL: real batch has NaN/Inf")
    pred = infer(model, batch)
    if not finite(pred): raise SystemExit("FAIL: real inference has NaN/Inf")
    print(json.dumps({"INFERENCE_OK": True, "action_shape": list(pred.shape)}), flush=True)
    model.train(); ps = params(model)
    if not ps: raise SystemExit("FAIL: no trainable parameters")
    before = ps[0].detach().float().cpu().clone(); opt = torch.optim.AdamW(ps, lr=1e-5)
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True); loss, parts = model.training_loss(batch)
        if not torch.isfinite(loss): raise SystemExit(f"FAIL: loss nonfinite at step {step}")
        loss.backward(); gs = [p.grad for p in ps if p.grad is not None]
        if not gs or not all(torch.isfinite(g).all().item() for g in gs): raise SystemExit(f"FAIL: gradient nonfinite at step {step}")
        gn = float(torch.nn.utils.clip_grad_norm_(ps, 1.0).item())
        if not torch.isfinite(torch.tensor(gn)): raise SystemExit(f"FAIL: grad norm nonfinite at step {step}")
        opt.step(); print(json.dumps({"step": step, "loss": float(loss.item()), "grad_norm": gn, "parts": parts}), flush=True)
    delta = float((ps[0].detach().float().cpu() - before).abs().max().item())
    if delta <= 0: raise SystemExit("FAIL: checked parameter did not update")
    ckpt = a.output or (a.root / "runs" / "musa_acceptance" / "checkpoint_step20.pt"); ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(str(ckpt), optimizer=opt, step=a.steps)
    print(json.dumps({"TRAIN_OK": True, "steps": a.steps, "max_param_delta": delta, "checkpoint": str(ckpt)}), flush=True)
    del model, opt, ds, batch; gc.collect(); torch.musa.empty_cache()
    model2 = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device)); model2.load_checkpoint(str(ckpt)); model2.eval()
    batch2 = move(default_collate([instantiate(cfg.data.train)[0]]), device); pred2 = infer(model2, batch2)
    if not finite(pred2): raise SystemExit("FAIL: reloaded inference has NaN/Inf")
    print(json.dumps({"CHECKPOINT_RELOAD_OK": True, "reloaded_action_shape": list(pred2.shape)}), flush=True)

if __name__ == "__main__": main()
