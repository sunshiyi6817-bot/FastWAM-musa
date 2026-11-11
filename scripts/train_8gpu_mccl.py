#!/usr/bin/env python3
import os, sys, json, time
os.environ.setdefault('DIFFSYNTH_MODEL_BASE_PATH', './checkpoints/models')
os.environ.setdefault('DIFFSYNTH_DOWNLOAD_SOURCE', 'modelscope')
os.chdir('.')
import torch, torch_musa
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import default_collate
from pathlib import Path
def move(x, device):
    if isinstance(x, torch.Tensor): return x.to(device)
    if isinstance(x, dict): return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, list): return [move(v, device) for v in x]
    if isinstance(x, tuple): return tuple(move(v, device) for v in x)
    return x
def main():
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    root = '.'
    ckpt = f'{root}/checkpoints/fastwam_release/libero_uncond_2cam224.pt'
    norm_stats = f'{root}/runs/dataset_stats.json'
    max_steps = int(os.environ.get('MAX_STEPS', '120'))
    warmup_steps = int(os.environ.get('WARMUP_STEPS', '20'))
    device = torch.device(f'musa:{local_rank}')
    torch.musa.set_device(device)
    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='mccl', rank=rank, world_size=world_size)
    print(f'[rank {rank}/{world_size}] dist init done (mccl)', flush=True)
    with initialize_config_dir(version_base='1.3', config_dir=f'{root}/upstream/configs'):
        cfg = compose(config_name='sim_libero', overrides=['task=libero_uncond_2cam224_1e-4', 'data=libero_2cam', 'model=fastwam', 'EVALUATION.device=musa', 'model.load_text_encoder=true', 'model.skip_dit_load_from_pretrain=true', 'model.redirect_common_files=false', 'model.compile_training_denoise=false'])
    wanted_dirs = [f'{root}/data/lerobot_v30/{n}' for n in ['libero_spatial_no_noops_lerobot', 'libero_object_no_noops_lerobot', 'libero_goal_no_noops_lerobot', 'libero_10_no_noops_lerobot']]
    cfg.data.train.dataset_dirs = [p for p in wanted_dirs if Path(p).is_dir()]
    cfg.data.train.use_text_embed_cache = False
    cfg_dict = OmegaConf.to_container(cfg.data.train, resolve=True)
    cfg_dict['pretrained_norm_stats'] = norm_stats
    cfg.data.train = OmegaConf.create(cfg_dict)
    print(f'[rank {rank}] init dataset', flush=True)
    ds = instantiate(cfg.data.train)
    print(f'[rank {rank}] dataset_len={len(ds)}', flush=True)
    indices_per_rank = len(ds) // world_size
    start_idx = rank * indices_per_rank
    end_idx = start_idx + indices_per_rank if rank < world_size - 1 else len(ds)
    print(f'[rank {rank}] data range: [{start_idx}, {end_idx})', flush=True)
    print(f'[rank {rank}] loading model', flush=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=str(device))
    model.load_checkpoint(ckpt)
    for p in model.vae.parameters(): p.requires_grad = False
    for p in model.text_encoder.parameters(): p.requires_grad = False
    model.vae.eval()
    model.text_encoder.eval()
    if hasattr(model, 'video_expert'):
        for p in model.video_expert.parameters(): p.requires_grad = False
        model.video_expert.eval()
    trainable_params = list(model.dit.parameters())
    proprio_encoder = getattr(model, 'proprio_encoder', None)
    if proprio_encoder is not None:
        trainable_params.extend(list(proprio_encoder.parameters()))
    trainable_params = [p for p in trainable_params if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f'[rank {rank}] trainable_params={n_trainable}', flush=True)
    if False:  # skip broadcast: each rank loads same checkpoint
        for p in trainable_params:
            torch.distributed.broadcast(p.data, src=0)
        print(f'[rank {rank}] initial weights synced from rank 0 via MCCL', flush=True)
    param_snap = trainable_params[0].detach().clone()
    model.train()
    opt = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-2)
    torch.musa.synchronize()
    torch.musa.reset_peak_memory_stats(device)
    timings = []
    log_records = []
    log_path = f'{root}/logs/dist_8gpu_mccl_rank{rank}.jsonl'
    global_batch = world_size
    total_steps = warmup_steps + max_steps
    for step in range(1, total_steps + 1):
        idx = start_idx + ((step - 1) % (end_idx - start_idx))
        batch = move(default_collate([ds[idx]]), device)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, parts = model.training_loss(batch)
        loss.backward()
        if world_size > 1:  # skip broadcast: each rank loads same checkpoint
            for p in trainable_params:
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad.data, op=torch.distributed.ReduceOp.SUM)
                    p.grad.data /= world_size
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        opt.step()
        torch.musa.synchronize()
        t1 = time.perf_counter()
        dt = t1 - t0
        rec = {'step': step, 'rank': rank, 'loss': float(loss.item()), 'grad_norm': gn, 'time_s': round(dt, 4), 'parts': {k: float(v) for k, v in parts.items()}}
        log_records.append(rec)
        if step > warmup_steps:
            timings.append(dt)
        if step % 10 == 0 or step == 1 or step == warmup_steps or step == total_steps:
            phase = 'warmup' if step <= warmup_steps else 'bench'
            print(f'[rank {rank}] ' + json.dumps({**rec, 'phase': phase}), flush=True)
    peak_mem = torch.musa.max_memory_allocated(device) / (1024**3)
    param_delta = float((trainable_params[0].detach().cpu() - param_snap.cpu()).abs().max().item())
    import numpy as np
    bench_timings = np.array(timings) if timings else np.array([0.0])
    result = {'benchmark': '8gpu_distributed_mccl', 'rank': rank, 'world_size': world_size, 'warmup_steps': warmup_steps, 'bench_steps': max_steps, 'mean_step_s': round(float(bench_timings.mean()), 4), 'p50_step_s': round(float(np.percentile(bench_timings, 50)), 4), 'p95_step_s': round(float(np.percentile(bench_timings, 95)), 4), 'peak_mem_gib': round(peak_mem, 2), 'global_batch_size': global_batch, 'global_samples_per_sec': round(global_batch / float(bench_timings.mean()), 4), 'total_trainable_params': n_trainable, 'param_delta': round(param_delta, 8), 'final_loss': float(loss.item())}
    print(f'[rank {rank}] ' + json.dumps(result), flush=True)
    with open(log_path, 'w') as f:
        for rec in log_records:
            f.write(json.dumps(rec) + '\n')
    print(f'[rank {rank}] raw_log={log_path}', flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    print(f'[rank {rank}] DONE', flush=True)
if __name__ == '__main__':
    main()
