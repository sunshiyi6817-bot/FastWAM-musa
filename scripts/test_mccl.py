import os, torch, torch_musa
local_rank = int(os.environ.get('LOCAL_RANK', 0))
torch.musa.set_device(local_rank)
torch.distributed.init_process_group(backend='mccl')
rank = torch.distributed.get_rank()
ws = torch.distributed.get_world_size()
print(f'[rank {rank}/{ws}] testing all_reduce', flush=True)
t = torch.tensor([float(rank+1)], device=f'musa:{local_rank}')
try:
    torch.distributed.all_reduce(t)
    print(f'[rank {rank}] all_reduce result={t.item()}', flush=True)
except Exception as e:
    print(f'[rank {rank}] all_reduce FAIL: {e}', flush=True)
torch.distributed.destroy_process_group()
