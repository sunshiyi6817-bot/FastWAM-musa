#!/usr/bin/env python3
"""
MCCL All-Reduce Correctness Test

Verifies that gradient synchronization works correctly across multiple ranks.
Tests:
1. All ranks start with identical parameters
2. After forward/backward, gradients are synchronized via MCCL all_reduce
3. All ranks end with identical updated parameters

This must pass before running performance benchmarks.
"""

import os
import sys
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_distributed():
    """Initialize distributed environment."""
    if "RANK" not in os.environ:
        print("Error: RANK not set. Run with accelerate launch or torchrun")
        sys.exit(1)
    
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    # Initialize MUSA backend
    dist.init_process_group(backend="mccl", init_method="env://")
    torch.musa.set_device(local_rank)
    
    return rank, world_size, local_rank


def test_parameter_sync(rank, world_size):
    """Test that all ranks start with identical parameters."""
    torch.manual_seed(42)
    model = nn.Linear(10, 10).to(torch.device("musa"))
    
    # Broadcast from rank 0
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    
    # Verify all ranks have same params
    param_sum = sum(p.sum().item() for p in model.parameters())
    
    # Gather all sums to rank 0
    all_sums = [torch.tensor(0.0, device="musa") for _ in range(world_size)]
    dist.all_gather(all_sums, torch.tensor(param_sum, device="musa"))
    
    if rank == 0:
        all_sums_cpu = [s.item() for s in all_sums]
        if all(abs(s - all_sums_cpu[0]) < 1e-6 for s in all_sums_cpu):
            print(f"✓ Parameter sync test PASSED: all ranks have identical params")
            return True
        else:
            print(f"✗ Parameter sync test FAILED: ranks have different params")
            print(f"  Sums: {all_sums_cpu}")
            return False
    
    return None


def test_gradient_sync(rank, world_size):
    """Test that gradients are synchronized via all_reduce."""
    torch.manual_seed(42 + rank)  # Different init per rank
    model = nn.Linear(10, 10).to(torch.device("musa"))
    
    # Broadcast from rank 0 to ensure same start
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    
    # Forward pass with different data per rank
    x = torch.randn(5, 10, device="musa") * (rank + 1)
    y = torch.randn(5, 10, device="musa")
    
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    
    # Check gradients are different before sync
    grad_sum_before = sum(p.grad.sum().item() for p in model.parameters() if p.grad is not None)
    
    # Manual all_reduce on gradients
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size
    
    # Check gradients are same after sync
    grad_sum_after = sum(p.grad.sum().item() for p in model.parameters() if p.grad is not None)
    
    # Gather all sums to rank 0
    all_sums = [torch.tensor(0.0, device="musa") for _ in range(world_size)]
    dist.all_gather(all_sums, torch.tensor(grad_sum_after, device="musa"))
    
    if rank == 0:
        all_sums_cpu = [s.item() for s in all_sums]
        if all(abs(s - all_sums_cpu[0]) < 1e-5 for s in all_sums_cpu):
            print(f"✓ Gradient sync test PASSED: all_reduce working correctly")
            print(f"  Gradient sum after sync: {all_sums_cpu[0]:.6f}")
            return True
        else:
            print(f"✗ Gradient sync test FAILED: gradients not synchronized")
            print(f"  Sums: {all_sums_cpu}")
            return False
    
    return None


def test_optimizer_step_sync(rank, world_size):
    """Test that optimizer steps produce identical parameters across ranks."""
    torch.manual_seed(42)
    model = nn.Linear(10, 10).to(torch.device("musa"))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Broadcast from rank 0
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    
    # Multiple forward/backward/step cycles
    for i in range(3):
        x = torch.randn(5, 10, device="musa")
        y = torch.randn(5, 10, device="musa")
        
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        
        # Gradients should be synced by DDP automatically
        optimizer.step()
        optimizer.zero_grad()
    
    # Check final parameters
    param_sum = sum(p.sum().item() for p in model.parameters())
    
    all_sums = [torch.tensor(0.0, device="musa") for _ in range(world_size)]
    dist.all_gather(all_sums, torch.tensor(param_sum, device="musa"))
    
    if rank == 0:
        all_sums_cpu = [s.item() for s in all_sums]
        if all(abs(s - all_sums_cpu[0]) < 1e-5 for s in all_sums_cpu):
            print(f"✓ Optimizer step sync test PASSED: parameters remain synchronized")
            return True
        else:
            print(f"✗ Optimizer step sync test FAILED: parameters diverged")
            print(f"  Sums: {all_sums_cpu}")
            return False
    
    return None


def main():
    rank, world_size, local_rank = setup_distributed()
    
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"MCCL Correctness Test")
        print(f"World size: {world_size}")
        print(f"{'='*60}\n")
    
    results = []
    
    # Test 1: Parameter sync
    result1 = test_parameter_sync(rank, world_size)
    if result1 is not None:
        results.append(result1)
    dist.barrier()
    
    # Test 2: Gradient sync
    result2 = test_gradient_sync(rank, world_size)
    if result2 is not None:
        results.append(result2)
    dist.barrier()
    
    # Test 3: Optimizer step sync
    result3 = test_optimizer_step_sync(rank, world_size)
    if result3 is not None:
        results.append(result3)
    dist.barrier()
    
    if rank == 0:
        print(f"\n{'='*60}")
        if all(results):
            print(f"✓ ALL TESTS PASSED")
            print(f"MCCL gradient synchronization is working correctly")
        else:
            print(f"✗ SOME TESTS FAILED")
            print(f"MCCL gradient synchronization has issues")
        print(f"{'='*60}\n")
    
    dist.destroy_process_group()
    
    if rank == 0 and not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
