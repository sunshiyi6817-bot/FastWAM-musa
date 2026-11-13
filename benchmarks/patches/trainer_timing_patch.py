"""
Minimal timing instrumentation for fastwam/trainer.py.

This patch adds per-step timing to the Wan22Trainer.train() method.
When BENCHMARK_STEP_LOG env var is set to a file path, each optimizer
step writes one JSON line with:
  - step: optimizer step number
  - timestamp: time.perf_counter() at step completion
  - loss: global averaged loss
  - grad_norm: global averaged gradient norm
  - lr: learning rate after scheduler step
  - rank: process rank

The patch is designed to be replicated identically on H20/CUDA.
It adds ~5 lines of code inside the sync_gradients block.

Application:
  1. Open upstream/src/fastwam/trainer.py
  2. Find the line: self.global_step += 1  (inside if self.accelerator.sync_gradients:)
  3. Add the timing code immediately after the scheduler.step() and zero_grad block
  4. The code writes to BENCHMARK_STEP_LOG path if env var is set

No cross-rank barriers are added per step to avoid perturbing throughput.
Window-level synchronization is handled by the launcher script.
"""

# === BEGIN TIMING PATCH ===
# Insert after: self.optimizer.zero_grad(set_to_none=True)
#               self.global_step += 1
#
# import json as _json, os as _os
# _bench_path = _os.environ.get("BENCHMARK_STEP_LOG")
# if _bench_path:
#     _bench_entry = {
#         "step": self.global_step,
#         "timestamp": time.perf_counter(),
#         "loss": global_loss,
#         "grad_norm": global_grad_norm,
#         "lr": current_lr,
#         "rank": self.accelerator.process_index,
#     }
#     with open(_bench_path, "a") as _f:
#         _f.write(_json.dumps(_bench_entry) + "\n")
# === END TIMING PATCH ===
