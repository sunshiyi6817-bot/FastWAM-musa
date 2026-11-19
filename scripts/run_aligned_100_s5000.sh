#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="."
CONTAINER="${FASTWAM_CONTAINER:-fastwam_8gpu_test}"
RUN_ID="${FASTWAM_RUN_ID:-s5000_aligned_b8_gbs64_100_$(date -u +%Y%m%dT%H%M%S)}"
RUN_DIR="$ROOT/logs/$RUN_ID"
DOCS_DIR="$ROOT/docs"
DOC_PATH="$DOCS_DIR/FASTWAM_S5000_100STEP_REPRODUCTION_${RUN_ID}.md"
PORT="${FASTWAM_PORT:-29529}"

if [[ -e "$RUN_DIR" ]]; then
  echo "ERROR: run directory already exists: $RUN_DIR" >&2
  exit 2
fi
mkdir -p "$RUN_DIR" "$DOCS_DIR"
exec > >(tee "$RUN_DIR/launcher.log") 2>&1

started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[run] id=$RUN_ID"
echo "[run] started_at=$started_at"
echo "[run] container=$CONTAINER"
echo "[run] output_dir=$RUN_DIR"

if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" != "true" ]]; then
  echo "ERROR: container is not running: $CONTAINER" >&2
  exit 3
fi

if docker exec "$CONTAINER" bash -lc "pgrep -af '[u]pstream/scripts/train.py'"; then
  echo "ERROR: another FastWAM training process is already running in $CONTAINER" >&2
  exit 4
fi

docker exec "$CONTAINER" bash -lc '
set -Eeuo pipefail
cd .
for p in \
  upstream/scripts/train.py \
  benchmarks/configs/accelerate_8gpu_ze1.yaml \
  checkpoints/models/Wan-AI/Wan2.2-TI2V-5B/config.json \
  checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  runs/dataset_stats.json \
  data/text_embeds_cache/libero \
  data/lerobot_v30/libero_spatial_no_noops_lerobot \
  data/lerobot_v30/libero_object_no_noops_lerobot \
  data/lerobot_v30/libero_goal_no_noops_lerobot \
  data/lerobot_v30/libero_10_no_noops_lerobot; do
  test -e "$p" || { echo "missing required path: $p" >&2; exit 10; }
done
python - <<"PY"
import sys
import torch
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.startswith("2.9.0"), torch.__version__
assert hasattr(torch, "musa") and torch.musa.is_available()
assert torch.musa.device_count() == 8, torch.musa.device_count()
print("python=", sys.version.replace("\\n", " "))
print("torch=", torch.__version__)
print("torch_musa=", getattr(torch.musa, "__version__", "available"))
print("musa_device_count=", torch.musa.device_count())
PY
' > "$RUN_DIR/preflight.txt"

docker inspect "$CONTAINER" --format 'container={{.Name}} image={{.Config.Image}} image_id={{.Image}}' > "$RUN_DIR/container.txt"
docker exec "$CONTAINER" bash -lc 'cd . && { sha256sum checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt runs/dataset_stats.json; python -m py_compile upstream/src/fastwam/benchmark_window.py upstream/src/fastwam/trainer.py; }' > "$RUN_DIR/artifact_checks.txt"

cat > "$RUN_DIR/command.sh" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
docker exec -e FASTWAM_PHASE=formal "$CONTAINER" bash -lc 'set -Eeuo pipefail
cd .
export PYTHONPATH=./upstream/src
export DIFFSYNTH_MODEL_BASE_PATH=./checkpoints/models
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
accelerate launch \\
  --config_file benchmarks/configs/accelerate_8gpu_ze1.yaml \\
  --num_processes 8 \\
  --num_machines 1 \\
  --main_process_port $PORT \\
  --mixed_precision bf16 \\
  upstream/scripts/train.py \\
  hydra/job_logging=disabled hydra/hydra_logging=disabled \\
  task=libero_uncond_2cam224_1e-4 \\
  batch_size=8 \\
  gradient_accumulation_steps=1 \\
  mixed_precision=bf16 \\
  max_steps=100 \\
  save_every=0 \\
  eval_every=0 \\
  log_every=1 \\
  num_workers=8 \\
  seed=42 \\
  model.compile_training_denoise=false \\
  model.mot_checkpoint_mixed_attn=false \\
  resume=null \\
  model.action_dit_pretrained_path=checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \\
  data=libero_2cam_local \\
  data.train.dataset_dirs=[./data/lerobot_v30/libero_spatial_no_noops_lerobot,./data/lerobot_v30/libero_object_no_noops_lerobot,./data/lerobot_v30/libero_goal_no_noops_lerobot,./data/lerobot_v30/libero_10_no_noops_lerobot] \\
  data.train.text_embedding_cache_dir=./data/text_embeds_cache/libero \\
  +data.train.pretrained_norm_stats=./runs/dataset_stats.json \\
  +data.train.video_backend=pyav \\
  output_dir=$RUN_DIR'
EOF
chmod +x "$RUN_DIR/command.sh"

set +e
bash "$RUN_DIR/command.sh"
status=$?
set -e
finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf '{"exit_code":%d,"status":"%s","started_at":"%s","finished_at":"%s","run_dir":"%s"}\n' "$status" "$([[ $status -eq 0 ]] && echo complete || echo failed)" "$started_at" "$finished_at" "$RUN_DIR" > "$RUN_DIR/status.json"

if [[ "$status" -eq 0 ]]; then
  docker exec "$CONTAINER" bash -lc "test -f '$RUN_DIR/result.json' && python - '$RUN_DIR/result.json' <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
assert p.get('valid') is True
assert p.get('phase') == 'formal'
assert p.get('warmup') == 10
assert p.get('steps') == 90
assert p.get('samples') == 5760
assert len(p.get('ranks', [])) == 8
assert p.get('window_s', 0) > 0
print(json.dumps(p, indent=2))
PY" > "$RUN_DIR/validation.txt" || status=11
fi

if [[ "$status" -eq 0 ]]; then
  docker exec "$CONTAINER" python - "$RUN_DIR/result.json" "$RUN_DIR" "$DOC_PATH" "$RUN_DIR/command.sh" <<'PY'
import json, pathlib, sys
result_path, run_dir, doc_path, command_path = sys.argv[1:]
r = json.loads(pathlib.Path(result_path).read_text())
run = pathlib.Path(run_dir)
text = f'''# FastWAM S5000 100 步性能测试复现指南

## 1. 测试结论

本次运行已通过 formal 验收：`valid=true`，共 100 个 optimizer step，前 10 步预热，正式计时窗口为第 11–100 步，共 90 步、5760 samples、8 个 rank。

- 运行目录：`{run}`
- 训练日志：`{run}/launcher.log`
- 结果摘要：`{run}/result.json`
- 计时明细：`{run}/window.rank0.json` 至 `window.rank7.json`
- 逐步记录：`{run}/steps.rank0.json` 至 `steps.rank7.json`
- 配置命令：`{command_path}`
- 环境自检：`{run}/preflight.txt`
- 容器信息：`{run}/container.txt`
- 权重与源码校验：`{run}/artifact_checks.txt`

| 指标 | S5000 MUSA |
|---|---:|
| formal measured steps | {r['steps']} |
| measured samples | {r['samples']} |
| timing window | {r['window_s']:.6f} s |
| throughput | {r['samples_per_s']:.6f} samples/s |
| step time | {r['s_per_optimizer_step']:.6f} s/step |

## 2. 与 H20 测试对齐的固定参数

- Python 3.12
- PyTorch 2.9.0 系列，MUSA 后端
- 8 卡，单卡 micro-batch=8
- gradient accumulation=1，GBS=64
- BF16
- DeepSpeed ZeRO-1，无 offload
- `max_steps=100`，`log_every=1`，`save_every=0`，`eval_every=0`
- `seed=42`，`num_workers=8`
- `compile_training_denoise=false`
- `mot_checkpoint_mixed_attn=false`
- 训练数据为四个 LIBERO no-noops 数据集，`pyav` 视频解码
- 不恢复 checkpoint，不保存训练 checkpoint

## 3. 计时边界

计时模块在第 10 步结束后执行分布式 barrier 和 MUSA synchronize，然后从第 11 步 batch 开始使用单调时钟连续计时；第 100 步 optimizer update 后执行 MUSA synchronize 并停止计时。窗口包含 batch 等待/H2D、前向、反向、通信和 optimizer update，不额外插入逐步 barrier。验收条件为 8 个 rank 均有记录，90 步、5760 samples，且结果 `valid=true`。

## 4. 复现命令

在 S5000 宿主机执行：

```bash
bash {command_path}
```

复现前需将命令中的 `output_dir` 改成新的空目录，并确认容器 `fastwam_8gpu_test` 正在运行。脚本启动前会检查 Python/PyTorch/MUSA、8 卡、模型文件、数据目录、统计文件和计时源码；任一检查失败会退出，不会产生“看似完成”的结果。

## 5. 交付文件

本目录中的 `result.json`、`status.json`、`window.rank*.json`、`steps.rank*.json`、`launcher.log`、`preflight.txt`、`container.txt`、`artifact_checks.txt` 和 `command.sh` 应整体保留，作为本次测试的原始证据。
'''
for p in [pathlib.Path(doc_path), run / 'FASTWAM_S5000_100STEP_REPRODUCTION.md']:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
PY
fi

if [[ "$status" -ne 0 ]]; then
  echo "ERROR: FastWAM S5000 run failed with exit_code=$status" >&2
  exit "$status"
fi

echo "[run] completed_at=$finished_at"
echo "[run] result=$RUN_DIR/result.json"
echo "[run] guide=$DOC_PATH"