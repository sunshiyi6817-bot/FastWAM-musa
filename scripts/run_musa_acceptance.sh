#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$root/logs"
log="$root/logs/acceptance-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$log") 2>&1
echo "FastWAM MUSA acceptance start $(date -Is)"
echo "root=$root"
python3 "$root/scripts/verify_musa.py" --probe-only
ckpt="$root/checkpoints/fastwam_release/libero_uncond_2cam224.pt"
if [[ ! -f "$ckpt" ]]; then
  echo "FAIL: official FastWAM checkpoint not present: $ckpt" >&2
  exit 3
fi
exec python3 "$root/upstream/scripts/musa_acceptance.py" --root "$root" --checkpoint "$ckpt" --steps 20

