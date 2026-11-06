#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$root/logs"
log="$root/logs/acceptance-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$log") 2>&1
echo "FastWAM MUSA acceptance start $(date -Is)"
echo "root=$root"
python3 "$root/scripts/verify_musa.py" --probe-only
python3 "$root/scripts/verify_musa.py"
echo "This line is reachable only after the full runner is implemented and real checks pass."

