#!/usr/bin/env python3
"""Fail-closed MUSA probe and acceptance entrypoint.

This intentionally does not create random data or substitute CPU execution.
"""
from __future__ import annotations
import argparse, importlib.util, os, sys

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-only', action='store_true')
    args = ap.parse_args()
    if importlib.util.find_spec('torch') is None:
        print('FAIL: torch is not installed in this runtime', file=sys.stderr); return 2
    import torch
    musa = getattr(torch, 'musa', None)
    if musa is None or not hasattr(musa, 'is_available') or not musa.is_available():
        print('FAIL: torch.musa is unavailable; refusing CPU fallback', file=sys.stderr); return 2
    print('torch=', torch.__version__)
    print('musa_available=', musa.is_available(), 'device_count=', musa.device_count())
    if args.probe_only: return 0
    root = os.environ.get('FASTWAM_ROOT', os.getcwd())
    required = [os.path.join(root, 'checkpoints/fastwam_release/libero_uncond_2cam224.pt')]
    missing = [p for p in required if not os.path.isfile(p)]
    if missing:
        print('FAIL: required official checkpoint missing:', *missing, sep='\n', file=sys.stderr); return 3
    print('FAIL: full FastWAM acceptance runner is not enabled until upstream source and dataset are present', file=sys.stderr)
    return 4

if __name__ == '__main__': raise SystemExit(main())
