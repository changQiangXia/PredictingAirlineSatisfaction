#!/usr/bin/env python3
"""Resume-capable downloader for Kaggle kernel outputs.

The CLI re-downloads from scratch on every attempt, which fails repeatedly on a
flaky link (IncompleteRead on multi-MB files). This helper asks the API for the
per-file signed URLs and then fetches each one with HTTP Range resume + retries.

    python src/kaggle_dl_resume.py --kernel yekenot/ps-s6-e10-realmlp-pytabkit \
        --pattern 'oof_preds' --dest intel/new11/out_yekenot
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import requests

from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="owner/slug")
    ap.add_argument("--pattern", default=None, help="substring filter on file name")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--retries", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=1 << 18)
    args = ap.parse_args()

    owner, slug = args.kernel.split("/")
    api = KaggleApi()
    api.authenticate()
    req = ApiListKernelSessionOutputRequest()
    req.user_name = owner
    req.kernel_slug = slug
    with api.build_kaggle_client() as client:
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
    os.makedirs(args.dest, exist_ok=True)
    items = list(resp.files)
    print(f"[info] {len(items)} files in the kernel output")
    for it in items:
        name = os.path.basename(it.file_name) if hasattr(it, "file_name") else os.path.basename(str(it.url).split("?")[0])
        if args.pattern and args.pattern not in str(getattr(it, "file_name", name)):
            continue
        path = os.path.join(args.dest, name)
        total = int(getattr(it, "total_bytes", 0) or 0)
        for attempt in range(1, args.retries + 1):
            have = os.path.getsize(path) if os.path.exists(path) else 0
            if total and have >= total:
                print(f"[ok] {name} complete ({have} bytes)")
                break
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                r = requests.get(it.url, headers=headers, stream=True, timeout=60)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(path, mode) as fh:
                    for chunk in r.iter_content(args.chunk):
                        if chunk:
                            fh.write(chunk)
                got = os.path.getsize(path)
                print(f"[info] {name}: attempt {attempt} -> {got}/{total or '?'} bytes", flush=True)
                if not total or got >= total:
                    print(f"[ok] {name} complete ({got} bytes)")
                    break
            except Exception as e:  # noqa: BLE001
                print(f"[warn] {name}: attempt {attempt} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(3)
        else:
            print(f"[fail] {name}: gave up after {args.retries} attempts "
                  f"({os.path.getsize(path) if os.path.exists(path) else 0} bytes)")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
