#!/usr/bin/env python3
"""Parallel-range downloader for Kaggle artifacts.

The Kaggle CLI (and plain wget/curl) frequently truncates large artifacts from
this network, and `wget -c` silently corrupts files when the redirect target
ignores Range and restarts from zero. This resolves the 302 to the object-store
URL, asks for the size, then pulls N byte ranges concurrently and concatenates.

Usage:
  python3 src/kaggle_par_dl.py <kind> <owner/slug[/file]> <out_path>
    kind = kernel  -> /api/v1/kernels/output/download/<owner>/<slug>/<file>
    kind = dataset -> /api/v1/datasets/download/<owner>/<slug>
"""

from __future__ import annotations

import concurrent.futures as cf
import subprocess
import sys
import urllib.request
from pathlib import Path

N = 8
TOKEN = Path("/root/.kaggle/access_token").read_text().strip()


def resolve(kind: str, spec: str) -> tuple[str, int]:
    base = ("https://www.kaggle.com/api/v1/kernels/output/download/" if kind == "kernel"
            else "https://www.kaggle.com/api/v1/datasets/download/")
    url = base + spec
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        # urllib follows the redirect automatically; grab the final URL + size
        final, size = r.geturl(), int(r.headers.get("Content-Length") or 0)
    if not size:
        raise SystemExit("could not determine content length")
    return final, size


def fetch(url: str, start: int, end: int, path: str) -> str:
    cmd = ["curl", "-sS", "-r", f"{start}-{end}", "-o", path, url]
    subprocess.run(cmd, check=True)
    return path


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 1
    kind, spec, out = sys.argv[1], sys.argv[2], sys.argv[3]
    url, size = resolve(kind, spec)
    print(f"[info] size = {size/1048576:.1f} MB -> downloading with {N} ranges")
    chunk = (size + N - 1) // N
    parts = []
    with cf.ThreadPoolExecutor(max_workers=N) as ex:
        futs = []
        for i in range(N):
            s = i * chunk
            e = min(s + chunk - 1, size - 1)
            p = f"{out}.part{i}"
            parts.append(p)
            futs.append(ex.submit(fetch, url, s, e, p))
        for f in cf.as_completed(futs):
            f.result()
    with open(out, "wb") as w:
        for p in parts:
            w.write(Path(p).read_bytes())
    got = Path(out).stat().st_size
    print(f"[done] {out}  {got} bytes  ({'OK' if got == size else 'SIZE MISMATCH'})")
    return 0 if got == size else 1


if __name__ == "__main__":
    raise SystemExit(main())
