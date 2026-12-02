#!/usr/bin/env python3
"""Submit a competition file, rewriting the signed-upload host when unreachable.

Kaggle returns a resumable-upload URL on www.googleapis.com. On some sandboxed
networks that host times out while a sibling host serving the same object store
(storage.googleapis.com) answers fine — the agentic-kaggle-skill documents the
diagnostic and the fix: rewrite the host, keep the signed path/query intact.

    python src/kaggle_submit_fixhost.py --competition playground-series-s6e10 \
        --file submissions/candidate_X.csv --message "..."
"""
from __future__ import annotations

import argparse
import os
import sys

from kaggle.api.kaggle_api_extended import (
    ApiCreateSubmissionRequest,
    ApiStartSubmissionUploadRequest,
    KaggleApi,
    ResumableUploadResult,
)

HOST_FALLBACKS = ["storage.googleapis.com", "www.googleapis.com", "upload.kaggle.com"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--message", default="")
    args = ap.parse_args()

    if not os.path.exists(args.file):
        raise SystemExit(f"file missing: {args.file}")

    api = KaggleApi()
    api.authenticate()
    req = ApiStartSubmissionUploadRequest()
    req.competition_name = args.competition
    req.file_name = os.path.basename(args.file)
    req.content_length = os.path.getsize(args.file)
    req.last_modified_epoch_seconds = int(os.path.getmtime(args.file))

    with api.build_kaggle_client() as kaggle:
        resp = kaggle.competitions.competition_api_client.start_submission_upload(req)
        orig = resp.create_url
        head, sep, tail = orig.partition("://")
        host_rest = tail.split("/", 1)[1] if "/" in tail else ""
        orig_host = tail.split("/", 1)[0]
        print(f"[info] signed upload host = {orig_host}")

        status = None
        for host in HOST_FALLBACKS:
            url = f"{head}{sep}{host}/{host_rest}"
            print(f"[info] trying upload via {host} ...", flush=True)
            try:
                status = api.upload_complete(args.file, url, quiet=False)
            except Exception as exc:  # network errors etc.
                print(f"[warn] upload via {host} raised {type(exc).__name__}: {exc}")
                status = None
            if status == ResumableUploadResult.COMPLETE:
                print(f"[info] upload complete via {host}")
                break
            print(f"[warn] upload via {host} -> {status}")

        if status != ResumableUploadResult.COMPLETE:
            print("[error] all upload hosts failed")
            return 1

        submit = ApiCreateSubmissionRequest()
        submit.competition_name = args.competition
        submit.blob_file_tokens = resp.token
        if args.message:
            submit.submission_description = args.message
        out = kaggle.competitions.competition_api_client.create_submission(submit)
        print(f"[result] submission accepted: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
