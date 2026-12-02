#!/usr/bin/env python3
"""Submit one local Kaggle file using the known storage sibling-host workaround."""

from __future__ import annotations

import argparse
import os
import time
from urllib.parse import urlparse, urlunparse

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from kaggle import KaggleApi
from kaggle.api.kaggle_api_extended import ApiCreateSubmissionRequest, ApiStartSubmissionUploadRequest

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--message", required=True)
    args = ap.parse_args()

    path = C.ROOT / args.file
    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    sub = pd.read_csv(path)
    assert list(sub.columns) == list(sample.columns)
    assert len(sub) == len(sample) == 299844
    assert sub[C.ID].is_unique and sub[C.ID].equals(sample[C.ID])
    assert sub[C.TARGET].notna().all()
    assert sub[C.TARGET].between(0, 1).all()

    competition = "playground-series-s6e10"
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kaggle:
        req = ApiStartSubmissionUploadRequest()
        req.competition_name = competition
        req.file_name = path.name
        req.content_length = os.path.getsize(path)
        req.last_modified_epoch_seconds = int(os.path.getmtime(path))
        init = kaggle.competitions.competition_api_client.start_submission_upload(req)
        parsed = urlparse(init.create_url)
        if parsed.hostname == "www.googleapis.com":
            upload_url = urlunparse(
                (parsed.scheme, "storage.googleapis.com", parsed.path, parsed.params, parsed.query, parsed.fragment)
            )
        elif parsed.hostname == "storage.googleapis.com":
            upload_url = init.create_url
        else:
            raise RuntimeError(f"unexpected upload host: {parsed.hostname}")

        session = requests.Session()
        retry = Retry(total=3, connect=2, read=2, status=2, backoff_factor=1,
                      status_forcelist=[500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with path.open("rb") as fh:
            response = session.put(
                upload_url,
                data=fh,
                timeout=(15, 300),
                headers={"Content-Type": "application/octet-stream"},
            )
        if response.status_code not in (200, 201):
            raise RuntimeError(f"upload failed: HTTP {response.status_code}")

        submit = ApiCreateSubmissionRequest()
        submit.competition_name = competition
        submit.blob_file_tokens = init.token
        submit.submission_description = args.message
        result = kaggle.competitions.competition_api_client.create_submission(submit)
        print(result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
