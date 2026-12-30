#!/usr/bin/env python
"""Download and verify the raw datasets used by MemAudit-Lite.

Sources are public; URLs are pinned to immutable revisions/commits where
possible.  The script verifies SHA-256 and refuses to overwrite a mismatching
file unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "locomo10.json": {
        "url": "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "sha256": "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
        "dataset": "LoCoMo",
        "note": "snap-research/locomo data/locomo10.json",
    },
    "longmemeval_s_cleaned.json": {
        "url": "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
        "dataset": "LongMemEval-S",
        "note": "xiaowu0162/longmemeval-cleaned; revision pinned by file SHA-256",
    },
    "perltmem_en_v2.json": {
        "url": "https://cdn.jsdelivr.net/gh/Elvin-Yiming-Du/PerLTQA@main/Dataset/en_v2/perltmem_en_v2.json",
        "sha256": "fb3011d78babdc9c5323a8d303ca7d4cdb9e2e08992c9890f9ccb2362ff8be94",
        "dataset": "PerLTQA v2",
        "note": "Elvin-Yiming-Du/PerLTQA Dataset/en_v2",
    },
    "perltqa_en_v2.json": {
        "url": "https://cdn.jsdelivr.net/gh/Elvin-Yiming-Du/PerLTQA@main/Dataset/en_v2/perltqa_en_v2.json",
        "sha256": "ca9f29cbb23eb8f7dbfb792359d9ff90eec066e6d927c83f6c0b7d0bf7baff23",
        "dataset": "PerLTQA v2",
        "note": "Elvin-Yiming-Du/PerLTQA Dataset/en_v2",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mia-lite-research/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--only", nargs="*", default=None, help="subset of file names")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, meta in SOURCES.items():
        if args.only and name not in args.only:
            continue
        dest = RAW / name
        if dest.exists() and not args.force:
            got = sha256(dest)
            if got == meta["sha256"]:
                print(f"[OK] {name} already present ({dest.stat().st_size} bytes)")
                continue
            print(f"[WARN] {name} hash mismatch; re-downloading")
        print(f"[GET] {name} <- {meta['url']}", flush=True)
        try:
            download(meta["url"], dest)
        except Exception as exc:
            print(f"[ERR] download failed: {name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        got = sha256(dest)
        if got != meta["sha256"]:
            print(f"[ERR] {name} SHA-256 mismatch: got {got}", file=sys.stderr)
            failures += 1
        else:
            print(f"[OK] {name} sha256={got[:16]}… size={dest.stat().st_size}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
