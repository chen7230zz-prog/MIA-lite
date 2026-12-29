#!/usr/bin/env python
"""Upload the local tracked repository through the GitHub Git Data API.

Used when a git binary is unavailable but a GitHub token (e.g. from ``gh auth
token``) is available.  Each tracked file becomes a blob, then one tree, one
commit and refs/heads/main.  Existing main is fast-forwarded with force=True
only when explicitly requested.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests
from dulwich import porcelain

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""))
    parser.add_argument("--branch", default="main")
    parser.add_argument("--message", default="MIA-lite 1.1.0: desktop audit workbench and reproducible benchmark")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    token = args.token.strip()
    if not token:
        print("ERROR: GITHUB_TOKEN or --token required", file=sys.stderr)
        return 2
    proxies = None
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        p = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        proxies = {"http": p, "https": p}
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "mia-lite-publisher/1.1"})
    repo = porcelain.open_repo(ROOT)
    paths = sorted(p.decode("utf-8") for p in repo.open_index())
    print(f"[api] uploading {len(paths)} files to {args.repo} ...", flush=True)
    tree = []
    t0 = time.time()
    for i, rel in enumerate(paths, 1):
        f = ROOT / rel
        if not f.is_file():
            print("skip missing", rel)
            continue
        payload = {"content": base64.b64encode(f.read_bytes()).decode("ascii"), "encoding": "base64"}
        r = s.post(f"{API}/repos/{args.repo}/git/blobs", json=payload, timeout=120, proxies=proxies)
        if r.status_code not in (200, 201):
            print("BLOB FAILED", rel, r.status_code, r.text[:400], file=sys.stderr)
            return 1
        tree.append({"path": rel.replace("\\", "/"), "mode": "100644", "type": "blob", "sha": r.json()["sha"]})
        if i % 25 == 0:
            print(f"[api] blobs {i}/{len(paths)} ({time.time()-t0:.0f}s)", flush=True)
    r = s.post(f"{API}/repos/{args.repo}/git/trees", json={"tree": tree}, timeout=120, proxies=proxies)
    if r.status_code not in (200, 201):
        print("TREE FAILED", r.status_code, r.text[:500], file=sys.stderr)
        return 1
    tree_sha = r.json()["sha"]
    print("[api] tree", tree_sha)
    # parent (if main exists)
    parents = []
    r = s.get(f"{API}/repos/{args.repo}/git/ref/heads/{args.branch}", timeout=60, proxies=proxies)
    if r.status_code == 200:
        parents = [r.json()["object"]["sha"]]
        print("[api] existing parent", parents[0][:10])
    r = s.post(f"{API}/repos/{args.repo}/git/commits", json={"message": args.message, "tree": tree_sha, "parents": parents}, timeout=120, proxies=proxies)
    if r.status_code not in (200, 201):
        print("COMMIT FAILED", r.status_code, r.text[:500], file=sys.stderr)
        return 1
    commit_sha = r.json()["sha"]
    print("[api] commit", commit_sha)
    if parents:
        r = s.patch(f"{API}/repos/{args.repo}/git/refs/heads/{args.branch}", json={"sha": commit_sha, "force": bool(args.force)}, timeout=60, proxies=proxies)
    else:
        r = s.post(f"{API}/repos/{args.repo}/git/refs", json={"ref": f"refs/heads/{args.branch}", "sha": commit_sha}, timeout=60, proxies=proxies)
    if r.status_code not in (200, 201):
        print("REF FAILED", r.status_code, r.text[:500], file=sys.stderr)
        return 1
    print(f"[api] branch {args.branch} -> {commit_sha}")
    print(f"[api] done in {time.time()-t0:.0f}s: https://github.com/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
