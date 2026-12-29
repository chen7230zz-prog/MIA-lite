#!/usr/bin/env python
"""Create/push the local MIA-lite repository and upload Release assets.

Requires a GitHub fine-grained PAT with Contents: Read and write (classic: repo).
Token is read from GITHUB_TOKEN or --token; it is never printed.

Examples:
    $env:GITHUB_TOKEN = "github_pat_..."
    python scripts/publish_github.py --repo owner/MIA-lite --create --visibility public
    python scripts/publish_github.py --repo owner/MIA-lite --skip-release
    python scripts/publish_github.py --repo owner/MIA-lite --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"
TAG = "v1.1.0"


def _req(method: str, url: str, token: str, data: bytes | None = None, ctype: str = "application/json") -> tuple[int, bytes, dict]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "mia-lite-publisher/1.1",
        "Content-Type": ctype,
    }
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        body = exc.read(2000).decode("utf-8", "replace")
        return exc.code, body.encode(), dict(exc.headers)


def api_json(method: str, path: str, token: str, payload: dict | None = None) -> tuple[int, any]:
    data = json.dumps(payload).encode() if payload is not None else None
    status, body, _ = _req(method, API + path, token, data=data)
    try:
        return status, json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return status, body.decode("utf-8", "replace")


def sanitize(text: str, token: str) -> str:
    return text.replace(token, "***") if token else text


def push(repo: str, token: str, repo_path: Path) -> None:
    from dulwich import porcelain

    url = f"https://x-access-token:{token}@github.com/{repo}.git"
    print(f"[push] -> https://github.com/{repo}.git (branch main)")
    try:
        result = porcelain.push(
            repo_path,
            url,
            refspecs=[b"refs/heads/main:refs/heads/main"],
            force=False,
        )
        print("[push] ok", result)
    except Exception as exc:
        raise RuntimeError(sanitize(str(exc), token)) from None


def create_repo(owner: str, name: str, token: str, private: bool, description: str) -> None:
    login_status, login = api_json("GET", "/user", token)
    if login_status != 200:
        raise RuntimeError(f"cannot read /user ({login_status}): {sanitize(str(login), token)}")
    login_name = login.get("login", "")
    payload = {"name": name, "private": private, "description": description, "has_issues": True, "has_wiki": False}
    if owner.lower() == login_name.lower():
        status, data = api_json("POST", "/user/repos", token, payload)
    else:
        status, data = api_json("POST", f"/orgs/{owner}/repos", token, payload)
    if status not in (200, 201, 422):
        raise RuntimeError(f"create repo failed ({status}): {sanitize(str(data), token)}")
    if status == 422:
        print("[repo] already exists or creation rejected (422); continuing if it exists")
    else:
        print(f"[repo] created https://github.com/{owner}/{name}")


def release_upload(repo: str, token: str, files: list[Path], body: str) -> None:
    # Find/create release
    status, data = api_json("GET", f"/repos/{repo}/releases/tags/{TAG}", token)
    if status == 200:
        rel = data
        print(f"[release] exists: {rel.get('html_url')}")
    else:
        status, data = api_json(
            "POST",
            f"/repos/{repo}/releases",
            token,
            {
                "tag_name": TAG,
                "target_commitish": "main",
                "name": f"MIA-lite {TAG} — Windows desktop + reproducible benchmark",
                "body": body,
                "draft": False,
                "prerelease": False,
            },
        )
        if status not in (200, 201):
            raise RuntimeError(f"create release failed ({status}): {sanitize(str(data), token)}")
        rel = data
        print(f"[release] created: {rel.get('html_url')}")
    upload_url = rel.get("upload_url", "")
    if not upload_url:
        raise RuntimeError("release has no upload_url")
    existing = {a.get("name") for a in rel.get("assets", [])}
    for f in files:
        if not f.exists():
            print(f"[warn] asset missing: {f}")
            continue
        if f.name in existing:
            print(f"[asset] already uploaded: {f.name}")
            continue
        base = upload_url.split("{", 1)[0]
        url = f"{base}?name={urllib.parse.quote(f.name)}"
        print(f"[asset] uploading {f.name} ({f.stat().st_size/1e6:.1f} MB)...")
        data = f.read_bytes()
        status, body, _ = _req("POST", url, token, data=data, ctype="application/octet-stream")
        if status not in (200, 201):
            raise RuntimeError(f"upload {f.name} failed ({status}): {sanitize(body.decode('utf-8','replace')[:500], token)}")
        print(f"[asset] uploaded {f.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""))
    parser.add_argument("--create", action="store_true", help="create repo if missing (requires owner==token user or org permission)")
    parser.add_argument("--visibility", choices=["public", "private"], default="public")
    parser.add_argument("--skip-release", action="store_true")
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tag", default=TAG)
    args = parser.parse_args()
    if "/" not in args.repo:
        print("ERROR: --repo must be owner/name", file=sys.stderr)
        return 2
    owner, name = args.repo.split("/", 1)
    token = args.token.strip()
    assets = [
        ROOT / "release" / "MIA-lite.exe",
        ROOT / "release" / "MIA-lite-1.1.0-win64.zip",
        ROOT / "release" / "MIA-lite-1.1.0-source.zip",
    ]
    if args.dry_run:
        print(f"repo: {owner}/{name}; visibility: {args.visibility}; create: {args.create}")
        print(f"push: refs/heads/main -> https://github.com/{owner}/{name}.git")
        for a in assets:
            print(f"release asset: {a} ({a.stat().st_size/1e6:.1f} MB)" if a.exists() else f"release asset missing: {a}")
        return 0
    if not token:
        print("ERROR: GITHUB_TOKEN (or --token) is required.", file=sys.stderr)
        return 2
    try:
        if args.create:
            create_repo(owner, name, token, args.visibility == "private", "MIA-lite: lightweight observability for dialogue-memory filtering")
        if not args.skip_push:
            push(f"{owner}/{name}", token, ROOT)
        if not args.skip_release:
            body = (
                "MIA-lite 1.1.0 — Windows desktop workbench (PySide6, no HTTP), "
                "200-query benchmark, 7-method comparison, 113 tests, 27-page process report.\n\n"
                "**Download**: `MIA-lite.exe` (Windows x64; no Python needed) or `MIA-lite-1.1.0-win64.zip`.\n\n"
                "**Limits**: evidence-grounded silver labels (no human kappa), no usability study, CPU-only cost measurement. "
                "See README, FILE_INDEX.md, and reports/过程报告.pdf.\n\n"
                "Source commit: `main`."
            )
            release_upload(f"{owner}/{name}", token, assets, body)
        print(f"[done] https://github.com/{owner}/{name}")
        return 0
    except Exception as exc:
        print(f"ERROR: {sanitize(str(exc), token)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
