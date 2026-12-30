"""Detect AI applications and local model services on the current desktop.

Only public window titles, process names and localhost TCP ports are inspected.
The module never reads conversation content, cookies, or credentials, and it
does not call any remote service.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import re
import socket
import subprocess
from typing import Any

AI_PATTERNS: list[tuple[str, str]] = [
    ("DeepSeek", r"deepseek|深度求索"),
    ("ChatGPT", r"chatgpt|openai"),
    ("Claude", r"claude|anthropic"),
    ("Gemini", r"gemini|bard"),
    ("Microsoft Copilot", r"copilot"),
    ("Kimi", r"kimi|moonshot"),
    ("豆包", r"豆包|doubao"),
    ("通义千问", r"通义|qwen|tongyi"),
    ("文心一言", r"文心|ernie|yiyan"),
    ("腾讯元宝", r"元宝|yuanbao"),
    ("智谱清言", r"智谱|chatglm|zhipu"),
    ("讯飞星火", r"讯飞|星火|spark"),
    ("Ollama", r"ollama"),
    ("LM Studio", r"lm studio"),
    ("Cherry Studio", r"cherry studio"),
    ("Chatbox", r"chatbox"),
    ("Cursor", r"cursor"),
    ("Windsurf", r"windsurf"),
    ("Cline", r"cline"),
    ("GPT4All", r"gpt4all"),
    ("Jan", r"\bjan\b"),
]
_EXCLUDE = re.compile(r"memaudit|mem_audit|mia[-_ ]?lite", re.I)
_LOCAL_SERVICES = {
    11434: ("Ollama", "http://127.0.0.1:11434"),
    1234: ("LM Studio", "http://127.0.0.1:1234"),
    8080: ("本地模型服务", "http://127.0.0.1:8080"),
}


def _match_name(text: str) -> str | None:
    if _EXCLUDE.search(text):
        return None
    for name, pattern in AI_PATTERNS:
        if re.search(pattern, text, re.I):
            return name
    return None


def _window_text(hwnd: int) -> str:
    n = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if handle:
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wt.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return buf.value.replace("\\", "/").rsplit("/", 1)[-1]
        finally:
            kernel32.CloseHandle(handle)
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=2,
        ).decode("gbk", "replace")
        first = out.strip().splitlines()[0] if out.strip() else ""
        parts = [p.strip('"') for p in first.split('","')]
        return parts[0] if parts and parts[0].lower() != "信息:" and not parts[0].startswith("信息") else ""
    except Exception:
        return ""


def _local_services() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for port, (name, url) in _LOCAL_SERVICES.items():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.15)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                found.append({"name": name, "port": port, "url": url})
        finally:
            sock.close()
    # Environment hints do not reveal secrets; only variable names are reported.
    env_hints = [
        key
        for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OLLAMA_HOST")
        if os.environ.get(key)
    ]
    if env_hints:
        found.append({"name": "环境变量", "env": env_hints, "url": ""})
    return found


def detect_desktop_ai() -> dict[str, Any]:
    """Return visible AI windows, the foreground one and local model ports."""
    if os.name != "nt":
        return {"clients": [], "foreground": None, "primary": None, "local_services": _local_services(), "platform": os.name}
    user32 = ctypes.windll.user32
    fg = int(user32.GetForegroundWindow())
    clients: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            title = _window_text(hwnd).strip()
            if not title:
                return True
            name = _match_name(title)
            if name is None:
                return True
            pid = wt.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc = _process_name(int(pid.value))
            key = (name, title[:120])
            if key in seen:
                return True
            seen.add(key)
            clients.append(
                {
                    "name": name,
                    "title": title[:160],
                    "process": proc,
                    "pid": int(pid.value),
                    "hwnd": int(hwnd),
                    "foreground": int(hwnd) == fg,
                }
            )
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(CB(callback), 0)
    except Exception:
        pass
    clients.sort(key=lambda c: (not c["foreground"], c["name"], c["title"]))
    foreground = next((c for c in clients if c["foreground"]), None)
    primary = foreground or (clients[0] if clients else None)
    return {
        "clients": clients,
        "foreground": foreground,
        "primary": primary,
        "local_services": _local_services(),
        "platform": "windows",
    }


def summary_text(result: dict[str, Any]) -> str:
    primary = result.get("primary")
    lines: list[str] = []
    if primary:
        lines.append(f"当前桌面 AI：{primary['name']}（{primary['process']}，PID {primary['pid']}）")
        lines.append(f"窗口标题：{primary['title']}")
    else:
        lines.append("当前桌面未检测到常见 AI 客户端窗口。")
    others = [c for c in result.get("clients", []) if c is not primary]
    if others:
        names = []
        for c in others[:6]:
            if c["name"] not in names:
                names.append(c["name"])
        lines.append("其他可见 AI 客户端：" + "、".join(names))
    services = result.get("local_services", [])
    if services:
        lines.append("本机模型服务：" + "；".join(f"{s['name']}（{s.get('url') or ','.join(s.get('env', []))}）" for s in services))
    else:
        lines.append("本机未发现 Ollama/LM Studio 等本地模型服务端口。")
    return "\n".join(lines)
