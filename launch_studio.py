"""Open the local YOLO studio from a one-click Windows launcher.

If the backend is already running, this simply opens the browser. Otherwise it
starts ``run_studio.py`` in the background, waits for /api/health, and then opens
the tool. Closing the short launcher window does not stop a server it started.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
LOG_DIR = ROOT / ".studio_logs"
LOG_FILE = LOG_DIR / "studio.log"


def studio_url(port: int) -> str:
    return "http://%s:%d/" % (HOST, port)


def read_health(port: int, timeout: float = 1.5) -> Optional[dict]:
    url = studio_url(port) + "api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            if response.status != 200:
                return None
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return data if isinstance(data, dict) and data.get("ok") else None


def port_is_open(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.4):
            return True
    except OSError:
        return False


def pick_python() -> str:
    for candidate in (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def wait_for_health(port: int, timeout: float, process: Optional[subprocess.Popen] = None) -> Optional[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        health = read_health(port)
        if health:
            return health
        if process is not None and process.poll() is not None:
            return None
        time.sleep(0.5)
    return None


def log_tail(lines: int = 14) -> str:
    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def launch_server(port: int) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    command = [
        pick_python(),
        str(ROOT / "run_studio.py"),
        "--no-browser",
        "--host",
        HOST,
        "--port",
        str(port),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with LOG_FILE.open("ab") as log:
        log.write(("\n===== %s 启动标注工具 =====\n" % time.strftime("%Y-%m-%d %H:%M:%S")).encode("utf-8"))
        log.flush()
        return subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
            creationflags=creationflags,
        )


def open_browser(url: str) -> None:
    try:
        if webbrowser.open(url):
            return
    except Exception:
        pass
    print("请在浏览器中手动打开：" + url)


def main() -> int:
    parser = argparse.ArgumentParser(description="打开 YOLO 标注工具；服务未运行时自动在后台启动")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="服务端口，默认 8765")
    parser.add_argument("--timeout", type=float, default=45.0, help="等待服务就绪的秒数")
    parser.add_argument("--no-browser", action="store_true", help="只启动或检查服务，不打开浏览器")
    args = parser.parse_args()
    url = studio_url(args.port)

    health = read_health(args.port)
    if not health and port_is_open(args.port):
        # Another launcher may be starting the same server right now.
        health = wait_for_health(args.port, 3.0)
    if health:
        print("检测到标注工具已在运行：%s（服务版本 v%s）" % (url, health.get("version", "?")))
        if not args.no_browser:
            open_browser(url)
        return 0
    if port_is_open(args.port):
        print("端口 %d 已被其他程序占用，无法启动标注工具。" % args.port)
        print("请关闭占用该端口的程序，或使用 --port 换一个端口。")
        return 1
    if not (ROOT / "run_studio.py").is_file():
        print("找不到 run_studio.py：" + str(ROOT / "run_studio.py"))
        return 1

    print("正在后台启动标注工具，请稍候...")
    try:
        process = launch_server(args.port)
    except OSError as exc:
        print("启动失败：" + str(exc))
        return 1
    health = wait_for_health(args.port, max(1.0, args.timeout), process)
    if not health:
        print("标注工具未能启动，最近日志如下：")
        tail = log_tail()
        if tail:
            print(tail)
        print("\n完整日志：" + str(LOG_FILE))
        return 1

    print("标注工具已启动：%s（服务版本 v%s）" % (url, health.get("version", "?")))
    print("这个窗口可以关闭；服务会继续在后台运行。")
    if not args.no_browser:
        open_browser(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
