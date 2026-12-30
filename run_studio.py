from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 YOLO 闭环标注台（Python 后端 + HTML 前端）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()
    url = "http://%s:%d" % (args.host, args.port)
    print("YOLO 闭环标注台: " + url)
    print("按 Ctrl+C 停止服务")
    if not args.no_browser:
        def open_later() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=open_later, daemon=True).start()
    uvicorn.run("studio.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
