#!/usr/bin/env python3
"""Small stdlib-only client for the studio's multi-source YOLO model search."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request


def api(base: str, path: str, payload=None, timeout: float = 120.0):
    url = base.rstrip("/") + path
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(text).get("detail", text)
        except ValueError:
            detail = text
        raise SystemExit("接口错误（HTTP %s）：%s" % (exc.code, detail))
    except urllib.error.URLError as exc:
        raise SystemExit("无法连接本机标注工具：%s（先运行 打开工具.bat）" % exc.reason)


def print_status(data):
    active = data.get("ai", {})
    default_ai = data.get("ai_default", {})
    print("当前 AI: %s · %s（%s / %s）" % (
        active.get("name", ""),
        "已配置 Key" if active.get("configured") else "未配置 Key",
        active.get("base_url", ""),
        active.get("model", ""),
    ))
    print("默认 DeepSeek: %s（%s / %s）" % (
        "已配置 Key" if default_ai.get("configured") else "未配置 Key",
        default_ai.get("base_url", ""),
        default_ai.get("model", ""),
    ))
    for provider in data.get("ai_providers") or []:
        print("  额外 AI 接口: %s · %s（%s）" % (
            provider.get("name", ""),
            "已配置" if provider.get("configured") else "未配置",
            provider.get("model", ""),
        ))
    credentials = data.get("platform_credentials") or []
    if credentials:
        print("手动添加的平台 API:")
        for item in credentials:
            username = (" · 用户名 " + item.get("username")) if item.get("username") else ""
            print("  - %s %s（%s）%s" % (
                item.get("label", ""),
                item.get("credential_label", "Token"),
                "已配置" if item.get("configured") else "未配置",
                username,
            ))
    else:
        print("平台 API: 未手动添加（公开来源仍可匿名搜索；Roboflow 需要先添加 API Key）")
    print("默认下载目录: %s" % data.get("default_download_path", ""))
    for provider in data.get("providers", []):
        enabled = "可用" if provider.get("enabled") else "需要 Key"
        print("- %s: %s — %s" % (provider.get("label"), enabled, provider.get("note", "")))


def print_search(data, limit: int):
    print("搜索: %s" % data.get("query", ""))
    if data.get("query_en"):
        print("英文检索: %s" % data.get("query_en"))
    print("关键词: %s" % " / ".join(data.get("query_terms", [])))
    ai = data.get("ai") or {}
    if ai.get("used") or ai.get("rerank_used"):
        print("AI: 已启用（扩展=%s，中文重排=%s）" % (ai.get("used"), ai.get("rerank_used")))
    elif ai.get("error"):
        print("AI: 未生效 — %s" % ai.get("error"))
    print("返回 %s / 发现 %s 个候选，用时 %.1f 秒" % (data.get("returned"), data.get("total_found"), (data.get("elapsed_ms") or 0) / 1000.0))
    for provider in data.get("providers", []):
        message = (" — " + provider.get("message")) if provider.get("message") else ""
        print("  [%s] %s: %s 条%s" % (provider.get("status"), provider.get("label"), provider.get("count"), message))
    print("")
    for index, result in enumerate((data.get("results") or [])[:limit], 1):
        source_title = result.get("source_title") or result.get("title") or result.get("id")
        print("%d. [相关度 %s] %s" % (index, result.get("relevance"), source_title))
        if result.get("title_zh") and result.get("title_zh") != source_title:
            print("   中文名/AI 别名: %s" % result.get("title_zh"))
        print("   来源: %s | 任务: %s | 兼容性: %s" % (result.get("provider_label"), result.get("task_label"), result.get("compatibility_label")))
        print("   基础架构: %s" % (result.get("architecture") or "YOLO 版本未标注"))
        print("   原模型/ID: %s" % result.get("source_id"))
        print("   结果 ID（下载用）: %s" % result.get("id"))
        if result.get("license"):
            print("   许可证: %s" % result.get("license"))
        print("   摘要: %s" % result.get("summary"))
        print("   链接: %s" % result.get("url"))
        if not result.get("download_available"):
            print("   下载: 不可直接下载 — %s" % (result.get("download_blocked_reason") or ""))
        else:
            print("   下载格式: %s" % result.get("download_format"))
        print("")


def main():
    parser = argparse.ArgumentParser(description="搜索/下载本机 studio 聚合的公开 YOLO 模型")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="studio 地址，默认 http://127.0.0.1:8765")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON")
    sub = parser.add_subparsers(dest="command", required=True)
    search_parser = sub.add_parser("search", help="搜索公开模型")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=10)
    download_parser = sub.add_parser("download", help="下载搜索结果中的模型")
    download_parser.add_argument("result_id")
    download_parser.add_argument("--dir", dest="target_dir", default=None)
    sub.add_parser("status", help="查看来源和 Key 配置状态（不显示密钥）")
    args = parser.parse_args()
    base = args.base_url
    if args.command == "status":
        data = api(base, "/api/model-search/config", timeout=30)
        if args.json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print_status(data)
    elif args.command == "search":
        data = api(base, "/api/model-search/search", {"query": args.query}, timeout=120)
        if args.json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print_search(data, max(1, args.limit))
    elif args.command == "download":
        payload = {"result_id": args.result_id, "target_dir": args.target_dir}
        data = api(base, "/api/model-search/download", payload, timeout=600)
        if args.json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print("下载完成: %s" % data.get("saved_path"))
            print("主权重: %s" % data.get("primary_path"))
            print("文件数: %s，字节: %s" % (len(data.get("files") or []), data.get("bytes")))


if __name__ == "__main__":
    main()
