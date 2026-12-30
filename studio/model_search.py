"""Search public YOLO models and download weights into the local workspace.

The module intentionally uses public HTTP endpoints and public model-zoo pages
instead of browser automation. API keys are optional and stored locally in
``studio_data/model_search_config.json``; they are never returned to the UI.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote, urlparse

import requests
from lxml import html as lxml_html

from . import config


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36 "
    "YoloLabelLoopModelSearch/1.0"
)
CONFIG_FILE = config.DATA_DIR / "model_search_config.json"
RESULT_TTL_SECONDS = 30 * 60
MAX_RESULTS = 36
MAX_DOWNLOAD_BYTES = 3 * 1024 * 1024 * 1024
DOWNLOAD_CHUNK = 256 * 1024

PROVIDER_META: List[Dict[str, Any]] = [
    {
        "id": "ultralytics",
        "label": "Ultralytics Platform",
        "note": "官方与社区公开 YOLO 模型；支持按场景和图片搜索",
        "requires_key": False,
    },
    {
        "id": "huggingface",
        "label": "Hugging Face",
        "note": "社区微调模型；默认通过国内可访问的镜像",
        "requires_key": False,
    },
    {
        "id": "roboflow",
        "label": "Roboflow Universe",
        "note": "大量场景模型；搜索和下载需要 Roboflow API Key",
        "requires_key": True,
        "key_label": "Roboflow API Key",
    },
    {
        "id": "modelscope",
        "label": "ModelScope 魔搭",
        "note": "官方与社区模型；国内访问较快",
        "requires_key": False,
    },
    {
        "id": "kaggle",
        "label": "Kaggle Models",
        "note": "官方与少量社区模型；公开模型可直接下载",
        "requires_key": False,
    },
    {
        "id": "github",
        "label": "GitHub",
        "note": "项目仓库内的微调权重；未配置 Token 时限额较低",
        "requires_key": False,
    },
    {
        "id": "mmyolo",
        "label": "MMYOLO",
        "note": "OpenMMLab 系列基础模型库；多为 COCO 权重，需转换",
        "requires_key": False,
    },
    {
        "id": "paddle",
        "label": "PaddleDetection",
        "note": "PP-YOLOE 等基础模型库；权重要求 Paddle 或转换",
        "requires_key": False,
    },
    {
        "id": "onnx",
        "label": "ONNX Model Zoo",
        "note": "传统 YOLOv2/v3/v4 的 ONNX 权重",
        "requires_key": False,
    },
    {
        "id": "nvidia",
        "label": "NVIDIA TAO",
        "note": "NVIDIA TAO 的 YOLO 基础模型；下载需 NGC 账号",
        "requires_key": False,
    },
]
PROVIDER_LABELS = {item["id"]: item["label"] for item in PROVIDER_META}
PROVIDER_LOOKUP = {item["id"]: item for item in PROVIDER_META}

TASK_LABELS = {
    "detect": "目标检测",
    "segment": "实例分割",
    "pose": "姿态估计",
    "obb": "旋转框检测",
    "classify": "图像分类",
    "unknown": "其他任务",
}
COMPATIBILITY_LABELS = {
    "native": "可直接预标",
    "maybe_pt": "下载后可尝试载入",
    "onnx": "ONNX，需转换或另用推理",
    "convert": "需转换为 Ultralytics 格式",
    "link": "仅来源链接",
}

DEFAULT_AI_ID = "deepseek"
DEFAULT_AI_NAME = "DeepSeek（默认）"
CONFIG_DEFAULTS: Dict[str, Any] = {
    "ai_api_key": "",
    "ai_base_url": "https://api.deepseek.com/v1",
    "ai_model": "deepseek-chat",
    "ai_active_id": DEFAULT_AI_ID,
    "ai_providers": [],
    "platform_credentials": [],
}
CONFIG_FIELDS = tuple(CONFIG_DEFAULTS.keys())

PLATFORM_CREDENTIAL_META: Dict[str, Dict[str, Any]] = {
    "huggingface": {"id": "platform-huggingface", "label": "Hugging Face", "credential": "Token", "username": False},
    "roboflow": {"id": "platform-roboflow", "label": "Roboflow Universe", "credential": "API Key", "username": False},
    "modelscope": {"id": "platform-modelscope", "label": "ModelScope 魔搭", "credential": "Token", "username": False},
    "github": {"id": "platform-github", "label": "GitHub", "credential": "Token", "username": False},
    "kaggle": {"id": "platform-kaggle", "label": "Kaggle Models", "credential": "API Key", "username": True},
}

_CONFIG_LOCK = threading.RLock()
_CACHE_LOCK = threading.RLock()
_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}
_CATALOG_CACHE: Dict[str, Tuple[float, Any]] = {}


class MissingKeyError(Exception):
    """A provider needs a configured API key before it can be queried."""


class ProviderError(Exception):
    """A remote provider returned an unexpected response."""


# Chinese intent words mapped to useful YOLO search keywords. Longest keys are
# matched first so ``鱼眼`` does not accidentally expand to the generic ``鱼类``
# concept.
BUILTIN_QUERY_TERMS: Dict[str, List[str]] = {
    "鱼眼": ["fisheye"],
    "鱼类": ["fish", "fishery", "fisheries", "aquaculture", "seafood"],
    "鱼群": ["fish", "fish school", "fishery"],
    "鱼": ["fish", "fishery", "aquaculture"],
    "水产": ["aquaculture", "fishery"],
    "渔业": ["fishery", "fisheries"],
    "海鲜": ["seafood", "fish"],
    "安全帽": ["safety helmet", "hard hat", "helmet"],
    "头盔": ["helmet", "hard hat"],
    "反光衣": ["reflective vest", "safety vest", "vest"],
    "工作服": ["workwear", "work clothes", "coverall"],
    "人员": ["person", "people", "worker"],
    "行人": ["pedestrian", "person"],
    "人": ["person", "people"],
    "车辆": ["vehicle", "car"],
    "汽车": ["car", "automobile"],
    "卡车": ["truck"],
    "货车": ["truck"],
    "摩托车": ["motorcycle"],
    "自行车": ["bicycle", "bike"],
    "船舶": ["ship", "boat", "vessel"],
    "船": ["ship", "boat"],
    "无人机": ["drone", "uav"],
    "飞机": ["airplane", "aircraft"],
    "火车": ["train", "railway"],
    "道路": ["road", "street"],
    "交通标志": ["traffic sign", "road sign"],
    "车牌": ["license plate", "number plate"],
    "工具": ["tool", "tools"],
    "手": ["hand"],
    "手套": ["glove"],
    "口罩": ["mask", "face mask"],
    "火焰": ["fire", "flame"],
    "烟雾": ["smoke"],
    "垃圾": ["garbage", "trash", "waste"],
    "垃圾桶": ["trash can", "garbage bin"],
    "手套箱": ["glove box"],
    "设备": ["equipment", "device"],
    "机器": ["machine", "machinery"],
    "工业": ["industrial"],
    "缺陷": ["defect", "defects"],
    "裂缝": ["crack"],
    "农作物": ["crop", "plant"],
    "植物": ["plant", "leaf"],
    "水果": ["fruit"],
    "动物": ["animal", "wildlife"],
    "鸟": ["bird"],
    "猫": ["cat"],
    "狗": ["dog"],
    "牛": ["cattle", "cow"],
    "羊": ["sheep", "goat"],
    "虫": ["insect", "pest"],
    "医疗": ["medical"],
    "病灶": ["lesion", "tumor"],
    "文档": ["document", "text"],
    "文字": ["text", "ocr"],
    "表格": ["table"],
    "包裹": ["package", "parcel"],
    "物流": ["logistics", "package"],
    "商品": ["product", "retail"],
    "零件": ["part", "component"],
    "螺丝": ["screw"],
}


def _now() -> float:
    return time.time()


def _as_clean_str(value: Any, limit: int = 2048) -> str:
    if value is None:
        return ""
    return str(value).strip()[:limit]


def _is_http_url(value: str) -> bool:
    return bool(value) and bool(re.match(r"^https?://", value, re.I))


def _all_ai_providers(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    providers: List[Dict[str, Any]] = [
        {
            "id": DEFAULT_AI_ID,
            "name": DEFAULT_AI_NAME,
            "base_url": _as_clean_str(cfg.get("ai_base_url"), 500).rstrip("/") or CONFIG_DEFAULTS["ai_base_url"],
            "model": _as_clean_str(cfg.get("ai_model"), 120) or CONFIG_DEFAULTS["ai_model"],
            "api_key": _as_clean_str(cfg.get("ai_api_key"), 2048),
            "builtin": True,
        }
    ]
    for raw in cfg.get("ai_providers") or []:
        if not isinstance(raw, dict):
            continue
        provider_id = _as_clean_str(raw.get("id"), 80)
        if not provider_id or provider_id == DEFAULT_AI_ID or any(item["id"] == provider_id for item in providers):
            continue
        providers.append(
            {
                "id": provider_id,
                "name": _as_clean_str(raw.get("name"), 60) or "自定义 AI 接口",
                "base_url": _as_clean_str(raw.get("base_url"), 500).rstrip("/"),
                "model": _as_clean_str(raw.get("model"), 120),
                "api_key": _as_clean_str(raw.get("api_key"), 2048),
                "builtin": False,
            }
        )
    return providers


def _active_ai_provider(cfg: Dict[str, Any]) -> Dict[str, Any]:
    providers = _all_ai_providers(cfg)
    active_id = _as_clean_str(cfg.get("ai_active_id"), 80) or DEFAULT_AI_ID
    for item in providers:
        if item["id"] == active_id:
            return item
    return providers[0]


def _platform_credential(cfg: Dict[str, Any], credential_type: str) -> Dict[str, Any]:
    for item in cfg.get("platform_credentials") or []:
        if isinstance(item, dict) and item.get("type") == credential_type:
            return item
    return {}


def _normalize_ai_providers(values: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    used = {DEFAULT_AI_ID}
    for raw in values if isinstance(values, list) else []:
        if not isinstance(raw, dict):
            continue
        provider_id = _as_clean_str(raw.get("id"), 80)
        if not provider_id or provider_id in used:
            provider_id = "ai_" + uuid.uuid4().hex[:8]
        base_url = _as_clean_str(raw.get("base_url"), 500).rstrip("/")
        model = _as_clean_str(raw.get("model"), 120)
        if not base_url or not model:
            continue
        result.append(
            {
                "id": provider_id,
                "name": _as_clean_str(raw.get("name"), 60) or "自定义 AI 接口",
                "base_url": base_url,
                "model": model,
                "api_key": _as_clean_str(raw.get("api_key"), 2048),
            }
        )
        used.add(provider_id)
    return result


def _normalize_platform_credentials(values: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    used = set()
    for raw in values if isinstance(values, list) else []:
        if not isinstance(raw, dict):
            continue
        credential_type = _as_clean_str(raw.get("type"), 40).lower()
        meta = PLATFORM_CREDENTIAL_META.get(credential_type)
        if not meta or credential_type in used:
            continue
        api_key = _as_clean_str(raw.get("api_key"), 2048)
        username = _as_clean_str(raw.get("username"), 120)
        if not api_key and not username:
            continue
        result.append(
            {
                "id": str(meta["id"]),
                "type": credential_type,
                "label": str(meta["label"]),
                "api_key": api_key,
                "username": username,
            }
        )
        used.add(credential_type)
    return result


def _legacy_platform_credentials(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    values: List[Dict[str, Any]] = []
    legacy_map = (
        ("huggingface", "hf_token", ""),
        ("roboflow", "roboflow_api_key", ""),
        ("modelscope", "modelscope_token", ""),
        ("github", "github_token", ""),
        ("kaggle", "kaggle_key", "kaggle_username"),
    )
    for credential_type, secret_field, username_field in legacy_map:
        secret = _as_clean_str(data.get(secret_field), 2048)
        username = _as_clean_str(data.get(username_field), 120) if username_field else ""
        if secret or username:
            values.append({"type": credential_type, "api_key": secret, "username": username})
    return _normalize_platform_credentials(values)


def _load_config() -> Dict[str, Any]:
    with _CONFIG_LOCK:
        data: Dict[str, Any] = {}
        try:
            if CONFIG_FILE.is_file():
                data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        merged: Dict[str, Any] = {
            "ai_api_key": "",
            "ai_base_url": CONFIG_DEFAULTS["ai_base_url"],
            "ai_model": CONFIG_DEFAULTS["ai_model"],
            "ai_active_id": DEFAULT_AI_ID,
            "ai_providers": [],
            "platform_credentials": [],
        }
        if isinstance(data, dict):
            for key in ("ai_api_key", "ai_base_url", "ai_model", "ai_active_id"):
                value = _as_clean_str(data.get(key))
                if value:
                    merged[key] = value
            merged["ai_base_url"] = merged["ai_base_url"].rstrip("/")
            merged["ai_providers"] = _normalize_ai_providers(data.get("ai_providers"))
            raw_platform = data.get("platform_credentials")
            if isinstance(raw_platform, list) and raw_platform:
                merged["platform_credentials"] = _normalize_platform_credentials(raw_platform)
            elif raw_platform == []:
                merged["platform_credentials"] = []
            else:
                merged["platform_credentials"] = _legacy_platform_credentials(data)
        valid_ids = {DEFAULT_AI_ID} | {item["id"] for item in merged["ai_providers"]}
        if merged["ai_active_id"] not in valid_ids:
            merged["ai_active_id"] = DEFAULT_AI_ID
        return merged


def _save_config(cfg: Dict[str, Any]) -> None:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_FILE.with_suffix(CONFIG_FILE.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(CONFIG_FILE))
    try:
        os.chmod(str(CONFIG_FILE), 0o600)
    except OSError:
        pass


def _public_config(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or _load_config()
    active = _active_ai_provider(cfg)
    ai_default = _all_ai_providers(cfg)[0]
    providers: List[Dict[str, Any]] = []
    for meta in PROVIDER_META:
        item = dict(meta)
        if item["id"] == "roboflow":
            item["enabled"] = bool(_platform_credential(cfg, "roboflow").get("api_key"))
        else:
            item["enabled"] = True
        providers.append(item)
    default_public = {
        "id": ai_default["id"],
        "name": ai_default["name"],
        "base_url": ai_default["base_url"],
        "model": ai_default["model"],
        "configured": bool(ai_default.get("api_key")),
        "active": active["id"] == ai_default["id"],
        "builtin": True,
    }
    extra_public = []
    for provider in _all_ai_providers(cfg)[1:]:
        extra_public.append(
            {
                "id": provider["id"],
                "name": provider["name"],
                "base_url": provider["base_url"],
                "model": provider["model"],
                "configured": bool(provider.get("api_key")),
                "active": active["id"] == provider["id"],
                "builtin": False,
            }
        )
    platform_public: List[Dict[str, Any]] = []
    for credential in cfg.get("platform_credentials") or []:
        meta = PLATFORM_CREDENTIAL_META.get(str(credential.get("type") or ""))
        if not meta:
            continue
        has_username = bool(credential.get("username"))
        configured = bool(credential.get("api_key")) and (not meta["username"] or has_username)
        platform_public.append(
            {
                "id": meta["id"],
                "type": credential.get("type"),
                "label": meta["label"],
                "credential_label": meta["credential"],
                "requires_username": bool(meta["username"]),
                "username": credential.get("username") or "",
                "configured": configured,
            }
        )
    return {
        "ai": {
            "configured": bool(active.get("api_key")),
            "base_url": active.get("base_url") or CONFIG_DEFAULTS["ai_base_url"],
            "model": active.get("model") or CONFIG_DEFAULTS["ai_model"],
            "active_id": active["id"],
            "name": active["name"],
        },
        "ai_default": default_public,
        "ai_providers": extra_public,
        "platform_credentials": platform_public,
        "crawler": {"enabled": True, "note": "公开页面使用 HTTP 爬虫解析；受 API Key 限制的来源会显示状态"},
        "providers": providers,
        "default_download_path": str(_default_download_dir()),
    }


def get_public_config() -> Dict[str, Any]:
    return _public_config()


def update_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("设置格式不正确")
    cfg = _load_config()
    if payload.get("clear_keys") is True:
        cfg["ai_api_key"] = ""
        cfg["ai_providers"] = []
        cfg["platform_credentials"] = []
    for field in ("ai_api_key", "ai_base_url", "ai_model"):
        if field not in payload or payload[field] is None:
            continue
        value = _as_clean_str(payload[field], 2048 if field == "ai_api_key" else 500)
        if not value:
            continue
        if field == "ai_base_url":
            if not _is_http_url(value):
                raise ValueError("API 地址必须以 http:// 或 https:// 开头")
            value = value.rstrip("/")
        if field == "ai_model":
            value = value[:120]
        cfg[field] = value
    if "ai_providers" in payload:
        raw_providers = payload.get("ai_providers")
        if not isinstance(raw_providers, list):
            raise ValueError("额外 AI 接口格式不正确")
        existing_by_id = {item["id"]: item for item in cfg.get("ai_providers") or []}
        new_providers: List[Dict[str, Any]] = []
        used_ids = {DEFAULT_AI_ID}
        for raw in raw_providers:
            if not isinstance(raw, dict):
                continue
            provider_id = _as_clean_str(raw.get("id"), 80)
            existing = existing_by_id.get(provider_id, {})
            if not provider_id or provider_id in used_ids:
                provider_id = "ai_" + uuid.uuid4().hex[:8]
                while provider_id in used_ids:
                    provider_id = "ai_" + uuid.uuid4().hex[:8]
            base_url = _as_clean_str(raw.get("base_url"), 500).rstrip("/")
            model = _as_clean_str(raw.get("model"), 120)
            if not base_url or not model:
                raise ValueError("每个额外 AI 接口都需要填写 API 地址和模型名")
            if not _is_http_url(base_url):
                raise ValueError("额外 AI 接口的 API 地址必须以 http:// 或 https:// 开头")
            api_key = _as_clean_str(raw.get("api_key"), 2048) or _as_clean_str(existing.get("api_key"), 2048)
            if not api_key:
                raise ValueError("新增的额外 AI 接口需要填写 API Key")
            new_providers.append(
                {
                    "id": provider_id,
                    "name": _as_clean_str(raw.get("name"), 60) or "自定义 AI 接口",
                    "base_url": base_url,
                    "model": model,
                    "api_key": api_key,
                }
            )
            used_ids.add(provider_id)
        cfg["ai_providers"] = new_providers
    if "platform_credentials" in payload:
        raw_credentials = payload.get("platform_credentials")
        if not isinstance(raw_credentials, list):
            raise ValueError("平台 API 配置格式不正确")
        existing_by_type = {item["type"]: item for item in cfg.get("platform_credentials") or []}
        new_credentials: List[Dict[str, Any]] = []
        used_types = set()
        for raw in raw_credentials:
            if not isinstance(raw, dict):
                continue
            credential_type = _as_clean_str(raw.get("type"), 40).lower()
            meta = PLATFORM_CREDENTIAL_META.get(credential_type)
            if not meta or credential_type in used_types:
                continue
            existing = existing_by_type.get(credential_type, {})
            api_key = _as_clean_str(raw.get("api_key"), 2048) or _as_clean_str(existing.get("api_key"), 2048)
            username = _as_clean_str(raw.get("username"), 120) or _as_clean_str(existing.get("username"), 120)
            if credential_type == "kaggle":
                if not api_key or not username:
                    raise ValueError("Kaggle 平台 API 需要同时填写用户名和 API Key")
            elif not api_key:
                raise ValueError("%s 需要填写 %s" % (meta["label"], meta["credential"]))
            new_credentials.append(
                {
                    "id": str(meta["id"]),
                    "type": credential_type,
                    "label": str(meta["label"]),
                    "api_key": api_key,
                    "username": username,
                }
            )
            used_types.add(credential_type)
        cfg["platform_credentials"] = new_credentials
    allowed_ai_ids = {DEFAULT_AI_ID} | {item["id"] for item in cfg.get("ai_providers") or []}
    if payload.get("ai_active_id"):
        active_id = _as_clean_str(payload.get("ai_active_id"), 80)
        if active_id in allowed_ai_ids:
            cfg["ai_active_id"] = active_id
    if cfg.get("ai_active_id") not in allowed_ai_ids:
        cfg["ai_active_id"] = DEFAULT_AI_ID
    with _CONFIG_LOCK:
        _save_config(cfg)
    return _public_config(cfg)


def _default_download_dir() -> Path:
    return Path(config.DATA_DIR) / "downloaded_models"


def _clean_query(query: str) -> str:
    text = (query or "").strip()
    text = re.sub(r"^(?:请|帮我|帮忙)?\s*(?:搜索|搜一下|查找|检索|找一下|找|search)\s*[:：]?\s*", "", text, flags=re.I).strip()
    text = text.strip("\"'“”‘’")
    if not text:
        raise ValueError("请输入要搜索的模型、目标类别或场景")
    if len(text) > 100:
        raise ValueError("搜索词最多 100 个字符，请缩短后再试")
    return text


def _builtin_terms(query: str) -> List[str]:
    lowered = query.casefold()
    covered = [False] * len(lowered)
    terms: List[str] = []
    for zh, english in sorted(BUILTIN_QUERY_TERMS.items(), key=lambda item: len(item[0]), reverse=True):
        start = 0
        needle = zh.casefold()
        while True:
            idx = lowered.find(needle, start)
            if idx < 0:
                break
            if not any(covered[idx:idx + len(needle)]):
                for word in english:
                    if word not in terms:
                        terms.append(word)
                for pos in range(idx, idx + len(needle)):
                    covered[pos] = True
            start = idx + len(needle)
    return terms


def _dedupe_terms(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _json_from_model_text(text: str) -> Any:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except ValueError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except ValueError:
            return None
    return None


def _ai_chat(provider: Dict[str, Any], messages: List[Dict[str, str]], timeout: Tuple[float, float] = (8, 35)) -> str:
    key = provider.get("api_key") or ""
    if not key:
        raise RuntimeError("未配置 AI API Key")
    base = (provider.get("base_url") or CONFIG_DEFAULTS["ai_base_url"]).rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    payload = {
        "model": provider.get("model") or CONFIG_DEFAULTS["ai_model"],
        "messages": messages,
        "temperature": 0.1,
        "stream": False,
    }
    try:
        response = requests.post(
            url,
            json=payload,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": USER_AGENT},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return content if isinstance(content, str) else ""
    except Exception as exc:
        # Never leak an Authorization header or key in an API error.
        raise RuntimeError(_safe_error(exc))


def _expand_query(query: str, cfg: Dict[str, Any]) -> Tuple[str, List[str], Dict[str, Any]]:
    cleaned = _clean_query(query)
    terms = _dedupe_terms(_builtin_terms(cleaned) + [cleaned])
    provider = _active_ai_provider(cfg)
    ai_info: Dict[str, Any] = {
        "configured": bool(provider.get("api_key")),
        "used": False,
        "error": None,
        "provider": provider.get("name") or "",
        "provider_id": provider.get("id") or DEFAULT_AI_ID,
        "query_en": "",
        "builtin_terms": list(terms),
    }
    if provider.get("api_key"):
        prompt = (
            "You are a search planner for an object-detection model hub. "
            "First translate the user's search into English, then generate related English search keywords. "
            "Return strict JSON only with this shape: "
            '{"query_en":"short English translation", "search_terms":["short English term", "another term"], '
            '"explanation_zh":"一句中文说明"}. '
            "Give 2 to 5 concise English terms suitable for finding public YOLO / object detection models. "
            "Include synonyms and closely related object names, but do not invent model names. "
            "search_terms must be English even when the original query is Chinese. "
            "explanation_zh must be Chinese and briefly explain what will be searched."
        )
        try:
            content = _ai_chat(
                provider,
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": "User search: " + cleaned},
                ],
                timeout=(8, 24),
            )
            parsed = _json_from_model_text(content) or {}
            extra = parsed.get("search_terms") if isinstance(parsed, dict) else []
            if isinstance(extra, list):
                english = [str(item).strip() for item in extra[:6] if str(item).strip()]
                if parsed.get("query_en"):
                    english.insert(0, str(parsed["query_en"]).strip())
                terms = _dedupe_terms(english + list(terms))
                ai_info["used"] = True
            if isinstance(parsed, dict) and parsed.get("query_en"):
                ai_info["query_en"] = str(parsed["query_en"]).strip()[:120]
            if isinstance(parsed, dict) and parsed.get("explanation_zh"):
                ai_info["explanation_zh"] = str(parsed["explanation_zh"])[:200]
        except Exception as exc:
            ai_info["error"] = str(exc)[:240]
    # Keep the original query first, followed by at most six practical terms.
    terms = terms[:7]
    ai_info["terms"] = list(terms)
    if not ai_info["query_en"]:
        latin = _latin_terms(terms, limit=1)
        ai_info["query_en"] = latin[0] if latin else (cleaned if not re.search(r"[\u3400-\u9fff]", cleaned) else "")
    return cleaned, terms, ai_info


def _safe_error(exc: BaseException) -> str:
    text = str(exc) or exc.__class__.__name__
    text = re.sub(r"(api_key|access_token|token)=([^&\s]+)", r"\1=***", text, flags=re.I)
    text = re.sub(r"(X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|Signature)=([^&\s]+)", r"\1=***", text, flags=re.I)
    text = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***", text, flags=re.I)
    return text.replace("\n", " ")[:320]


def _latin_terms(terms: List[str], limit: int = 3) -> List[str]:
    values: List[str] = []
    for term in terms:
        if re.search(r"[A-Za-z]", term):
            values.append(term)
        if len(values) >= limit:
            break
    if not values:
        values = terms[:limit]
    return values


def _http_get(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Tuple[float, float] = (8, 18),
    stream: bool = False,
) -> requests.Response:
    merged = {"User-Agent": USER_AGENT, "Accept": "application/json, text/html, */*;q=0.8"}
    if headers:
        merged.update(headers)
    response = requests.get(url, params=params, headers=merged, timeout=timeout, stream=stream, allow_redirects=True)
    if response.status_code >= 400:
        raise ProviderError("HTTP %s" % response.status_code)
    return response


def _json_response(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError("返回内容不是 JSON（%s）" % _safe_error(exc))


def _plain_description(text: Any, limit: int = 1600) -> str:
    """Reduce README markdown / HTML to readable prose for summaries."""
    value = str(text or "")
    if not value.strip():
        return ""
    value = re.sub(r"\A\s*---\s*\n.*?\n---\s*(?:\n|\Z)", "", value, count=1, flags=re.S)
    value = re.sub(r"<!--.*?-->", " ", value, flags=re.S)
    value = re.sub(r"```.*?```", " ", value, flags=re.S)
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"^\s{0,3}(?:#{1,6}|>|[-*+])\s*", "", value, flags=re.M)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n\s*\n+", "\n", value).strip()
    return value[:limit]


def _safe_filename(name: str, fallback: str = "model.pt", max_len: int = 120) -> str:
    text = (name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    text = re.sub(r'[<>:"/\\|?*]', "_", text)
    text = "".join(ch if ch.isprintable() and ord(ch) >= 32 else "_" for ch in text)
    text = text.strip(" .")
    if not text:
        text = fallback
    if len(text) > max_len:
        stem, suffix = os.path.splitext(text)
        text = stem[:max_len - len(suffix)] + suffix
    if text.upper().split(".", 1)[0] in {"CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"}:
        text = "_" + text
    return text


def _unique_path(directory: Path, filename: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(filename)
    path = directory / safe
    if not path.exists():
        return path
    stem, suffix = os.path.splitext(safe)
    counter = 2
    while True:
        candidate = directory / ("%s_%d%s" % (stem, counter, suffix))
        if not candidate.exists():
            return candidate
        counter += 1


def _format_size(size_bytes: Any) -> str:
    try:
        size = float(size_bytes or 0)
    except (TypeError, ValueError):
        return ""
    if size <= 0:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return ("%d %s" % (size, unit)) if unit == "B" else ("%.1f %s" % (size, unit))
        size /= 1024.0
    return ""


def _format_downloads(value: Any) -> str:
    try:
        number = float(value or 0)
    except (TypeError, ValueError):
        return ""
    if number <= 0:
        return ""
    if number >= 10000:
        return "%.1f万" % (number / 10000.0)
    if number >= 1000:
        return "%.1fk" % (number / 1000.0)
    return str(int(number))


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _task_from_text(text: str, default: str = "detect") -> str:
    low = (text or "").lower()
    if any(token in low for token in ("-obb", "_obb", " obb", "oriented")):
        return "obb"
    if any(token in low for token in ("-pose", "_pose", "pose estimation", "keypoint")):
        return "pose"
    if any(token in low for token in ("yolox",)) and "detect" not in low:
        return default
    if any(token in low for token in ("-seg", "_seg", "segmentation", "yolact")):
        return "segment"
    if any(token in low for token in ("-cls", "_cls", "classification", "classifier")):
        return "classify"
    return default


def _infer_download_format(path: str) -> str:
    suffix = os.path.splitext((path or "").lower())[1]
    return {
        ".pt": "pt",
        ".pth": "pth",
        ".onnx": "onnx",
        ".pdparams": "pdparams",
    }.get(suffix, suffix.lstrip("."))


def _select_weight_file(paths: Iterable[str], prefer: Tuple[str, ...] = (".pt", ".pth", ".onnx")) -> Optional[str]:
    """Pick a likely trained detection weight without guessing a task suffix."""

    allowed = tuple(ext.lower() for ext in prefer)
    candidates = [str(path) for path in paths if str(path).lower().endswith(allowed)]
    if not candidates:
        return None

    def score(path: str) -> float:
        low = path.lower()
        name = low.rsplit("/", 1)[-1]
        stem, ext = os.path.splitext(name)
        value = {".pt": 100.0, ".pth": 50.0, ".onnx": 25.0, ".pdparams": 40.0}.get(ext, 0.0)
        if "best" in stem:
            value += 40
        if stem in ("weights", "model", "model_best"):
            value += 28
        if "last" in stem:
            value -= 20
        if any(token in stem for token in ("-seg", "_seg", "-pose", "_pose", "-obb", "_obb", "-cls", "_cls")):
            value -= 130
        if any(token in low for token in ("/ultralytics/", "ultralytics/yolo/")):
            value -= 80
        if "runs/" in low or "weights/" in low or "pre_weights/" in low:
            value += 8
        base_match = re.match(r"^(?:yolo(?:v)?(?:2|3|4|5|6|7|8|9|10|11|12|26)?u?|yolov5u|yolov8)([nsmlx])$", stem)
        if base_match:
            value += {"n": 9, "s": 6, "m": 4, "l": 2, "x": 1}.get(base_match.group(1), 0)
            value -= 12
        value += min(len(path), 100) * 0.001
        return value

    return sorted(candidates, key=score, reverse=True)[0]


def _license_from_tags(tags: Iterable[Any]) -> str:
    for tag in tags or []:
        text = str(tag)
        if text.lower().startswith("license:"):
            return text.split(":", 1)[1]
    return ""


def _result_id(provider: str, source_id: str) -> str:
    return hashlib.sha1((provider + ":" + source_id).encode("utf-8")).hexdigest()[:24]


def _detect_architecture(*values: Any) -> str:
    """Return a canonical YOLO architecture label found in the supplied text.

    Example outputs: ``YOLO26s``, ``YOLO11n``, ``YOLOv8n``, ``YOLOX`` or
    ``YOLOE``. Unknown versions return an empty string; the UI explains that
    the architecture was not stated instead of guessing a version.
    """
    text = " ".join(str(value or "") for value in values if value is not None)
    if not text:
        return ""
    match = re.search(r"(?<![a-z0-9])yolo[\s_-]*(?:v[\s_-]*)?(\d{1,2})([nsmlx])?(?=$|[^a-z0-9])", text, re.I)
    if match:
        version = int(match.group(1))
        size = (match.group(2) or "").lower()
        if version in (3, 4, 5, 6, 7, 8, 9, 10):
            return "YOLOv%d%s" % (version, size)
        return "YOLO%d%s" % (version, size)
    match = re.search(r"(?<![a-z0-9])yoloe(?:[\s_-]+(?:v)?(\d{1,2}))?(?:[\s_-]*([nsmlx]))?(?=$|[^a-z0-9])", text, re.I)
    if match:
        version = match.group(1)
        size = (match.group(2) or "").lower()
        if version:
            return "YOLOE-%s%s" % (version, size)
        return "YOLOE" + size
    match = re.search(r"(?<![a-z0-9])yolox(?:[\s_-]*([nsmlx]))?(?=$|[^a-z0-9])", text, re.I)
    if match:
        return "YOLOX" + (match.group(1) or "").lower()
    return ""


def _make_item(
    provider: str,
    source_id: str,
    title: str,
    url: str,
    *,
    task: str = "detect",
    compatibility: str = "maybe_pt",
    download_available: bool = True,
    download_format: str = "pt",
    download_blocked_reason: str = "",
    description: str = "",
    classes: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    downloads: Any = 0,
    likes: Any = 0,
    stars: Any = 0,
    size_bytes: Any = 0,
    license_name: str = "",
    author: str = "",
    updated_at: str = "",
    base_score: float = 0.0,
    summary: str = "",
    original_title: str = "",
    architecture: str = "",
    _download: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    task = task if task in TASK_LABELS else "unknown"
    compatibility = compatibility if compatibility in COMPATIBILITY_LABELS else "link"
    if not download_available:
        compatibility = "link" if not download_blocked_reason else compatibility
    detected_architecture = architecture or _detect_architecture(
        original_title, title, source_id, " ".join(str(t) for t in (tags or [])), description,
    )
    item: Dict[str, Any] = {
        "id": _result_id(provider, source_id),
        "provider": provider,
        "provider_label": PROVIDER_LABELS.get(provider, provider),
        "source_id": source_id,
        "title": title or source_id,
        "source_title": title or source_id,
        "original_title": original_title or title or source_id,
        "title_zh": "",
        "summary": summary or "",
        "architecture": detected_architecture,
        "url": url,
        "task": task,
        "task_label": TASK_LABELS.get(task, "其他任务"),
        "compatibility": compatibility,
        "compatibility_label": COMPATIBILITY_LABELS.get(compatibility, "其他"),
        "download_available": bool(download_available),
        "download_format": download_format if download_available else "",
        "download_blocked_reason": download_blocked_reason,
        "description": (description or "")[:1000],
        "classes": [str(c) for c in (classes or [])][:40],
        "tags": [str(t) for t in (tags or [])][:12],
        "metrics": metrics or {},
        "downloads": int(downloads or 0),
        "likes": int(likes or 0),
        "stars": int(stars or 0),
        "size_bytes": int(size_bytes or 0),
        "license": license_name or "",
        "author": author or "",
        "updated_at": updated_at or "",
        "score": 0.0,
        "relevance": 0,
        "matched_terms": [],
        "ai_enriched": False,
        "_download": _download or {},
        "_base_score": float(base_score or 0.0),
    }
    item["summary"] = summary or _chinese_summary(item)
    return item


def _chinese_summary(item: Dict[str, Any]) -> str:
    parts: List[str] = []
    metrics = item.get("metrics") or {}
    if isinstance(metrics, dict):
        for key, label in (("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"), ("map50", "mAP50"), ("map50_95", "mAP50-95")):
            value = _as_float(metrics.get(key))
            if value is not None:
                if value <= 1.0:
                    parts.append("%s %.1f%%" % (label, value * 100.0))
                else:
                    parts.append("%s %.1f" % (label, value))
                break
    architecture = item.get("architecture") or ""
    if architecture:
        parts.append("基于 %s 架构" % architecture)
    classes = item.get("classes") or []
    if classes:
        parts.append("共 %d 个类别" % len(classes))
    downloads = _format_downloads(item.get("downloads") or item.get("likes") or item.get("stars"))
    if downloads:
        if item.get("stars") and not item.get("downloads"):
            parts.append("GitHub %s 星" % downloads)
        else:
            parts.append("热度 %s" % downloads)
    size = _format_size(item.get("size_bytes"))
    if size:
        parts.append("权重 %s" % size)
    license_name = item.get("license")
    if license_name:
        parts.append("许可 " + license_name)
    if item.get("author"):
        parts.append("作者 " + item["author"])
    task_label = TASK_LABELS.get(item.get("task"), "目标检测")
    lead = task_label + "模型"
    text = lead + ("：" + " · ".join(parts) if parts else "") + "。"
    if item.get("download_available") and item.get("compatibility") == "native":
        text += "可直接载入工具用于批量预标。"
    elif item.get("download_available"):
        text += "可下载本地权重，用于后续转换或进一步验证。"
    else:
        text += "当前仅提供来源页面，需要到原站查看获取方式。"
    return text


def _hits(text: str, term: str) -> int:
    if not text or not term:
        return 0
    low = text.lower()
    word = term.lower().strip()
    if not word:
        return 0
    if re.search(r"[\u3400-\u9fff]", word):
        return low.count(word)
    # Architecture queries such as ``yolo``, ``yolov8``, ``yolo26`` and
    # ``yolox`` are expected to match model-family names with size/task
    # suffixes (yolov8n.pt, yolo11s, yoloe, ...). Other words keep strict
    # token boundaries so that "fish" does not match "fisheye".
    if word.startswith("yolo"):
        return low.count(word)
    pattern = r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])"
    return len(re.findall(pattern, low))


def _score_item(item: Dict[str, Any], terms: List[str]) -> Tuple[float, List[str]]:
    title = item.get("title") or ""
    description = item.get("description") or ""
    classes = " ".join(item.get("classes") or [])
    tags = " ".join(item.get("tags") or [])
    matches: List[str] = []
    score = float(item.get("_base_score") or 0.0)
    for term in terms:
        hit_title = min(_hits(title, term), 3)
        hit_classes = min(_hits(classes, term), 3)
        hit_tags = min(_hits(tags, term), 3)
        hit_desc = min(_hits(description, term), 3)
        if hit_title or hit_classes or hit_tags or hit_desc:
            matches.append(term)
        score += hit_title * 7.0 + hit_classes * 6.0 + hit_tags * 3.0 + hit_desc * 1.6
    if matches:
        score += len(matches) * 10.0
    if item.get("task") == "detect":
        score += 4.0
    if item.get("compatibility") == "native":
        score += 3.0
    if item.get("download_available"):
        score += 1.0
    popular = max(item.get("downloads") or 0, item.get("likes") or 0, item.get("stars") or 0)
    if popular:
        score += min(6.0, math.log10(max(1, popular) + 1) * 1.5)
    return score, matches


def _finalize_items(items: List[Dict[str, Any]], terms: List[str]) -> List[Dict[str, Any]]:
    for item in items:
        score, matches = _score_item(item, terms)
        item["score"] = round(score, 4)
        item["matched_terms"] = matches
    # Ultralytics Platform exposes a semantic/relevance search, so its ranked
    # hits remain useful even when the query term is not repeated verbatim in
    # the card metadata. Other sources must have an explicit lexical match;
    # this prevents generic model hubs from filling the result list with
    # unrelated popular models.
    kept = [
        item for item in items
        if item.get("matched_terms") or (item.get("provider") == "ultralytics" and item.get("_base_score", 0) > 0)
    ]
    if not kept:
        return []
    max_score = max(item["score"] for item in kept) or 1.0
    for item in kept:
        ratio = max(0.0, min(1.0, item["score"] / max_score))
        item["relevance"] = int(round(45 + 54 * math.sqrt(ratio)))
    kept.sort(key=lambda item: (item["score"], item.get("relevance", 0)), reverse=True)
    return kept


def _cache_result(item: Dict[str, Any]) -> None:
    with _CACHE_LOCK:
        now = _now()
        _RESULT_CACHE[item["id"]] = {"expires": now + RESULT_TTL_SECONDS, "item": item}
        expired = [key for key, value in _RESULT_CACHE.items() if value["expires"] <= now]
        for key in expired:
            _RESULT_CACHE.pop(key, None)


def _public_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in item.items() if not key.startswith("_")}


def _catalog_cache(key: str, ttl: float, factory) -> Any:
    with _CACHE_LOCK:
        cached = _CATALOG_CACHE.get(key)
        if cached and cached[0] > _now():
            return cached[1]
    value = factory()
    with _CACHE_LOCK:
        _CATALOG_CACHE[key] = (_now() + ttl, value)
    return value


# ---------------------------------------------------------------------------
# Model providers
# ---------------------------------------------------------------------------


def _hf_endpoints(cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    # Hugging Face endpoints are deliberately fixed: only the default DeepSeek
    # connection is editable at the top level, other services are opt-in.
    values = ["https://hf-mirror.com", "https://huggingface.co"]
    result: List[str] = []
    for value in values:
        item = (value or "").strip().rstrip("/")
        if item and item not in result:
            result.append(item)
    return result


def _extract_hf_page_title(content: bytes) -> str:
    try:
        document = lxml_html.fromstring(content)
    except Exception:
        return ""
    for h1 in document.xpath('//div[contains(@class,"model-card-content")]//h1')[:1]:
        text = " ".join(h1.text_content().split())
        if text:
            return text[:160]
    # Fallback: the model card title is usually the last H1 on the page.
    values = [" ".join(node.text_content().split()) for node in document.xpath("//h1")]
    values = [value for value in values if value and len(value) <= 200]
    return values[-1][:160] if values else ""


def _extract_ultralytics_page(content: bytes) -> Dict[str, str]:
    try:
        document = lxml_html.fromstring(content)
    except Exception:
        return {}
    titles = [" ".join(node.text_content().split()) for node in document.xpath("//h1")]
    title = next((value for value in titles if value and value.lower() not in ("page not found", "ultralytics platform")), "")
    description = ""
    for node in document.xpath('//p[contains(@class,"leading-relaxed")]'):
        text = " ".join(node.text_content().split())
        if len(text) >= 24:
            description = text
            break
    if not description:
        meta = " ".join(document.xpath('//meta[@name="description"]/@content')).strip()
        if meta and not re.search(r"End-to-end computer vision platform|Explore .* computer vision models", meta, re.I):
            description = meta
    return {"title": title[:180], "description": description[:1200], "url": ""}


def _provider_huggingface(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    terms = _latin_terms(ctx["terms"], 2)
    endpoints = _hf_endpoints(cfg)
    token = _platform_credential(cfg, "huggingface").get("api_key") or ""
    headers = {"Authorization": "Bearer " + token} if token else {}
    candidates: Dict[str, Dict[str, Any]] = {}
    working_endpoint: Optional[str] = None
    last_error: Optional[BaseException] = None
    for term in terms:
        for endpoint in endpoints:
            try:
                response = _http_get(
                    endpoint + "/api/models",
                    params={
                        "search": term,
                        "pipeline_tag": "object-detection",
                        "sort": "downloads",
                        "direction": -1,
                        "limit": 10,
                    },
                    headers=headers,
                    timeout=(8, 14),
                )
                data = _json_response(response)
                if not isinstance(data, list):
                    raise ProviderError("返回格式不是模型列表")
                working_endpoint = endpoint
                for raw in data:
                    if not isinstance(raw, dict) or not raw.get("id"):
                        continue
                    tags = [str(item) for item in (raw.get("tags") or [])]
                    library = str(raw.get("library_name") or "").lower()
                    tags_lower = [tag.lower() for tag in tags]
                    if raw.get("pipeline_tag") != "object-detection":
                        continue
                    looks_yolo = (
                        library == "ultralytics"
                        or "ultralytics" in tags_lower
                        or any(tag.startswith("yolo") for tag in tags_lower)
                    )
                    if not looks_yolo:
                        continue
                    repo_id = str(raw.get("id"))
                    candidates[repo_id] = {
                        "raw": raw,
                        "endpoint": endpoint,
                        "tags": tags,
                        "library": library,
                    }
                break
            except Exception as exc:
                last_error = exc
                continue
    if not working_endpoint:
        raise ProviderError("Hugging Face 连接失败：" + _safe_error(last_error or ProviderError("无可用接口")))

    def quick_score(entry: Dict[str, Any]) -> float:
        raw = entry["raw"]
        text = str(raw.get("id") or "") + " " + " ".join(entry["tags"])
        return float(sum(_hits(text, term) for term in ctx["terms"])) + math.log10(max(1, raw.get("downloads") or 0) + 1)

    ranked = sorted(candidates.values(), key=quick_score, reverse=True)[:8]
    detail_results: Dict[str, Optional[Dict[str, Any]]] = {}

    def fetch_detail(entry: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        repo_id = str(entry["raw"].get("id"))
        for endpoint in [entry["endpoint"]] + endpoints:
            try:
                response = _http_get(endpoint + "/api/models/" + quote(repo_id, safe="/"), headers=headers, timeout=(8, 14))
                data = _json_response(response)
                if isinstance(data, dict):
                    try:
                        page = _http_get(
                            endpoint + "/" + quote(repo_id, safe="/"),
                            headers={"Accept": "text/html"},
                            timeout=(6, 14),
                        )
                        data["_page_title"] = _extract_hf_page_title(page.content)
                    except Exception:
                        data["_page_title"] = ""
                    try:
                        readme = _http_get(
                            endpoint + "/" + quote(repo_id, safe="/") + "/raw/main/README.md",
                            headers=headers,
                            timeout=(6, 14),
                        )
                        data["_readme"] = readme.text[:20000]
                    except Exception:
                        data["_readme"] = ""
                    return repo_id, data
            except Exception:
                continue
        return repo_id, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for repo_id, detail in executor.map(fetch_detail, ranked):
            detail_results[repo_id] = detail

    items: List[Dict[str, Any]] = []
    for entry in ranked:
        raw = entry["raw"]
        repo_id = str(raw.get("id"))
        detail = detail_results.get(repo_id) or {}
        files = [str(sib.get("rfilename")) for sib in (detail.get("siblings") or []) if isinstance(sib, dict) and sib.get("rfilename")]
        chosen = _select_weight_file(files, (".pt", ".pth", ".onnx"))
        if not chosen:
            continue
        tags = [str(item) for item in (detail.get("tags") or entry["tags"] or [])]
        library = str(detail.get("library_name") or entry["library"] or "").lower()
        card = detail.get("cardData") if isinstance(detail.get("cardData"), dict) else {}
        license_name = str(card.get("license") or _license_from_tags(tags) or "")
        gated = detail.get("gated")
        blocked = ""
        if gated and not token:
            blocked = "需要在 Hugging Face 页面接受许可并配置 HF Token 后才能下载"
        ext = os.path.splitext(chosen)[1].lower()
        download_format = _infer_download_format(chosen)
        task = _task_from_text(chosen, "detect")
        if ext == ".pt" and task == "detect" and (library == "ultralytics" or "ultralytics" in [t.lower() for t in tags]):
            compatibility = "native"
        elif ext == ".pt" and task == "detect":
            compatibility = "maybe_pt"
        elif ext == ".onnx":
            compatibility = "onnx"
        else:
            compatibility = "convert"
        filename = _safe_filename(repo_id.replace("/", "__") + "__" + os.path.basename(chosen))
        download_url = entry["endpoint"] + "/" + quote(repo_id, safe="/") + "/resolve/main/" + quote(chosen, safe="/")
        classes: List[str] = []
        config_obj = detail.get("config") if isinstance(detail.get("config"), dict) else {}
        id2label = config_obj.get("id2label") if isinstance(config_obj.get("id2label"), dict) else None
        if id2label:
            classes = [str(value) for value in id2label.values()]
        readme_description = _plain_description(detail.get("_readme") or "")
        description = readme_description or str(card.get("description") or detail.get("description") or "")
        page_title = str(detail.get("_page_title") or "").strip() or repo_id
        items.append(
            _make_item(
                "huggingface",
                repo_id,
                page_title,
                "https://huggingface.co/" + repo_id,
                task=task,
                compatibility=compatibility,
                download_available=not bool(blocked),
                download_format=download_format,
                download_blocked_reason=blocked,
                description=description,
                classes=classes,
                tags=tags,
                metrics={},
                downloads=raw.get("downloads") or 0,
                likes=raw.get("likes") or 0,
                license_name=license_name,
                author=str(raw.get("author") or repo_id.split("/")[0]),
                updated_at=str(detail.get("lastModified") or raw.get("createdAt") or ""),
                base_score=0.6,
                original_title=repo_id,
                _download={
                    "kind": "url",
                    "url": download_url,
                    "filename": filename,
                    "requires_hf_token": bool(gated),
                    "endpoint": entry["endpoint"],
                },
            )
        )
    return items


def _provider_ultralytics(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    terms = _latin_terms(ctx["terms"], 2)
    base = "https://platform.ultralytics.com"
    results: Dict[str, Dict[str, Any]] = {}
    last_error: Optional[BaseException] = None
    for term in terms:
        try:
            response = _http_get(
                base + "/api/explore/search",
                params={"type": "models", "limit": 10, "sort": "relevance", "q": term, "task": "detect"},
                timeout=(8, 14),
            )
            data = _json_response(response)
        except Exception as exc:
            last_error = exc
            continue
        if not isinstance(data, dict):
            continue
        for rank, raw in enumerate(data.get("models") or []):
            if not isinstance(raw, dict):
                continue
            if raw.get("task") != "detect":
                continue
            owner = str(raw.get("owner") or "")
            project = str(raw.get("project") or "")
            model = str(raw.get("model") or raw.get("name") or "")
            if not (owner and project and model):
                continue
            source_id = "%s/%s/%s" % (owner, project, model)
            dataset = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
            classes = raw.get("classNames") or dataset.get("classNames") or []
            if not isinstance(classes, list):
                classes = []
            title = "%s / %s" % (raw.get("projectName") or project, raw.get("name") or model)
            results[source_id] = _make_item(
                "ultralytics",
                source_id,
                title,
                "%s/%s/%s/%s" % (base, quote(owner, safe=""), quote(project, safe=""), quote(model, safe="")),
                task="detect",
                compatibility="native",
                download_available=True,
                download_format="pt",
                description=str(dataset.get("description") or raw.get("projectName") or ""),
                classes=[str(c) for c in classes],
                tags=[str(x) for x in [raw.get("projectName"), raw.get("name"), dataset.get("name")] if x],
                metrics=raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {},
                stars=raw.get("starCount") or 0,
                size_bytes=(raw.get("file") or {}).get("size") if isinstance(raw.get("file"), dict) else 0,
                license_name=str(raw.get("license") or dataset.get("license") or ""),
                author=owner,
                updated_at=str(raw.get("createdAt") or ""),
                base_score=max(0.5, 3.0 - rank * 0.15),
                _download={
                    "kind": "ultralytics_files",
                    "owner": owner,
                    "project": project,
                    "model": model,
                },
            )
    if last_error and not results:
        raise ProviderError("Ultralytics Platform 搜索失败：" + _safe_error(last_error))
    items = list(results.values())

    def fetch_detail(item: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        ref = item.get("_download") or {}
        url = "%s/api/models/%s/%s/%s" % (
            base,
            quote(str(ref.get("owner") or ""), safe=""),
            quote(str(ref.get("project") or ""), safe=""),
            quote(str(ref.get("model") or ""), safe=""),
        )
        try:
            detail = _json_response(_http_get(url, timeout=(6, 12)))
            nested = detail.get("model") if isinstance(detail, dict) and isinstance(detail.get("model"), dict) else detail
            return item["id"], nested if isinstance(nested, dict) else None
        except Exception:
            return item["id"], None

    details: Dict[str, Optional[Dict[str, Any]]] = {}
    if items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            for item_id, detail in executor.map(fetch_detail, items):
                details[item_id] = detail

    def fetch_public_page(item: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
        ref = item.get("_download") or {}
        detail = details.get(item["id"]) or {}
        dataset = detail.get("dataset") if isinstance(detail.get("dataset"), dict) else {}
        owner = str(ref.get("owner") or "")
        project = str(ref.get("project") or "")
        candidates: List[str] = []
        if owner and project:
            if dataset.get("dataset"):
                dataset_owner = str(dataset.get("owner") or owner)
                candidates.append(
                    "%s/%s/datasets/%s" % (base, quote(dataset_owner, safe=""), quote(str(dataset.get("dataset")), safe=""))
                )
            candidates.append("%s/%s/%s" % (base, quote(owner, safe=""), quote(project, safe="")))
        if item.get("url"):
            candidates.append(str(item["url"]))
        for page_url in list(dict.fromkeys(candidates)):
            try:
                response = _http_get(page_url, headers={"Accept": "text/html"}, timeout=(6, 14))
                parsed = _extract_ultralytics_page(response.content)
                if parsed.get("title"):
                    parsed["url"] = page_url
                    return item["id"], parsed
            except Exception:
                continue
        return item["id"], {}

    pages: Dict[str, Dict[str, str]] = {}
    if items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            for item_id, page in executor.map(fetch_public_page, items):
                pages[item_id] = page

    for item in items:
        detail = details.get(item["id"]) or {}
        if not detail:
            continue
        page = pages.get(item["id"]) or {}
        if page.get("title"):
            previous_title = str(item.get("title") or "")
            item["title"] = page["title"]
            item["source_title"] = page["title"]
            if previous_title and previous_title != page["title"]:
                item["original_title"] = previous_title
            if page.get("url"):
                item["url"] = page["url"]
            if page.get("description"):
                item["description"] = page["description"]
        train_args = detail.get("trainArgs") if isinstance(detail.get("trainArgs"), dict) else {}
        base_model = str(detail.get("baseModel") or train_args.get("model") or "")
        architecture = _detect_architecture(base_model)
        if architecture:
            item["architecture"] = architecture
        detail_metrics = detail.get("metrics") if isinstance(detail.get("metrics"), dict) else {}
        if detail_metrics and not item.get("metrics"):
            item["metrics"] = detail_metrics
        if not item.get("license") and detail.get("license"):
            item["license"] = str(detail.get("license") or "")
        facts = []
        if item.get("description"):
            facts.append(str(item["description"]).rstrip(".") + ".")
        if detail.get("projectName"):
            facts.append("Project name: %s." % detail.get("projectName"))
        if base_model:
            facts.append("Base model: %s." % base_model)
        if detail.get("epochs"):
            facts.append("Trained for %s epochs." % detail.get("epochs"))
        if detail_metrics:
            facts.append("Reported validation metrics: %s." % json.dumps(detail_metrics, ensure_ascii=False))
        if facts:
            item["description"] = " ".join(facts)[:1000]
        item["summary"] = _chinese_summary(item)
    return items


MODELSCOPE_SEARCH_URL = "https://modelscope.cn/api/v1/dolphin/models"


def _provider_modelscope(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    terms = _dedupe_terms([ctx["query"]] + _latin_terms(ctx["terms"], 2))[:3]
    token = _platform_credential(cfg, "modelscope").get("api_key") or ""
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = "Bearer " + token
    found: Dict[str, Dict[str, Any]] = {}
    last_error: Optional[BaseException] = None
    for term in terms:
        try:
            response = requests.put(
                MODELSCOPE_SEARCH_URL,
                json={"Name": term, "PageNumber": 1, "PageSize": 50, "SortBy": "Default"},
                headers=headers,
                timeout=(8, 18),
            )
            if response.status_code >= 400:
                raise ProviderError("HTTP %s" % response.status_code)
            data = _json_response(response)
        except Exception as exc:
            last_error = exc
            continue
        payload = (data or {}).get("Data") or {}
        model_block = payload.get("Model") or {}
        for raw in model_block.get("Models") or []:
            if not isinstance(raw, dict):
                continue
            owner = str(raw.get("Path") or raw.get("Owner") or "")
            name = str(raw.get("Name") or "")
            if not owner or not name:
                continue
            tags = [str(item) for item in (raw.get("Tags") or [])]
            tags_lower = [item.lower() for item in tags]
            tasks = [str(item.get("Name") or "") for item in (raw.get("Tasks") or []) if isinstance(item, dict)]
            tasks_lower = [item.lower() for item in tasks]
            libraries = [str(item).lower() for item in (raw.get("Libraries") or [])]
            is_detection = (
                "object-detection" in tags_lower
                or any("detection" in task for task in tasks_lower)
                or any("detection" in lib for lib in libraries)
            )
            looks_yolo = (
                "yolo" in name.lower()
                or any("yolo" in tag for tag in tags_lower)
                or any("yolo" in task for task in tasks_lower)
                or any("yolo" in lib for lib in libraries)
            )
            if not (is_detection and looks_yolo):
                continue
            source_id = "%s/%s" % (owner, name)
            task = _task_from_text(name + " " + " ".join(tags), "detect")
            compatibility = "native" if (owner.lower() == "ultralytics" or "ultralytics" in tags_lower) and task == "detect" else "maybe_pt"
            title = str(raw.get("ChineseName") or name)
            found[source_id] = _make_item(
                "modelscope",
                source_id,
                title,
                "https://modelscope.cn/models/" + quote(owner, safe="") + "/" + quote(name, safe=""),
                task=task,
                compatibility=compatibility,
                download_available=True,
                download_format="pt",
                description=str(raw.get("Description") or raw.get("ChineseName") or ""),
                classes=[],
                tags=tags,
                metrics={},
                downloads=raw.get("Downloads") or 0,
                likes=raw.get("Stars") or 0,
                size_bytes=raw.get("Size") or raw.get("ModelFileSize") or 0,
                license_name=str(raw.get("License") or ""),
                author=owner,
                original_title=source_id,
                base_score=0.5,
                _download={"kind": "modelscope", "owner": owner, "name": name},
            )
    if last_error and not found:
        # The web UI and search API may occasionally rate-limit anonymous
        # requests. Keep the message concise instead of failing the whole search.
        raise ProviderError("ModelScope 搜索失败：" + _safe_error(last_error))
    ordered = sorted(
        found.values(),
        key=lambda item: (
            sum(_hits(str(item.get("title") or "") + " " + " ".join(item.get("tags") or []), term) for term in ctx["terms"]),
            item.get("downloads") or 0,
        ),
        reverse=True,
    )

    def fetch_detail(item: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        ref = item.get("_download") or {}
        url = "https://modelscope.cn/api/v1/models/%s/%s" % (
            quote(str(ref.get("owner") or ""), safe=""),
            quote(str(ref.get("name") or ""), safe=""),
        )
        try:
            data = _json_response(_http_get(url, headers=headers, timeout=(6, 14)))
            detail = data.get("Data") if isinstance(data, dict) else None
            return item["id"], detail if isinstance(detail, dict) else None
        except Exception:
            return item["id"], None

    details: Dict[str, Optional[Dict[str, Any]]] = {}
    if ordered:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            for item_id, detail in executor.map(fetch_detail, ordered[:12]):
                details[item_id] = detail
    for item in ordered:
        detail = details.get(item["id"]) or {}
        if not detail:
            continue
        chinese_name = _as_clean_str(detail.get("ChineseName"), 120)
        if chinese_name:
            item["title_zh"] = chinese_name
        description = _plain_description(detail.get("ReadMeContent") or "", 1600) or _as_clean_str(detail.get("Description"), 1000)
        if description:
            item["description"] = description[:1000]
        if not item.get("license") and detail.get("License"):
            item["license"] = _as_clean_str(detail.get("License"), 120)
        base_model = detail.get("BaseModel")
        hint = ""
        if isinstance(base_model, str):
            hint = base_model
        elif isinstance(base_model, dict):
            hint = str(base_model.get("Name") or base_model.get("Model") or "")
        detected = _detect_architecture(hint)
        if detected:
            item["architecture"] = detected
        item["summary"] = _chinese_summary(item)
    return ordered


def _kaggle_headers(cfg: Dict[str, Any]) -> Dict[str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    credential = _platform_credential(cfg, "kaggle")
    username = credential.get("username") or ""
    key = credential.get("api_key") or ""
    if username and key:
        token = base64.b64encode((username + ":" + key).encode("utf-8")).decode("ascii")
        headers["Authorization"] = "Basic " + token
    return headers


def _kaggle_tag_names(detail: Dict[str, Any]) -> List[str]:
    raw_tags = detail.get("tags") or []
    names: List[str] = []
    for entry in raw_tags:
        if isinstance(entry, dict):
            value = entry.get("name") or entry.get("ref")
            if value:
                names.append(str(value))
        elif entry:
            names.append(str(entry))
    return names


def _provider_kaggle(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    terms = _latin_terms(ctx["terms"], 2)
    headers = _kaggle_headers(cfg)
    raw_models: Dict[str, Dict[str, Any]] = {}
    last_error: Optional[BaseException] = None
    for term in terms:
        try:
            response = _http_get(
                "https://www.kaggle.com/api/v1/models/list",
                params={"search": term},
                headers=headers,
                timeout=(8, 18),
            )
            data = _json_response(response)
        except Exception as exc:
            last_error = exc
            continue
        for raw in (data or {}).get("models") or []:
            if not isinstance(raw, dict) or not raw.get("ref"):
                continue
            text = " ".join([str(raw.get("title") or ""), str(raw.get("subtitle") or ""), str(raw.get("description") or "")]).lower()
            if "yolo" not in text and "yolo" not in str(raw.get("ref") or "").lower():
                continue
            raw_models[str(raw["ref"])] = raw
    if not raw_models:
        # The Kaggle search index is heavily popularity-biased. A generic
        # "yolo" query often surfaces small domain-specific models that a
        # narrow query misses, and lexical relevance scoring will discard the
        # unrelated ones afterwards.
        try:
            response = _http_get(
                "https://www.kaggle.com/api/v1/models/list",
                params={"search": "yolo"},
                headers=headers,
                timeout=(8, 18),
            )
            data = _json_response(response)
            for raw in (data or {}).get("models") or []:
                if not isinstance(raw, dict) or not raw.get("ref"):
                    continue
                text = " ".join([str(raw.get("title") or ""), str(raw.get("subtitle") or ""), str(raw.get("description") or "")]).lower()
                if "yolo" in text or "yolo" in str(raw.get("ref") or "").lower():
                    raw_models[str(raw["ref"])] = raw
        except Exception as exc:
            if last_error is None:
                last_error = exc
    if last_error and not raw_models:
        raise ProviderError("Kaggle Models 搜索失败：" + _safe_error(last_error))
    def quick_match(raw: Dict[str, Any]) -> float:
        text = " ".join([
            str(raw.get("ref") or ""),
            str(raw.get("title") or ""),
            str(raw.get("subtitle") or ""),
            str(raw.get("description") or ""),
        ])
        return float(sum(_hits(text, term) for term in ctx["terms"]))

    selected_raw = sorted(
        raw_models.values(),
        key=lambda item: (quick_match(item), item.get("voteCount") or 0),
        reverse=True,
    )[:8]

    def fetch_detail(raw: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        ref = str(raw.get("ref") or "")
        try:
            response = _http_get("https://www.kaggle.com/api/v1/models/" + quote(ref, safe="/") + "/get", headers=headers, timeout=(8, 18))
            detail = _json_response(response)
            return ref, detail if isinstance(detail, dict) else None
        except Exception:
            return ref, None

    details: Dict[str, Optional[Dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        for ref, detail in executor.map(fetch_detail, selected_raw):
            details[ref] = detail
    items: List[Dict[str, Any]] = []
    for raw in selected_raw:
        ref = str(raw.get("ref") or "")
        detail = details.get(ref) or {}
        tag_names = _kaggle_tag_names(detail)
        tag_text = " ".join(tag_names).lower()
        if "object detection" not in tag_text and "object-detection" not in tag_text:
            continue
        if "yolo" not in (tag_text + " " + str(detail.get("title") or "") + " " + str(detail.get("description") or "")).lower():
            continue
        instances = [entry for entry in (detail.get("instances") or []) if isinstance(entry, dict)]
        instance = next((entry for entry in instances if str(entry.get("framework") or "").lower() == "pytorch"), None)
        if not instance:
            continue
        owner_name = ref.split("/", 1)
        if len(owner_name) != 2:
            continue
        owner, model_name = owner_name
        title = str(detail.get("title") or raw.get("title") or ref)
        v = instance.get("versionNumber")
        if v is None:
            continue
        items.append(
            _make_item(
                "kaggle",
                ref,
                title,
                str(detail.get("url") or raw.get("url") or ("https://www.kaggle.com/models/" + ref)),
                task="detect",
                compatibility="maybe_pt",
                download_available=True,
                download_format="kaggle_archive",
                description=str(detail.get("description") or raw.get("description") or ""),
                classes=[],
                tags=tag_names,
                metrics={},
                stars=detail.get("voteCount") or raw.get("voteCount") or 0,
                size_bytes=instance.get("totalUncompressedBytes") or 0,
                license_name=str(instance.get("licenseName") or ""),
                author=str(detail.get("author") or owner),
                updated_at=str(detail.get("updateTime") or raw.get("updateTime") or ""),
                original_title=ref,
                base_score=0.5,
                _download={
                    "kind": "kaggle_archive",
                    "url": "https://www.kaggle.com/api/v1/models/%s/%s/%s/%s/%s/download"
                    % (quote(owner, safe=""), quote(model_name, safe=""), quote(str(instance.get("framework") or "pyTorch"), safe=""), quote(str(instance.get("slug") or "default"), safe=""), quote(str(v), safe="")),
                    "slug": _safe_filename("%s_%s" % (owner, model_name)),
                },
            )
        )
    return items


def _github_headers(cfg: Dict[str, Any]) -> Dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    token = _platform_credential(cfg, "github").get("api_key") or ""
    if token:
        headers["Authorization"] = "Bearer " + token
    return headers


def _provider_github(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    headers = _github_headers(cfg)
    terms = _latin_terms(ctx["terms"], 2)
    repos: Dict[str, Dict[str, Any]] = {}
    last_error: Optional[BaseException] = None
    for term in terms:
        q = term if "yolo" in term.lower() else term + " yolo"
        try:
            response = _http_get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 8},
                headers=headers,
                timeout=(8, 16),
            )
            data = _json_response(response)
        except Exception as exc:
            last_error = exc
            continue
        for repo in (data or {}).get("items") or []:
            if not isinstance(repo, dict) or not repo.get("full_name"):
                continue
            text = " ".join([str(repo.get("full_name") or ""), str(repo.get("description") or ""), " ".join(repo.get("topics") or [])]).lower()
            if "yolo" not in text:
                continue
            repos[str(repo["full_name"])] = repo
    if last_error and not repos:
        raise ProviderError("GitHub 搜索失败：" + _safe_error(last_error))
    ordered = sorted(repos.values(), key=lambda repo: repo.get("stargazers_count") or 0, reverse=True)
    limit = 5 if _platform_credential(cfg, "github").get("api_key") else 3
    items: List[Dict[str, Any]] = []
    for repo in ordered[:limit]:
        full_name = str(repo.get("full_name") or "")
        owner = full_name.split("/", 1)[0] if "/" in full_name else ""
        branch = str(repo.get("default_branch") or "main")
        try:
            tree_response = _http_get(
                "https://api.github.com/repos/" + quote(full_name, safe="/") + "/git/trees/" + quote(branch, safe=""),
                params={"recursive": 1},
                headers=headers,
                timeout=(8, 18),
            )
            tree_data = _json_response(tree_response)
        except Exception:
            continue
        blobs = [entry for entry in ((tree_data or {}).get("tree") or []) if isinstance(entry, dict) and entry.get("type") == "blob"]
        weight_entries = [entry for entry in blobs if str(entry.get("path") or "").lower().endswith((".pt", ".pth", ".onnx"))]
        selected = _select_weight_file([str(entry.get("path")) for entry in weight_entries], (".pt", ".pth", ".onnx"))
        if not selected:
            continue
        selected_entry = next((entry for entry in weight_entries if entry.get("path") == selected), {})
        ext = os.path.splitext(selected)[1].lower()
        description = str(repo.get("description") or "")
        title = full_name
        task = _task_from_text(selected + " " + title + " " + description, "detect")
        if ext == ".pt" and task == "detect":
            compatibility = "maybe_pt"
        elif ext == ".onnx":
            compatibility = "onnx"
        else:
            compatibility = "convert"
        raw_url = "https://raw.githubusercontent.com/%s/%s/%s" % (quote(full_name, safe="/"), quote(branch, safe=""), quote(selected, safe="/"))
        filename = _safe_filename(full_name.replace("/", "__") + "__" + os.path.basename(selected))
        license_info = repo.get("license") if isinstance(repo.get("license"), dict) else {}
        items.append(
            _make_item(
                "github",
                full_name,
                title,
                str(repo.get("html_url") or ("https://github.com/" + full_name)),
                task=task,
                compatibility=compatibility,
                download_available=True,
                download_format=_infer_download_format(selected),
                description=description,
                classes=[],
                tags=[str(topic) for topic in (repo.get("topics") or [])],
                metrics={},
                stars=repo.get("stargazers_count") or 0,
                size_bytes=selected_entry.get("size") or 0,
                license_name=str(license_info.get("spdx_id") or ""),
                author=owner,
                updated_at=str(repo.get("updated_at") or ""),
                base_score=0.5,
                _download={"kind": "url", "url": raw_url, "filename": filename},
            )
        )
    return items


def _roboflow_refs(raw: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    workspace_obj = raw.get("workspace") if isinstance(raw.get("workspace"), dict) else {}
    workspace = str(workspace_obj.get("url") or workspace_obj.get("slug") or raw.get("workspace") or "")
    project = str(raw.get("project") or raw.get("slug") or "")
    url_path = urlparse(str(raw.get("url") or "")).path.strip("/")
    parts = url_path.split("/") if url_path else []
    if len(parts) >= 2:
        workspace = workspace or parts[-2]
        project = project or parts[-1]
    refs: List[str] = []
    for version in raw.get("modelVersions") or []:
        if not isinstance(version, dict):
            continue
        for key in ("version", "versionNumber", "modelVersion", "modelId"):
            value = version.get(key)
            if value is None or value == "":
                continue
            text = str(value)
            if key == "modelId" and "/" in text:
                text = text.split("/", 1)[1]
            if text not in refs:
                refs.append(text)
    for key in ("latestModelVersion", "latestVersion"):
        value = raw.get(key)
        if value is not None and str(value) not in refs:
            refs.append(str(value))
    return workspace, project, refs


def _provider_roboflow(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["cfg"]
    key = _platform_credential(cfg, "roboflow").get("api_key") or ""
    if not key:
        raise MissingKeyError("配置 Roboflow API Key 后启用该来源")
    headers = {"Authorization": "Bearer " + key}
    found: Dict[str, Dict[str, Any]] = {}
    last_error: Optional[BaseException] = None
    for term in _latin_terms(ctx["terms"], 2):
        try:
            response = _http_get(
                "https://api.roboflow.com/universe/search",
                params={
                    "q": term,
                    "model": "true",
                    "projectType": "object-detection",
                    "includeModelVersions": "true",
                    "limit": 8,
                    "page": 1,
                },
                headers=headers,
                timeout=(8, 18),
            )
            data = _json_response(response)
        except Exception as exc:
            last_error = exc
            continue
        for raw in (data or {}).get("results") or []:
            if not isinstance(raw, dict):
                continue
            workspace, project, refs = _roboflow_refs(raw)
            title = str(raw.get("name") or project or raw.get("url") or "")
            text = " ".join([
                title,
                str(raw.get("description") or ""),
                " ".join(str(tag) for tag in (raw.get("tags") or [])),
                " ".join(str(name) for name in (raw.get("classes") or [])),
                str(raw.get("modelVersions") or ""),
            ]).lower()
            if "yolo" not in text or not workspace or not project:
                continue
            source_id = "%s/%s" % (workspace, project)
            found[source_id] = _make_item(
                "roboflow",
                source_id,
                title,
                str(raw.get("url") or ("https://universe.roboflow.com/%s/%s" % (workspace, project))),
                task="detect",
                compatibility="maybe_pt",
                download_available=bool(refs),
                download_format="pt",
                download_blocked_reason="" if refs else "Roboflow 未返回可用的模型版本",
                description=str(raw.get("description") or ""),
                classes=[str(name) for name in (raw.get("classes") or [])],
                tags=[str(tag) for tag in (raw.get("tags") or [])],
                downloads=raw.get("downloads") or 0,
                stars=raw.get("stars") or 0,
                license_name=str(raw.get("license") or ""),
                author=str((raw.get("workspace") or {}).get("name") or workspace) if isinstance(raw.get("workspace"), dict) else workspace,
                updated_at=str(raw.get("updated") or ""),
                base_score=0.6,
                _download={"kind": "roboflow_pt", "workspace": workspace, "project": project, "refs": refs},
            )
    if last_error and not found:
        raise ProviderError("Roboflow Universe 搜索失败：" + _safe_error(last_error))
    return list(found.values())


_MMYOLO_DOCS = "https://mmyolo.readthedocs.io/en/latest/model_zoo.html"


def _mmyolo_catalog() -> List[Dict[str, Any]]:
    response = _http_get(_MMYOLO_DOCS, headers={"Accept": "text/html"}, timeout=(8, 22))
    document = lxml_html.fromstring(response.content)
    tables = document.xpath("//table")
    if not tables:
        raise ProviderError("MMYOLO Model Zoo 页面没有找到模型表格")
    table = tables[0]
    rows = table.xpath(".//tr")
    if len(rows) < 2:
        return []
    headers = [" ".join(cell.text_content().split()) for cell in rows[0].xpath("./th|./td")]
    result: List[Dict[str, Any]] = []
    for row in rows[1:]:
        cells = [" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td")]
        if not cells or not cells[0]:
            continue
        name = cells[0]
        if "yolo" not in name.lower():
            continue
        metric = ""
        for idx, header in enumerate(headers):
            if idx < len(cells) and "box ap" in header.lower() and "tta" not in header.lower() and cells[idx]:
                metric = cells[idx]
                break
        record: Dict[str, Any] = {"name": name, "cells": cells, "headers": headers, "metric": metric}
        result.append(record)
    return result


def _provider_mmyolo(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = _catalog_cache("mmyolo", 6 * 3600, _mmyolo_catalog)
    items: List[Dict[str, Any]] = []
    for row in rows:
        name = row["name"]
        arch = row["cells"][1] if len(row["cells"]) > 1 else ""
        size = row["cells"][2] if len(row["cells"]) > 2 else ""
        source_id = "%s|%s|%s" % (name, arch, size)
        summary = "目标检测基础权重（COCO）：%s" % name
        if row.get("metric"):
            summary += "，Box AP %s" % row["metric"]
        summary += "；需要 MMYOLO/MMEngine 或转换，不是可直接载入的 Ultralytics .pt。"
        items.append(
            _make_item(
                "mmyolo",
                source_id,
                name,
                _MMYOLO_DOCS,
                task="detect",
                compatibility="convert",
                download_available=False,
                download_format="",
                download_blocked_reason="请在 MMYOLO Model Zoo 页面下载 .pth，并通过 MMYOLO/MMEngine 推理或转换",
                description="MMYOLO Model Zoo COCO baseline",
                tags=["COCO", "MMYOLO", "基础模型"],
                classes=[],
                metrics={},
                author="OpenMMLab",
                size_bytes=0,
                summary=summary,
            )
        )
    return items


_PADDLE_DOCS = "https://github.com/PaddlePaddle/PaddleDetection"
_PADDLE_README_API = "https://api.github.com/repos/PaddlePaddle/PaddleDetection/contents/configs/ppyoloe/README.md"


def _paddle_catalog(cfg: Dict[str, str]) -> List[Dict[str, Any]]:
    response = _http_get(_PADDLE_README_API, params={"ref": "develop"}, headers=_github_headers(cfg), timeout=(8, 22))
    data = _json_response(response)
    content = base64.b64decode(data.get("content") or "").decode("utf-8", "replace")
    rows: List[Dict[str, Any]] = []
    for line in content.splitlines():
        if "PP-YOLOE+" not in line or "[model](" not in line:
            continue
        link_match = re.search(r"\[model\]\((https?://[^)]+\.pdparams)\)", line)
        if not link_match:
            continue
        link = link_match.group(1)
        if "80e_coco" not in link:
            continue
        name = line.strip().strip("|").split("|", 1)[0].strip()
        if not name:
            continue
        rows.append({"name": name, "url": link})
    return rows


def _provider_paddle(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = _catalog_cache("paddle", 6 * 3600, lambda: _paddle_catalog(ctx["cfg"]))
    items: List[Dict[str, Any]] = []
    for row in rows:
        name = row["name"]
        url = row["url"]
        source_id = "%s|%s" % (name, url)
        items.append(
            _make_item(
                "paddle",
                source_id,
                name,
                _PADDLE_DOCS + "/blob/develop/configs/ppyoloe/README.md",
                task="detect",
                compatibility="convert",
                download_available=True,
                download_format="pdparams",
                download_blocked_reason="",
                description="PaddleDetection PP-YOLOE+ COCO 预训练权重；需要 Paddle 推理或转换为 ONNX，不能直接用 Ultralytics 载入。",
                tags=["COCO", "PaddleDetection", "PP-YOLOE+"],
                classes=[],
                metrics={},
                author="PaddlePaddle",
                license_name="Apache-2.0",
                summary="目标检测基础权重（COCO）：%s；PaddleDetection 官方 PP-YOLOE+ 权重，需 Paddle 推理或转换。" % name,
                _download={"kind": "url", "url": url, "filename": os.path.basename(urlparse(url).path)},
            )
        )
    return items


_ONNX_URL = "https://github.com/onnx/models"
_ONNX_README_RAW = "https://raw.githubusercontent.com/onnx/models/main/README.md"
_ONNX_README_API = "https://api.github.com/repos/onnx/models/contents/README.md"


def _onnx_catalog(cfg: Dict[str, str]) -> List[Dict[str, Any]]:
    try:
        response = _http_get(_ONNX_README_API, headers=_github_headers(cfg), timeout=(6, 14))
        data = _json_response(response)
        content = base64.b64decode(data.get("content") or "").decode("utf-8", "replace")
    except Exception:
        response = _http_get(_ONNX_README_RAW, headers={"Accept": "text/plain"}, timeout=(6, 10))
        content = response.text
    rows: List[Dict[str, Any]] = []
    for line in content.splitlines():
        if "yolo" not in line.lower():
            continue
        match = re.search(r"\[([^\]]+)\]\((validated/[^)]+)\)", line)
        if not match:
            continue
        rows.append({"title": match.group(1), "path": match.group(2)})
    return rows


def _provider_onnx(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = _catalog_cache("onnx", 6 * 3600, lambda: _onnx_catalog(ctx["cfg"]))
    items: List[Dict[str, Any]] = []
    for row in rows:
        path = row["path"]
        items.append(
            _make_item(
                "onnx",
                path,
                row["title"],
                _ONNX_URL + "/tree/main/" + path,
                task="detect",
                compatibility="onnx",
                download_available=False,
                download_format="",
                download_blocked_reason="ONNX Model Zoo 目录页可能需要手动下载 .onnx 文件；本工具不直接托管 ONNX 权重",
                description="ONNX Model Zoo validated model: " + path,
                tags=["ONNX Model Zoo", "ONNX", "COCO", "基础模型"],
                classes=[],
                metrics={},
                author="ONNX",
                license_name="Apache-2.0",
                summary="ONNX 基础模型：%s；传统 YOLO 权重，不是 Ultralytics .pt，需使用 ONNX Runtime 或转换。本工具暂不直接下载该来源的权重。" % row["title"],
            )
        )
    return items


_NVIDIA_DOCS = "https://docs.nvidia.com/tao/archive/5.3.0/text/tao_toolkit_quick_start_guide.html"


def _provider_nvidia(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    catalog = [
        ("tao-yolov3", "YOLOv3 (NVIDIA TAO)", "NVIDIA TAO 的 YOLOv3 预训练模型，需 NGC 账号。"),
        ("tao-yolov4", "YOLOv4 (NVIDIA TAO)", "NVIDIA TAO 的 YOLOv4 预训练模型，需 NGC 账号。"),
        ("tao-yolov4-tiny", "YOLOv4 Tiny (NVIDIA TAO)", "NVIDIA TAO 的 YOLOv4 Tiny 轻量检测模型，需 NGC 账号。"),
    ]
    items: List[Dict[str, Any]] = []
    for source_id, title, description in catalog:
        items.append(
            _make_item(
                "nvidia",
                source_id,
                title,
                _NVIDIA_DOCS,
                task="detect",
                compatibility="convert",
                download_available=False,
                download_format="",
                download_blocked_reason="NVIDIA TAO 权重需要 NGC 账号/API Key，并从 NVIDIA 官方页面下载",
                description=description,
                tags=["NVIDIA", "TAO", "COCO", "基础模型"],
                classes=[],
                metrics={},
                author="NVIDIA",
                summary="NVIDIA TAO 目标检测基础模型：%s；需要 NGC/TAO 环境，权重不能直接作为 Ultralytics .pt 载入。" % title,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Search orchestration
# ---------------------------------------------------------------------------


_PROVIDER_FUNCTIONS = {
    "ultralytics": _provider_ultralytics,
    "huggingface": _provider_huggingface,
    "roboflow": _provider_roboflow,
    "modelscope": _provider_modelscope,
    "kaggle": _provider_kaggle,
    "github": _provider_github,
    "mmyolo": _provider_mmyolo,
    "paddle": _provider_paddle,
    "onnx": _provider_onnx,
    "nvidia": _provider_nvidia,
}


def _provider_status(provider_id: str, status: str, count: int, message: str, elapsed_ms: float) -> Dict[str, Any]:
    return {
        "id": provider_id,
        "label": PROVIDER_LABELS.get(provider_id, provider_id),
        "status": status,
        "count": count,
        "message": message,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def _run_provider(meta: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    provider_id = meta["id"]
    started = time.monotonic()
    try:
        items = _PROVIDER_FUNCTIONS[provider_id](ctx)
        status = "ok" if items else "empty"
        message = ""
    except MissingKeyError as exc:
        items = []
        status = "missing_key"
        message = str(exc)
    except Exception as exc:
        items = []
        status = "error"
        message = _safe_error(exc)
    elapsed = (time.monotonic() - started) * 1000.0
    if provider_id == "github" and not _platform_credential(ctx["cfg"], "github").get("api_key"):
        if status == "ok":
            status = "warn"
            message = "未配置 GitHub Token；本次仅检查前 3 个仓库，匿名 API 限额较低"
        elif status == "empty":
            message = "未找到带权重的 YOLO 仓库；匿名 GitHub API 限额较低"
    return items, _provider_status(provider_id, status, len(items), message, elapsed)


def _ai_rerank(cfg: Dict[str, Any], query: str, items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    info: Dict[str, Any] = {"used": False, "error": None}
    provider = _active_ai_provider(cfg)
    if not provider.get("api_key") or not items:
        return items, info
    candidates = items[:MAX_RESULTS]
    compact = []
    for item in candidates:
        compact.append(
            {
                "id": item["id"],
                "provider": item["provider_label"],
                "title": item["title"],
                "description": (item.get("description") or "")[:260],
                "task": item.get("task_label") or item.get("task"),
                "architecture": item.get("architecture") or "unknown",
                "classes": (item.get("classes") or [])[:10],
                "tags": (item.get("tags") or [])[:8],
                "license": item.get("license") or "",
                "download_format": item.get("download_format") or "",
                "size_bytes": item.get("size_bytes") or 0,
                "downloads": item.get("downloads") or item.get("likes") or item.get("stars") or 0,
                "can_download": bool(item.get("download_available")),
                "compatibility": item.get("compatibility_label") or "",
            }
        )
    prompt = (
        "You localize and rank public YOLO model candidates for a Chinese-speaking user's target. "
        "Use ONLY the supplied metadata. Never invent metrics, classes, datasets, licenses, or capabilities. "
        "All descriptions available to you may be in English; read them and write Chinese. "
        "Return strict JSON only: "
        '{"items":[{"id":"candidate id","relevance":0-100,"title_zh":"简短自然的中文模型名称",'
        '"summary_zh":"2-3 句中文简介"}]}. '
        "title_zh must be a product-style Chinese name describing what the model detects or its domain, "
        "for example 新鲜罗非鱼检测 for a tilapia detection model. Do not merely transliterate the English "
        "repository name, do not start with 中文：, and do not use vague titles like 目标检测模型 when the "
        "provided object/domain metadata makes the Chinese subject clear. Keep a short technical suffix only "
        "when useful. summary_zh must be natural Chinese: explain what the model is for, its subject/classes "
        "or domain, dataset or training background if stated, and its YOLO architecture together with useful "
        "metrics or download caveats when present. Do not copy English sentences verbatim. "
        "Higher relevance means the model is more likely useful for the target as a pre-labeling / fine-tuning starting point. "
        "Prefer object-detection models that can be used directly when relevance is otherwise similar. "
        "Give EVERY item both a Chinese title and a Chinese summary, even if the metadata is sparse."
    )
    try:
        content = _ai_chat(
            provider,
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Target query: " + query + "\n\nCandidates JSON:\n" + json.dumps(compact, ensure_ascii=False)},
            ],
            timeout=(8, 40),
        )
        parsed = _json_from_model_text(content) or {}
        entries = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(entries, list):
            raise RuntimeError("AI 返回的排序格式无法解析")
        by_id = {entry.get("id"): entry for entry in entries if isinstance(entry, dict) and entry.get("id")}
        if not by_id:
            raise RuntimeError("AI 没有返回有效的排序结果")
        for item in candidates:
            entry = by_id.get(item["id"])
            if not entry:
                continue
            ai_score = _as_float(entry.get("relevance"))
            title_zh = re.sub(r"^\s*(?:中文(?:名|名称|标题)?|中文名称)\s*[:：]\s*", "", str(entry.get("title_zh") or "").strip())[:72]
            summary_zh = str(entry.get("summary_zh") or "").strip()
            summary_zh = re.sub(r"^\s*中文(?:简介|摘要)?\s*[:：]\s*", "", summary_zh)[:420]
            if title_zh:
                item["title_zh"] = title_zh
            if summary_zh:
                item["summary"] = summary_zh
            if ai_score is not None:
                ai_score = max(0.0, min(100.0, ai_score))
                item["ai_score"] = round(ai_score, 1)
                item["relevance"] = int(round(0.6 * ai_score + 0.4 * float(item.get("relevance") or 0)))
            item["ai_enriched"] = True
        info["used"] = True
    except Exception as exc:
        info["error"] = _safe_error(exc)
    return items, info


def _chinese_subject(query: str) -> str:
    cleaned = _clean_query(query)
    if re.search(r"[\u3400-\u9fff]", cleaned):
        subject = re.sub(r"(?:的)?(?:目标)?(?:检测|识别|标注|分割|分类)?(?:模型|数据集|图片|图像|照片|视频)?$", "", cleaned).strip()
        subject = re.sub(r"(?:的)?(?:目标)?(?:检测|识别|标注|分割|分类)$", "", subject).strip()
        return subject[:20]
    low = cleaned.lower().strip()
    if low.startswith("yolo"):
        return ""
    for zh, values in sorted(BUILTIN_QUERY_TERMS.items(), key=lambda pair: len(pair[1]), reverse=True):
        if low == zh.lower() or low in [str(value).lower() for value in values]:
            return zh
    return ""


def _domain_subject(text: str) -> str:
    low = str(text or "").lower()
    for pattern, label in (
        (r"dead[\s_-]*fish", "死鱼"),
        (r"tilapia", "罗非鱼"),
        (r"safety[\s_-]*helmet|hard[\s_-]*hat", "安全帽"),
        (r"reflective[\s_-]*vest|safety[\s_-]*vest", "反光衣"),
        (r"traffic[\s_-]*sign|road[\s_-]*sign", "交通标志"),
        (r"license[\s_-]*plate|number[\s_-]*plate", "车牌"),
        (r"marine[\s_-]*plastic|plastic[\s_-]*debris|ocean[\s_-]*plastic", "海洋塑料垃圾"),
        (r"\bflood(?:s|ed|ing)?\b", "洪水"),
        (r"\b(?:boat|boats|marina|watercraft|vessel|ship|ships)\b", "船只"),
        (r"\b(?:car|cars|vehicle|vehicles|truck|trucks|suv|suvs|van|vans|automobile|traffic|dashcam)\b", "车辆"),
        (r"\b(?:person|persons|people|pedestrian|pedestrians|worker|workers)\b", "人员"),
        (r"\b(?:fire|flame|flames)\b", "火焰"),
        (r"\b(?:smoke)\b", "烟雾"),
        (r"\b(?:garbage|trash|waste|rubbish|litter)\b", "垃圾"),
        (r"\b(?:bottle|bottles)\b", "瓶子"),
        (r"\b(?:helmet|helmets)\b", "头盔"),
        (r"\b(?:fish|fishes|fishery|fisheries|aquaculture|seafood)\b", "鱼类"),
        (r"\b(?:bird|birds)\b", "鸟类"),
        (r"\b(?:cat|cats)\b", "猫"),
        (r"\b(?:dog|dogs)\b", "狗"),
    ):
        if re.search(pattern, low):
            return label
    return ""


def _display_subject(query: str, text: str = "", terms: Optional[Iterable[str]] = None) -> str:
    domain_subject = _domain_subject(text)
    if domain_subject:
        return domain_subject
    subject = _chinese_subject(query)
    subject = {"鱼": "鱼类", "鸟": "鸟类", "虫": "昆虫"}.get(subject, subject)
    if not subject:
        return ""
    source_text = str(text or "")
    if not source_text:
        return subject
    needles = [str(term) for term in (terms or []) if term and not re.search(r"[\u3400-\u9fff]", str(term))]
    needles.append(subject)
    return subject if any(_hits(source_text, needle) for needle in needles) else ""


def _fallback_percent_metric(description: str, key: str) -> Optional[float]:
    low = str(description or "").lower()
    if key == "mAP50":
        pattern = r"map(?:@|_)50(?!-95)[^0-9%]{0,14}(\d+(?:\.\d+)?)\s*%"
    else:
        pattern = r"map(?:@|_)50-95[^0-9%]{0,14}(\d+(?:\.\d+)?)\s*%"
    match = re.search(pattern, low)
    if not match:
        return None
    value = _as_float(match.group(1))
    if value is not None and 0 < value <= 100:
        return value
    return None


def _fallback_metric(item: Dict[str, Any], key: str) -> Optional[float]:
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
    for metric_key in (key, key.lower(), key.replace("mAP", "map"), key.replace("mAP", "map").lower()):
        value = _as_float(metrics.get(metric_key))
        if value is not None and value > 0:
            return value * 100.0 if value <= 1.0 else value
    return _fallback_percent_metric(str(item.get("description") or ""), key)


def _fallback_intro(item: Dict[str, Any], query: str, terms: Optional[Iterable[str]] = None) -> str:
    """Write a truthful Chinese introduction without requiring an AI provider.

    With an AI key the reranker writes a fuller translation of the source
    description. Without a key, this deterministic fallback still produces a
    readable introduction from the query target, architecture, task, training
    facts, dataset size and reported metrics instead of only listing labels.
    """
    architecture = item.get("architecture") or ""
    task_label = TASK_LABELS.get(item.get("task"), "目标检测")
    description = _as_clean_str(item.get("description"), 1200)
    text = " ".join([
        description,
        str(item.get("title") or ""),
        str(item.get("original_title") or ""),
        " ".join(str(tag) for tag in item.get("tags") or []),
        " ".join(str(name) for name in item.get("classes") or []),
    ]).lower()
    if not any(word in text for word in ("detect", "segment", "pose", "obb", "classif")):
        text += " " + str(item.get("task") or "detect")

    friendly = description.replace("\r", " ").replace("\n", " ")
    friendly = re.sub(r"\s+", " ", friendly).strip()
    if len(re.findall(r"[\u3400-\u9fff]", friendly)) >= 20:
        sentences = [part.strip() for part in re.split(r"(?<=[。！？!?])", friendly) if part.strip()]
        chinese = [part for part in sentences if len(re.findall(r"[\u3400-\u9fff]", part)) >= 4]
        intro = "".join(chinese[:2])[:280]
        if intro:
            if architecture and architecture.lower() not in intro.lower():
                intro = intro.rstrip("。") + "。模型基于 %s 架构。" % architecture
            return _append_compatibility(intro, item)[:460]

    subject = _display_subject(query, text, terms)
    extras: List[str] = []
    if re.search(r"\bcount(?:ing|s)?\b", text):
        extras.append("计数")
    if re.search(r"\bfresh(?:ness)?\b", text):
        extras.append("新鲜度识别")
    action = "检测" if item.get("task") in (None, "detect") else task_label
    if extras:
        action += "与" + "、".join(extras)
    qualifiers: List[str] = []
    if "grayscale" in text or "greyscale" in text:
        qualifiers.append("灰度图像")
    if "underwater" in text:
        qualifiers.append("水下场景")
    if re.search(r"\baquaculture\b|\brecirculating\s+aquaculture\b|\br\.?a\.?s\.?\b|fish farm", text):
        qualifiers.append("水产养殖场景")
    if subject:
        if qualifiers:
            lead = "这是一款面向%s的%s%s模型" % ("、".join(dict.fromkeys(qualifiers)), subject, action)
        else:
            lead = "这是一款用于%s%s的模型" % (subject, action)
    else:
        lead = "这是一款%s模型" % task_label
    first = lead + ("，基于 %s 架构。" % architecture if architecture else "。")

    training: List[str] = []
    if re.search(r"coco[- ]pretrained|pretrained (?:on|from) coco|from coco-pretrained|from coco pretrained", text):
        training.append("基于 COCO 预训练权重")
    resolution = re.search(r"\b(?:at|imgsz\s*[=:]?|image size\s*[=:]?)?\s*([3456]\d{2})\s*(?:px|pixels?)\b", text)
    if resolution:
        training.append("输入尺寸为 %s 像素" % resolution.group(1))
    epochs = re.search(r"\b(?:up to\s+)?(\d{1,4})\s*epochs?\b", text)
    if epochs:
        training.append("训练约 %s 轮" % epochs.group(1))
    sentences = [first]
    if training:
        sentences.append("训练信息：%s。" % "，".join(training))

    frames = re.search(r"([\d,]{2,})\s+(?:video\s+)?frames\b", text)
    boxes = re.search(r"([\d,]{3,})\s+(?:bounding\s+)?boxes\b", text)
    dataset_facts: List[str] = []
    if frames:
        dataset_facts.append("%s 帧" % frames.group(1))
    if boxes:
        dataset_facts.append("%s 个标注框" % boxes.group(1))
    if dataset_facts:
        sentences.append("模型说明中的训练数据包含 %s。" % "、".join(dataset_facts))
    classes_count = len(item.get("classes") or [])
    if not classes_count:
        class_match = re.search(r"\b(\d{1,3})\s+class(?:es)?\b", text)
        if class_match:
            classes_count = int(class_match.group(1))
    if classes_count:
        sentences.append("模型列出 %d 个类别。" % classes_count)
    map50 = _fallback_metric(item, "mAP50")
    map50_95 = _fallback_metric(item, "mAP50-95")
    metric_bits: List[str] = []
    if map50 is not None:
        metric_bits.append("mAP50 %.1f%%" % map50)
    if map50_95 is not None:
        metric_bits.append("mAP50-95 %.1f%%" % map50_95)
    if metric_bits:
        sentences.append("说明中记录的指标为 %s。" % "、".join(metric_bits))
    return _append_compatibility("".join(sentences), item)[:460]


def _append_compatibility(text: str, item: Dict[str, Any]) -> str:
    text = str(text or "").rstrip()
    if text and not text.endswith(("。", "！", "？", ".", "!", "?")):
        text += "。"
    if item.get("download_available") and item.get("compatibility") == "native":
        return text + "可直接载入工具用于批量预标，也可作为后续微调的起点。"
    if item.get("download_available"):
        return text + "可下载权重，用于后续转换或进一步验证。"
    return text + "当前仅有来源页面，需要到原站查看获取方式。"


def _localize_items(items: List[Dict[str, Any]], query: str, terms: Optional[Iterable[str]] = None) -> None:
    """Attach source-specific titles and Chinese summaries without requiring AI."""
    for item in items:
        source_title = _as_clean_str(
            item.get("source_title") or item.get("title") or item.get("original_title") or item.get("source_id"), 180
        )
        if source_title:
            item["source_title"] = source_title
        if not item.get("title_zh"):
            if source_title:
                # Use the actual page/card name so different websites do not all
                # collapse into the same query-derived generic title. AI, when
                # configured, may still provide a Chinese alias in title_zh.
                item["title_zh"] = source_title
            else:
                architecture = item.get("architecture") or ""
                task_label = TASK_LABELS.get(item.get("task"), "目标检测")
                item["title_zh"] = (architecture + " " if architecture else "公开") + task_label + "模型"
        if not item.get("ai_enriched"):
            item["summary"] = _fallback_intro(item, query, terms)
        # Architecture may be explicitly supplied by a provider but missing on
        # older cached objects; keep one final deterministic pass.
        if not item.get("architecture"):
            item["architecture"] = _detect_architecture(
                item.get("original_title"), item.get("title"), item.get("source_id"),
                " ".join(str(t) for t in item.get("tags") or []), item.get("description"),
            )


def search_models(query: str) -> Dict[str, Any]:
    started = time.monotonic()
    cfg = _load_config()
    cleaned, terms, ai_info = _expand_query(query, cfg)
    ctx: Dict[str, Any] = {"query": cleaned, "terms": terms, "cfg": cfg}
    results_raw: List[Dict[str, Any]] = []
    statuses: List[Dict[str, Any]] = []
    provider_kept: Dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(PROVIDER_META))) as executor:
        futures = [(meta, executor.submit(_run_provider, meta, ctx)) for meta in PROVIDER_META]
        per_provider: List[Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]] = []
        for meta, future in futures:
            items, status = future.result()
            per_provider.append((meta, items, status))
            results_raw.extend(items)
            statuses.append(status)

    finalized = _finalize_items(results_raw, terms)
    _localize_items(finalized, cleaned, terms)
    for item in finalized:
        provider_kept[item["provider"]] = provider_kept.get(item["provider"], 0) + 1
    for status in statuses:
        provider_id = status["id"]
        status["count"] = provider_kept.get(provider_id, 0)
        if status["status"] == "ok" and status["count"] == 0:
            status["status"] = "empty"

    finalized, rerank_info = _ai_rerank(cfg, cleaned, finalized)
    _localize_items(finalized, cleaned, terms)
    ai_info["rerank_used"] = bool(rerank_info.get("used"))
    if rerank_info.get("error"):
        ai_info["rerank_error"] = rerank_info["error"]
    finalized.sort(key=lambda item: (item.get("relevance", 0), item.get("score", 0)), reverse=True)
    # Keep the search truly "all-platform": reserve one slot for the best hit
    # from every source, then fill the remaining slots by overall relevance.
    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_providers = set()
    for item in finalized:
        if item["provider"] in seen_providers:
            continue
        selected.append(item)
        seen_ids.add(item["id"])
        seen_providers.add(item["provider"])
    for item in finalized:
        if len(selected) >= MAX_RESULTS:
            break
        if item["id"] in seen_ids:
            continue
        selected.append(item)
        seen_ids.add(item["id"])
    selected.sort(key=lambda item: (item.get("relevance", 0), item.get("score", 0)), reverse=True)
    finalized = selected[:MAX_RESULTS]
    for item in finalized:
        _cache_result(item)
    return {
        "ok": True,
        "query": cleaned,
        "query_en": ai_info.get("query_en") or "",
        "query_terms": terms,
        "ai": ai_info,
        "providers": statuses,
        "total_found": sum(provider_kept.values()),
        "returned": len(finalized),
        "elapsed_ms": round((time.monotonic() - started) * 1000.0),
        "results": [_public_item(item) for item in finalized],
        "default_download_path": str(_default_download_dir()),
    }


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def _prepare_target_dir(raw_target: Optional[str]) -> Path:
    text = (raw_target or "").strip().strip('"')
    if text:
        path = Path(text).expanduser()
        if not path.is_absolute():
            raise ValueError("下载路径必须填写后端这台电脑上的绝对路径")
        if path.exists() and not path.is_dir():
            raise ValueError("下载路径不是文件夹")
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()
    target = _default_download_dir()
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def _stream_to_file(
    url: str,
    destination: Path,
    headers: Optional[Dict[str, str]] = None,
    progress: Optional[Any] = None,
) -> int:
    merged = {"User-Agent": USER_AGENT}
    if headers:
        merged.update(headers)
    tmp = destination.with_name(destination.name + ".part-" + uuid.uuid4().hex[:8])
    last_error: Optional[BaseException] = None
    try:
        for attempt in range(2):
            try:
                with requests.get(url, headers=merged, stream=True, timeout=(10, 180), allow_redirects=True) as response:
                    if response.status_code >= 400:
                        raise ValueError("下载服务器返回 HTTP %s" % response.status_code)
                    length = response.headers.get("content-length")
                    total = int(length) if length and length.isdigit() else 0
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError("模型文件超过 3 GB 安全上限，已取消下载")
                    written = 0
                    if progress:
                        progress("downloading", 0, total)
                    with tmp.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            written += len(chunk)
                            if progress:
                                progress("downloading", written, total)
                            if written > MAX_DOWNLOAD_BYTES:
                                raise ValueError("模型文件超过 3 GB 安全上限，已取消下载")
                os.replace(str(tmp), str(destination))
                return written
            except Exception as exc:
                last_error = exc
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
                if attempt == 0:
                    time.sleep(0.7)
                    continue
                raise
        raise ProviderError(_safe_error(last_error or ProviderError("下载失败")))
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _resolve_hf_download(item: Dict[str, Any], cfg: Dict[str, str]) -> Dict[str, Any]:
    ref = item.get("_download") or {}
    url = str(ref.get("url") or "")
    if not url:
        raise ValueError("这个模型没有可用的下载地址")
    headers: Dict[str, str] = {}
    hf_token = _platform_credential(cfg, "huggingface").get("api_key") or ""
    if ref.get("requires_hf_token") and hf_token:
        headers["Authorization"] = "Bearer " + hf_token
    return {"url": url, "headers": headers, "filename": str(ref.get("filename") or "model.pt")}


def _resolve_platform_download(item: Dict[str, Any]) -> Dict[str, Any]:
    ref = item.get("_download") or {}
    url = "https://platform.ultralytics.com/api/models/%s/%s/%s/files" % (
        quote(str(ref.get("owner") or ""), safe=""),
        quote(str(ref.get("project") or ""), safe=""),
        quote(str(ref.get("model") or ""), safe=""),
    )
    response = _http_get(url, timeout=(8, 18))
    data = _json_response(response)
    entries = [entry for entry in (data or {}).get("files") or [] if isinstance(entry, dict) and entry.get("downloadUrl")]
    if not entries:
        raise ValueError("Ultralytics Platform 没有为该模型提供权重下载")
    chosen = next((entry for entry in entries if str(entry.get("name") or "").lower().endswith(".pt")), entries[0])
    filename = _safe_filename(str(chosen.get("name") or "model.pt"))
    filename = _safe_filename("%s__%s" % (item.get("source_id", "model").replace("/", "__"), filename))
    return {"url": str(chosen["downloadUrl"]), "headers": {}, "filename": filename}


def _resolve_modelscope_download(item: Dict[str, Any], cfg: Dict[str, str]) -> Dict[str, Any]:
    ref = item.get("_download") or {}
    owner = str(ref.get("owner") or "")
    name = str(ref.get("name") or "")
    headers = {}
    token = _platform_credential(cfg, "modelscope").get("api_key") or ""
    if token:
        headers["Authorization"] = "Bearer " + token
    api_url = "https://modelscope.cn/api/v1/models/%s/%s/repo/files" % (quote(owner, safe=""), quote(name, safe=""))
    paths: List[str] = []
    queue: List[str] = [""]
    visited: set = set()
    while queue and len(visited) < 32:
        root = queue.pop(0)
        if root in visited:
            continue
        visited.add(root)
        response = _http_get(api_url, params={"Revision": "master", "Root": root}, headers=headers, timeout=(8, 18))
        data = _json_response(response)
        entries = [entry for entry in ((data or {}).get("Data") or {}).get("Files") or [] if isinstance(entry, dict)]
        for entry in entries:
            entry_type = str(entry.get("Type") or "").lower()
            path = str(entry.get("Path") or entry.get("Name") or "")
            if not path:
                continue
            if entry_type == "tree" or str(entry.get("Mode") or "") == "16384":
                # Avoid descending indefinitely into large repositories.
                if path.count("/") < 3:
                    queue.append(path)
            else:
                paths.append(path)
    chosen = _select_weight_file(paths, (".pt", ".pth", ".onnx", ".pdparams"))
    if not chosen:
        raise ValueError("ModelScope 这个模型仓库里没有找到可下载的 .pt/.onnx 权重文件")
    url = "https://modelscope.cn/models/%s/%s/resolve/master/%s" % (quote(owner, safe=""), quote(name, safe=""), quote(chosen, safe="/"))
    filename = _safe_filename("%s__%s" % (name, os.path.basename(chosen)))
    return {"url": url, "headers": headers, "filename": filename}


def _resolve_roboflow_download(item: Dict[str, Any], cfg: Dict[str, str]) -> Dict[str, Any]:
    ref = item.get("_download") or {}
    key = _platform_credential(cfg, "roboflow").get("api_key") or ""
    if not key:
        raise ValueError("下载 Roboflow 模型需要先在 API 设置中配置 Roboflow API Key")
    workspace = str(ref.get("workspace") or "")
    project = str(ref.get("project") or "")
    candidates = [str(value) for value in (ref.get("refs") or []) if value]
    last_error = ""
    for model_ref in candidates:
        url = "https://api.roboflow.com/%s/%s/%s/ptFile" % (quote(workspace, safe=""), quote(project, safe=""), quote(model_ref, safe=""))
        try:
            response = requests.get(url, headers={"Authorization": "Bearer " + key, "User-Agent": USER_AGENT}, timeout=(8, 22))
            if response.status_code >= 400:
                last_error = "HTTP %s" % response.status_code
                continue
            data = response.json()
            weights_url = data.get("weightsUrl") if isinstance(data, dict) else ""
            if weights_url:
                filename = _safe_filename("%s_%s_%s.pt" % (workspace, project, model_ref))
                return {"url": str(weights_url), "headers": {}, "filename": filename}
        except Exception as exc:
            last_error = _safe_error(exc)
            continue
    raise ValueError("Roboflow 没有返回可用的 .pt 权重地址" + ("：" + last_error if last_error else "；请确认模型存在且当前 API Key 可下载"))


def _resolve_download(item: Dict[str, Any], cfg: Dict[str, str]) -> Dict[str, Any]:
    provider = item.get("provider")
    if provider == "ultralytics":
        return _resolve_platform_download(item)
    if provider == "huggingface":
        return _resolve_hf_download(item, cfg)
    if provider == "modelscope":
        return _resolve_modelscope_download(item, cfg)
    if provider == "roboflow":
        return _resolve_roboflow_download(item, cfg)
    ref = item.get("_download") or {}
    kind = ref.get("kind")
    if kind == "url":
        url = str(ref.get("url") or "")
        if not url:
            raise ValueError("这个模型没有可用的下载地址")
        return {"url": url, "headers": {}, "filename": str(ref.get("filename") or "model.pt")}
    raise ValueError("该来源暂不支持直接下载")


def _is_safe_tar_member(member: tarfile.TarInfo) -> bool:
    name = member.name.replace("\\", "/")
    if name.startswith("/") or name.startswith("../") or "/../" in name or name == "..":
        return False
    return member.isfile()


def _extract_kaggle_archive(archive_path: Path, target_dir: Path, slug: str) -> Dict[str, Any]:
    normalized_slug = _safe_filename(slug or "kaggle_model", "kaggle_model", 80)
    try:
        archive = tarfile.open(str(archive_path), "r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ValueError("下载的 Kaggle 模型包无法解压：" + _safe_error(exc))
    with archive:
        members = [member for member in archive.getmembers() if _is_safe_tar_member(member)]
        weight_members = [
            member for member in members
            if member.name.lower().endswith((".pt", ".pth", ".onnx", ".pdparams"))
        ]
        if not weight_members:
            raise ValueError("Kaggle 模型包中没有找到 .pt/.pth/.onnx/.pdparams 权重文件")
        candidates = [member.name for member in weight_members]
        primary_name = _select_weight_file(candidates, (".pt", ".pth", ".onnx", ".pdparams")) or candidates[0]
        if len(weight_members) == 1:
            member = weight_members[0]
            destination = _unique_path(target_dir, normalized_slug + "__" + os.path.basename(member.name))
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("无法读取 Kaggle 权重文件")
            part = destination.with_name(destination.name + ".part-" + uuid.uuid4().hex[:8])
            try:
                with part.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                os.replace(str(part), str(destination))
            finally:
                source.close()
                try:
                    if part.exists():
                        part.unlink()
                except OSError:
                    pass
            return {"saved_path": str(destination), "primary_path": str(destination), "files": [str(destination)], "bytes": destination.stat().st_size}
        folder = target_dir / (normalized_slug + "_weights")
        counter = 2
        while folder.exists():
            folder = target_dir / ("%s_weights_%d" % (normalized_slug, counter))
            counter += 1
        folder.mkdir(parents=True, exist_ok=True)
        saved: List[str] = []
        primary_saved = ""
        used_names = set()
        for member in weight_members:
            base = _safe_filename(os.path.basename(member.name), "weights.bin")
            if base in used_names:
                stem, suffix = os.path.splitext(base)
                idx = 2
                while "%s_%d%s" % (stem, idx, suffix) in used_names:
                    idx += 1
                base = "%s_%d%s" % (stem, idx, suffix)
            used_names.add(base)
            destination = folder / base
            source = archive.extractfile(member)
            if source is None:
                continue
            try:
                with destination.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
            finally:
                source.close()
            saved.append(str(destination))
            if member.name == primary_name:
                primary_saved = str(destination)
        if not saved:
            raise ValueError(" Kaggle 模型包中没有可读取的权重文件")
        return {
            "saved_path": str(folder),
            "primary_path": primary_saved or saved[0],
            "files": saved,
            "bytes": sum(Path(path).stat().st_size for path in saved),
        }


def _download_kaggle_archive(
    item: Dict[str, Any],
    target_dir: Path,
    cfg: Dict[str, str],
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    ref = item.get("_download") or {}
    url = str(ref.get("url") or "")
    if not url:
        raise ValueError("这个 Kaggle 模型没有可用的下载地址")
    headers = _kaggle_headers(cfg)
    with tempfile.TemporaryDirectory(prefix="studio_kaggle_model_") as temp_dir:
        archive_path = Path(temp_dir) / "model.tar.gz"
        _stream_to_file(url, archive_path, headers, progress=progress)
        if progress:
            progress("extracting", archive_path.stat().st_size, archive_path.stat().st_size)
        return _extract_kaggle_archive(archive_path, target_dir, str(ref.get("slug") or "kaggle_model"))


def download_result(result_id: str, target_dir: Optional[str] = None, progress: Optional[Any] = None) -> Dict[str, Any]:
    if not result_id:
        raise ValueError("缺少模型结果 ID，请重新搜索后再下载")
    with _CACHE_LOCK:
        cached = _RESULT_CACHE.get(result_id)
        if not cached or cached.get("expires", 0) <= _now():
            _RESULT_CACHE.pop(result_id, None)
            raise ValueError("搜索结果已过期，请重新搜索后再下载")
        item = cached["item"]
    if not item.get("download_available"):
        raise ValueError(item.get("download_blocked_reason") or "这个来源没有可直接下载的权重，请打开来源页面")
    cfg = _load_config()
    directory = _prepare_target_dir(target_dir)
    try:
        if item.get("provider") == "kaggle":
            result = _download_kaggle_archive(item, directory, cfg, progress=progress)
        else:
            spec = _resolve_download(item, cfg)
            filename = _safe_filename(str(spec.get("filename") or "model.pt"), "model.pt")
            destination = _unique_path(directory, filename)
            written = _stream_to_file(str(spec["url"]), destination, spec.get("headers"), progress=progress)
            result = {"saved_path": str(destination), "primary_path": str(destination), "files": [str(destination)], "bytes": written}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("下载失败：" + _safe_error(exc))
    result.update(
        {
            "ok": True,
            "result_id": result_id,
            "provider": item.get("provider"),
            "provider_label": item.get("provider_label"),
            "title": item.get("title"),
            "path": result["saved_path"],
            "folder": str(Path(result["saved_path"]).parent) if Path(result["saved_path"]).is_file() else result["saved_path"],
            "message": "模型下载完成",
        }
    )
    return result


# ---------------------------------------------------------------------------
# Background download tasks with byte-level progress
# ---------------------------------------------------------------------------

_DOWNLOAD_TASKS: Dict[str, Dict[str, Any]] = {}
_DOWNLOAD_TASKS_LOCK = threading.RLock()
DOWNLOAD_TASK_TTL_SECONDS = 3600


def _prune_download_tasks() -> None:
    cutoff = _now() - DOWNLOAD_TASK_TTL_SECONDS
    with _DOWNLOAD_TASKS_LOCK:
        expired = [
            task_id for task_id, task in _DOWNLOAD_TASKS.items()
            if task.get("updated_at", 0) < cutoff
        ]
        for task_id in expired:
            _DOWNLOAD_TASKS.pop(task_id, None)
        if len(_DOWNLOAD_TASKS) > 120:
            finished = sorted(
                (task for task in _DOWNLOAD_TASKS.values() if task.get("status") in ("done", "error")),
                key=lambda task: task.get("updated_at", 0),
            )
            for task in finished[:max(0, len(_DOWNLOAD_TASKS) - 100)]:
                _DOWNLOAD_TASKS.pop(task.get("task_id"), None)


def _public_download_task(task: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task_id": task.get("task_id"),
        "result_id": task.get("result_id"),
        "status": task.get("status"),
        "percent": task.get("percent", 0),
        "downloaded": task.get("downloaded", 0),
        "total": task.get("total", 0),
        "message": task.get("message", ""),
        "error": task.get("error", ""),
        "result": task.get("result"),
        "created_at": task.get("created_at", 0),
        "updated_at": task.get("updated_at", 0),
    }


def get_download_task(task_id: str) -> Optional[Dict[str, Any]]:
    _prune_download_tasks()
    with _DOWNLOAD_TASKS_LOCK:
        task = _DOWNLOAD_TASKS.get(str(task_id or ""))
        return _public_download_task(task) if task else None


def start_download_task(result_id: str, target_dir: Optional[str] = None) -> Dict[str, Any]:
    _prune_download_tasks()
    task_id = "dl_" + uuid.uuid4().hex
    now = _now()
    task: Dict[str, Any] = {
        "task_id": task_id,
        "result_id": result_id,
        "status": "queued",
        "percent": 0,
        "downloaded": 0,
        "total": 0,
        "message": "准备下载…",
        "error": "",
        "result": None,
        "created_at": now,
        "updated_at": now,
    }
    with _DOWNLOAD_TASKS_LOCK:
        _DOWNLOAD_TASKS[task_id] = task

    def on_progress(stage: str, downloaded: int, total: int) -> None:
        with _DOWNLOAD_TASKS_LOCK:
            current = _DOWNLOAD_TASKS.get(task_id)
            if not current:
                return
            current["downloaded"] = max(0, int(downloaded or 0))
            current["total"] = max(0, int(total or 0))
            current["status"] = stage
            if stage == "extracting":
                current["message"] = "下载完成，正在解压模型包…"
            elif current["total"] > 0:
                current["percent"] = max(0, min(100, int(current["downloaded"] * 100 / current["total"])))
                current["message"] = "正在下载模型权重…"
            else:
                current["percent"] = 0
                current["message"] = "正在下载模型权重…"
            current["updated_at"] = _now()

    def worker() -> None:
        try:
            result = download_result(result_id, target_dir, progress=on_progress)
            with _DOWNLOAD_TASKS_LOCK:
                current = _DOWNLOAD_TASKS.get(task_id)
                if current is not None:
                    current.update(
                        {
                            "status": "done",
                            "percent": 100,
                            "downloaded": int(result.get("bytes") or current.get("downloaded") or 0),
                            "total": int(current.get("total") or result.get("bytes") or 0),
                            "message": "下载完成",
                            "result": result,
                            "updated_at": _now(),
                        }
                    )
        except Exception as exc:
            with _DOWNLOAD_TASKS_LOCK:
                current = _DOWNLOAD_TASKS.get(task_id)
                if current is not None:
                    current.update(
                        {
                            "status": "error",
                            "message": "下载失败",
                            "error": _safe_error(exc),
                            "updated_at": _now(),
                        }
                    )

    thread = threading.Thread(target=worker, name="model-download-" + task_id[-8:], daemon=True)
    thread.start()
    with _DOWNLOAD_TASKS_LOCK:
        return _public_download_task(task)
