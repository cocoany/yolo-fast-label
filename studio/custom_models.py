from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config, store


_ARCH_RE = re.compile(r"yolo(26|11|v8)([nsmxl])", re.IGNORECASE)
_META_SUFFIX = ".meta.json"


def _architecture_from_text(text: Any) -> Optional[str]:
    if not text:
        return None
    name = Path(str(text).replace("\\", "/")).name
    match = _ARCH_RE.search(name)
    if not match:
        return None
    key = "yolo%s%s.pt" % (match.group(1).lower(), match.group(2).lower())
    return key if key in config.AVAILABLE_WEIGHTS else None


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        import torch

        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(str(path), map_location="cpu")
        return ckpt if isinstance(ckpt, dict) else {}
    except Exception:
        return {}


def _detect_architecture(path: Path, ckpt: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    sidecar = path.with_name(path.stem + _META_SUFFIX)
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            base = meta.get("base_model")
            if base in config.AVAILABLE_WEIGHTS:
                return base, config.AVAILABLE_WEIGHTS[base]["label"], "随模型保存的元数据"
        except Exception:
            pass
    texts: List[Tuple[str, str]] = []
    train_args = ckpt.get("train_args") if isinstance(ckpt.get("train_args"), dict) else {}
    if train_args.get("model"):
        texts.append(("train_args.model", str(train_args["model"])))
    model = ckpt.get("model")
    model_yaml = getattr(model, "yaml", None) if model is not None else None
    if isinstance(model_yaml, dict) and model_yaml.get("yaml_file"):
        texts.append(("model.yaml", str(model_yaml["yaml_file"])))
    found: Dict[str, List[str]] = {}
    for source, text in texts:
        key = _architecture_from_text(text)
        if key:
            found.setdefault(key, []).append(source)
    if len(found) == 1:
        key = next(iter(found))
        return (
            key,
            config.AVAILABLE_WEIGHTS[key]["label"],
            "自动识别（%s）" % " / ".join(found[key]),
        )
    return None, None, None


def _load_names_and_validate(path: Path) -> List[str]:
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
    except Exception as exc:
        raise ValueError("无法加载这个模型文件（需要 Ultralytics 兼容的检测权重）：%s" % exc)
    task = getattr(model, "task", None)
    if task and task != "detect":
        raise ValueError("批量预标只支持目标检测权重，当前模型任务为：%s" % task)
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        ordered = [str(v) for _, v in sorted(names.items(), key=lambda item: int(item[0]))]
    elif isinstance(names, (list, tuple)):
        ordered = [str(v) for v in names]
    else:
        ordered = []
    if not ordered:
        raise ValueError("这个模型没有可用的类别名称（names），无法用于预标")
    return ordered


def inspect_custom_model(project_id: str, raw_path: str) -> Dict[str, Any]:
    path_text = (raw_path or "").strip().strip('"')
    if not path_text:
        raise ValueError("请选择自定义模型文件")
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        raise ValueError("请选择绝对路径的模型文件")
    if not path.exists() or not path.is_file():
        raise ValueError("模型文件不存在：%s" % raw_path)
    if path.suffix.lower() != ".pt":
        raise ValueError("自定义模型只支持 Ultralytics 的 .pt 权重文件")
    ckpt = _load_checkpoint(path)
    architecture, architecture_label, architecture_source = _detect_architecture(path, ckpt)
    class_names = _load_names_and_validate(path)
    project_names = {c["name"].casefold() for c in store.list_classes(project_id)}
    missing = [name for name in class_names if name.casefold() not in project_names]
    train_args = ckpt.get("train_args") if isinstance(ckpt.get("train_args"), dict) else {}
    try:
        imgsz = int(train_args.get("imgsz") or 640)
    except Exception:
        imgsz = 640
    if not (128 <= imgsz <= 2048):
        imgsz = 640
    return {
        "path": str(path.resolve()),
        "file_name": path.name,
        "model_name": path.stem,
        "task": "detect",
        "architecture": architecture,
        "architecture_label": architecture_label,
        "architecture_source": architecture_source,
        "architecture_detected": bool(architecture),
        "needs_architecture": not bool(architecture),
        "architecture_options": [
            {"id": key, "label": info["label"]} for key, info in config.AVAILABLE_WEIGHTS.items()
        ],
        "class_names": class_names,
        "class_count": len(class_names),
        "missing_classes": missing,
        "imgsz": imgsz,
    }


def register_custom_model(project_id: str, raw_path: str, architecture: Optional[str] = None) -> Dict[str, Any]:
    info = inspect_custom_model(project_id, raw_path)
    chosen = info["architecture"]
    source = info["architecture_source"]
    if architecture:
        if architecture not in config.AVAILABLE_WEIGHTS:
            raise ValueError("未知的基础架构选项")
        chosen = architecture
        source = "手动选择"
    if not chosen:
        raise ValueError("无法自动识别这个权重基于哪个模型训练，请选择基础架构后再载入")
    arch_label = config.AVAILABLE_WEIGHTS[chosen]["label"]
    project_id_exists = store.get_project(project_id)
    if not project_id_exists:
        raise ValueError("项目不存在")

    added_classes: List[str] = []
    name_to_key = {c["name"].casefold(): c["key"] for c in store.list_classes(project_id)}
    for name in info["class_names"]:
        folded = name.casefold()
        if folded in name_to_key:
            continue
        add_name = (name.strip() or "未命名类别")[:40]
        if add_name.casefold() in name_to_key:
            name_to_key[folded] = name_to_key[add_name.casefold()]
            continue
        try:
            created = store.add_class(project_id, add_name)
            name_to_key[created["name"].casefold()] = created["key"]
            name_to_key[folded] = created["key"]
            added_classes.append(created["name"])
        except ValueError:
            refreshed = {c["name"].casefold(): c["key"] for c in store.list_classes(project_id)}
            if add_name.casefold() in refreshed:
                name_to_key[folded] = refreshed[add_name.casefold()]
            else:
                raise ValueError("无法创建模型类别“%s”" % add_name)
    class_keys = []
    for name in info["class_names"]:
        key = name_to_key.get(name.casefold())
        if not key:
            raise ValueError("模型类别“%s”无法映射到当前项目" % name)
        class_keys.append(key)

    source_path = Path(info["path"])
    ext_id = "x_" + uuid.uuid4().hex[:12]
    folder = config.project_dir(project_id) / "external_models"
    folder.mkdir(parents=True, exist_ok=True)
    stored_path = folder / (ext_id + ".pt")
    shutil.copy2(str(source_path), str(stored_path))
    sidecar = source_path.with_name(source_path.stem + _META_SUFFIX)
    if sidecar.is_file():
        try:
            shutil.copy2(str(sidecar), str(folder / (ext_id + _META_SUFFIX)))
        except OSError:
            pass
    record = {
        "id": ext_id,
        "name": ("%s · %s" % (arch_label, info["model_name"]))[:80],
        "path": str(stored_path.resolve()),
        "architecture": chosen,
        "architecture_label": arch_label,
        "architecture_source": source if (info["architecture"] == chosen) or architecture else source,
        "classes": class_keys,
        "class_names": info["class_names"],
        "config": {
            "source": "custom",
            "source_path": str(source_path),
            "imgsz": info["imgsz"],
            "architecture": chosen,
            "architecture_label": arch_label,
            "architecture_source": source,
        },
        "created_at": store.now_iso(),
    }
    store.insert_external_model(project_id, record)
    model = store.get_external_model(project_id, ext_id) or record
    return {
        "model": model,
        "added_classes": added_classes,
        "classes": store.list_classes(project_id),
        "detected": info,
        "manual_architecture": bool(architecture and not info["architecture"]),
    }
