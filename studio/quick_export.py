from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import exporter, store


FORMATS = {"txt", "xml", "json"}
MANIFEST_NAME = "autosave_manifest.json"
CLASS_FILE_NAMES = ("class.txt", "classes.txt")


def get_config(project_id: str) -> Dict[str, Any]:
    raw = store.get_setting(project_id, "quick_export")
    if not isinstance(raw, dict):
        raw = {}
    fmt = str(raw.get("format") or "txt").lower()
    if fmt not in FORMATS:
        fmt = "txt"
    path = str(raw.get("path") or "")
    return {"path": path, "format": fmt, "enabled": bool(path)}


def set_config(project_id: str, raw_path: str, fmt: str) -> Dict[str, Any]:
    fmt = (fmt or "txt").lower()
    if fmt not in FORMATS:
        raise ValueError("自动保存类型只支持 txt、xml 或 json")
    path_text = str(raw_path or "").strip().strip('"')
    if path_text:
        folder = Path(path_text).expanduser()
        if not folder.is_absolute():
            raise ValueError("请填写绝对路径，例如 D:\\dataset\\labels")
        if folder.exists() and not folder.is_dir():
            raise ValueError("自动保存路径不是文件夹")
        folder.mkdir(parents=True, exist_ok=True)
        path_text = str(folder.resolve())
    store.set_setting(project_id, "quick_export", {"path": path_text, "format": fmt})
    if path_text:
        write_class_files(project_id)
    return get_config(project_id)


def _safe_stem(filename: str) -> str:
    # 与正式导出共用同一套命名规则：标注文件主干 = 原图文件名主干。
    return exporter.annotation_stem(filename)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.parent / ("." + path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_class_files(folder: Path, classes: List[Dict[str, Any]]) -> None:
    lines = [" ".join(str(cls.get("name", "")).splitlines()).strip() for cls in classes]
    text = "\n".join(lines) + ("\n" if lines else "")
    for name in CLASS_FILE_NAMES:
        _write_atomic(folder / name, text.encode("utf-8"))


def write_class_files(project_id: str) -> Optional[Dict[str, Any]]:
    """Keep class.txt / classes.txt in the auto-save folder in sync with the project."""
    config = get_config(project_id)
    if not config["path"]:
        return None
    folder = Path(config["path"])
    folder.mkdir(parents=True, exist_ok=True)
    classes = store.list_classes(project_id)
    _write_class_files(folder, classes)
    return {
        "folder": str(folder),
        "files": [str(folder / name) for name in CLASS_FILE_NAMES],
        "class_count": len(classes),
    }


def _load_manifest(folder: Path) -> Dict[str, Any]:
    target = folder / MANIFEST_NAME
    if not target.exists():
        return {"items": {}}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("bad manifest")
        if not isinstance(data.get("items"), dict):
            data["items"] = {}
        return data
    except Exception:
        return {"items": {}}


def _quick_filename(image: Dict[str, Any], fmt: str, items: Dict[str, Any]) -> str:
    stem = _safe_stem(image["filename"])
    # Keep deterministic original-name output. If another image already owns the
    # same output name in this folder manifest, append a short id to avoid overwrite.
    ext = exporter.EXPORT_FORMATS[fmt]["ext"]
    def owned_by_other(candidate: str) -> bool:
        return any(
            other_id != image["id"] and str(entry.get("file", "")).lower() == candidate.lower()
            for other_id, entry in items.items()
        )

    candidate = stem + ext
    if owned_by_other(candidate):
        image_id = image["id"]
        length = min(6, len(image_id))
        candidate = "%s_%s%s" % (stem, image_id[-length:], ext)
        while owned_by_other(candidate) and length < len(image_id):
            length = min(len(image_id), length + 3)
            candidate = "%s_%s%s" % (stem, image_id[-length:], ext)
        while owned_by_other(candidate):
            stem += "x"
            candidate = stem + ext
    return candidate


def _remove_if_inside(folder: Path, filename: str) -> None:
    if not filename:
        return
    try:
        target = (folder / Path(filename).name).resolve()
        if target.parent == folder.resolve() and target.exists():
            target.unlink()
    except OSError:
        pass


def sync_image(project_id: str, image_id: str) -> Dict[str, Any]:
    """Incrementally write one image's annotation file into the project's chosen folder."""
    config = get_config(project_id)
    if not config["path"]:
        return {"enabled": False, "written": False, "image_id": image_id}
    fmt = config["format"]
    folder = Path(config["path"])
    if folder.exists() and not folder.is_dir():
        raise ValueError("自动保存路径不是文件夹")
    folder.mkdir(parents=True, exist_ok=True)
    project = store.get_project(project_id)
    image = store.get_image(project_id, image_id)
    if not project or not image:
        raise ValueError("图片不存在")
    classes = store.list_classes(project_id)
    _write_class_files(folder, classes)
    class_entries = [
        {"index": i, "key": c["key"], "name": c["name"]} for i, c in enumerate(classes)
    ]
    manifest = _load_manifest(folder)
    items = manifest["items"]
    previous = items.get(image_id) or {}
    now = store.now_iso()

    if image["status"] == "unlabeled":
        removed = None
        if previous:
            removed = previous.get("file")
            _remove_if_inside(folder, removed)
            items.pop(image_id, None)
        manifest.update(
            {
                "project_id": project_id,
                "project": project["name"],
                "format": fmt,
                "classes": class_entries,
                "updated_at": now,
            }
        )
        _write_atomic(folder / MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        return {
            "enabled": True,
            "written": False,
            "skipped": "unlabeled",
            "image_id": image_id,
            "path": config["path"],
            "format": fmt,
            "removed": removed,
        }

    filename = _quick_filename(image, fmt, items)
    target = folder / filename
    mapping = {c["key"]: i for i, c in enumerate(classes)}
    boxes = image.get("boxes", [])
    if fmt == "txt":
        lines = []
        for box in boxes:
            key = box.get("class_id")
            if key in mapping:
                lines.append(exporter._yolo_line(mapping[key], box))
        text = "\n".join(lines) + ("\n" if lines else "")
        _write_atomic(target, text.encode("utf-8"))
    elif fmt == "xml":
        by_key = {c["key"]: c for c in classes}
        _write_atomic(target, exporter._build_voc_xml(image, boxes, by_key))
    else:
        doc = exporter._coco_document(
            project, [image], classes, mapping, "draft" if image["status"] == "draft" else "confirmed"
        )
        _write_atomic(target, json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8"))

    previous_file = previous.get("file")
    if previous_file and previous_file != filename:
        _remove_if_inside(folder, previous_file)
    items[image_id] = {
        "file": filename,
        "image": image["filename"],
        "format": fmt,
        "status": image["status"],
        "source": image["source"],
        "boxes": image["box_count"],
        "updated_at": now,
    }
    manifest.update(
        {
            "project_id": project_id,
            "project": project["name"],
            "format": fmt,
            "classes": class_entries,
            "updated_at": now,
            "items": items,
        }
    )
    _write_atomic(folder / MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    return {
        "enabled": True,
        "written": True,
        "image_id": image_id,
        "file": str(target),
        "filename": filename,
        "path": config["path"],
        "format": fmt,
        "status": image["status"],
        "updated_at": now,
    }
