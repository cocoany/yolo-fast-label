from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config, store


SUPPORTED_FORMATS = ("txt", "xml", "json")
IGNORED_TXT_NAMES = {"classes.txt", "class.txt", "readme.txt", "not_ready.txt"}
MANIFEST_NAMES = ("manifest.json", "autosave_manifest.json")


def _clean_box(x: float, y: float, w: float, h: float) -> Optional[Tuple[float, float, float, float]]:
    x1, x2 = max(0.0, x - w / 2), min(1.0, x + w / 2)
    y1, y2 = max(0.0, y - h / 2), min(1.0, y + h / 2)
    nw, nh = x2 - x1, y2 - y1
    if nw < 0.001 or nh < 0.001:
        return None
    return round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(nw, 6), round(nh, 6)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _find_manifest(root: Path) -> Optional[Dict[str, Any]]:
    current = root if root.is_dir() else root.parent
    candidates = [current] + list(current.parents)[:3]
    for folder in candidates:
        for name in MANIFEST_NAMES:
            path = folder / name
            if path.is_file():
                try:
                    data = _read_json(path)
                    if isinstance(data, dict):
                        return data
                except Exception:
                    continue
    return None


def _manifest_lookup(manifest: Optional[Dict[str, Any]]):
    if not manifest:
        return lambda image: None
    entries: List[Tuple[Optional[str], Dict[str, Any]]] = []
    images = manifest.get("images")
    if isinstance(images, list):
        for entry in images:
            if isinstance(entry, dict):
                entries.append((entry.get("id"), entry))
    items = manifest.get("items")
    if isinstance(items, dict):
        for key, entry in items.items():
            if isinstance(entry, dict):
                entries.append((key, entry))
    by_id: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    by_stem: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for key, entry in entries:
        if key:
            by_id[str(key).lower()] = entry
        if entry.get("id"):
            by_id[str(entry["id"]).lower()] = entry
        name = entry.get("filename") or entry.get("image")
        if name:
            base = Path(str(name)).name.lower()
            by_name[base] = entry
            by_stem[Path(base).stem].append(entry)

    def lookup(image: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        entry = by_id.get(str(image["id"]).lower())
        if entry:
            return entry
        base = Path(image["filename"]).name.lower()
        entry = by_name.get(base)
        if entry:
            return entry
        candidates = by_stem.get(Path(base).stem, [])
        return candidates[0] if len(candidates) == 1 else None

    return lookup


def _manifest_filenames_by_id(manifest: Optional[Dict[str, Any]]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not manifest:
        return result
    for entry in manifest.get("images", []) if isinstance(manifest.get("images"), list) else []:
        if isinstance(entry, dict) and entry.get("id") and (entry.get("filename") or entry.get("image")):
            result[str(entry["id"]).lower()] = str(entry.get("filename") or entry.get("image"))
    items = manifest.get("items") if isinstance(manifest.get("items"), dict) else {}
    for key, entry in items.items():
        if isinstance(entry, dict) and (entry.get("filename") or entry.get("image")):
            result[str(key).lower()] = str(entry.get("filename") or entry.get("image"))
    return result


def _looks_like_coco(path: Path) -> bool:
    try:
        data = _read_json(path)
        return (
            isinstance(data, dict)
            and isinstance(data.get("images"), list)
            and isinstance(data.get("categories"), list)
            and isinstance(data.get("annotations", []), list)
        )
    except Exception:
        return False


def _detect_format(root: Path, requested: str, manifest: Optional[Dict[str, Any]], explicit_file: Optional[Path]) -> str:
    requested = (requested or "auto").lower()
    if requested != "auto":
        if requested not in SUPPORTED_FORMATS:
            raise ValueError("导入格式只支持 auto、txt、xml 或 json")
        return requested
    if explicit_file is not None:
        ext = explicit_file.suffix.lower().lstrip(".")
        if ext in SUPPORTED_FORMATS:
            return ext
        raise ValueError("只能导入 TXT、XML 或 JSON 标注文件")
    manifest_fmt = str((manifest or {}).get("format") or "").lower()
    files = [p for p in root.rglob("*") if p.is_file()]
    if manifest_fmt in SUPPORTED_FORMATS:
        if manifest_fmt == "json":
            if any(p.suffix.lower() == ".json" and p.name.lower() not in MANIFEST_NAMES and _looks_like_coco(p) for p in files):
                return "json"
        elif any(p.suffix.lower() == "." + manifest_fmt for p in files):
            return manifest_fmt
    if any(p.suffix.lower() == ".txt" and p.name.lower() not in IGNORED_TXT_NAMES for p in files):
        return "txt"
    if any(p.suffix.lower() == ".xml" for p in files):
        return "xml"
    if any(p.suffix.lower() == ".json" and p.name.lower() not in MANIFEST_NAMES and _looks_like_coco(p) for p in files):
        return "json"
    raise ValueError("这个文件夹里没有找到可识别的 TXT / XML / JSON 标注文件")


def _find_classes_file(root: Path) -> Optional[Path]:
    current = root if root.is_dir() else root.parent
    folders = [current] + list(current.parents)[:3]
    for folder in folders:
        for name in ("classes.txt", "class.txt"):
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def _read_class_names(path: Optional[Path]) -> List[str]:
    if not path:
        return []
    try:
        return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except Exception:
        return []


def _build_image_lookup(project_id: str):
    with store.db() as conn:
        rows = conn.execute(
            "SELECT id, filename, width, height, status, box_count, split FROM images WHERE project_id = ?",
            (project_id,),
        ).fetchall()
    rows = [dict(r) for r in rows]
    by_id = {str(r["id"]).lower(): r for r in rows}
    by_name = {Path(r["filename"]).name.lower(): r for r in rows}
    by_stem: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stem[Path(row["filename"]).stem.lower()].append(row)

    def match(explicit_id: Optional[str] = None, filename: Optional[str] = None, file_stem: Optional[str] = None):
        if explicit_id and str(explicit_id).lower() in by_id:
            return by_id[str(explicit_id).lower()]
        if filename:
            base = Path(str(filename)).name.lower()
            if base in by_name:
                return by_name[base]
            file_stem = Path(base).stem
        if file_stem:
            stem = str(file_stem).lower()
            if stem in by_id:
                return by_id[stem]
            candidates = by_stem.get(stem, [])
            if len(candidates) == 1:
                return candidates[0]
        return None

    return match


def _parse_txt(
    root: Path, explicit_file: Optional[Path], project_id: str
) -> Tuple[List[Dict[str, Any]], int, int, List[str]]:
    classes_file = _find_classes_file(root)
    class_names = _read_class_names(classes_file)
    project_classes = store.list_classes(project_id)
    if not class_names:
        manifest = _find_manifest(root) or {}
        entries = manifest.get("classes") if isinstance(manifest.get("classes"), list) else []
        if entries:
            try:
                entries = sorted(entries, key=lambda item: int(item.get("index", 0)))
            except Exception:
                pass
            class_names = [str(item.get("name")) for item in entries if isinstance(item, dict) and item.get("name")]
    if not class_names:
        class_names = [c["name"] for c in project_classes]
    used_names = {name.casefold() for name in class_names}
    generated_defaults: List[str] = []

    def class_name_for_index(index: int) -> str:
        while len(class_names) <= index:
            base = "类别%d" % (len(class_names) + 1)
            candidate = base
            suffix = 2
            while candidate.casefold() in used_names:
                candidate = "%s_%d" % (base, suffix)
                suffix += 1
            class_names.append(candidate)
            used_names.add(candidate.casefold())
            generated_defaults.append(candidate)
        return class_names[index]

    files = [explicit_file] if explicit_file else [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() == ".txt" and p.name.lower() not in IGNORED_TXT_NAMES
    ]
    files = [p for p in files if p]
    match = _build_image_lookup(project_id)
    manifest = _find_manifest(root)
    names_by_source_id = _manifest_filenames_by_id(manifest)
    records: List[Dict[str, Any]] = []
    unmatched = 0
    bad_lines = 0
    warnings: List[str] = []
    for path in files:
        image = match(file_stem=path.stem)
        if not image:
            source_name = names_by_source_id.get(path.stem.lower())
            if source_name:
                image = match(filename=source_name)
        if not image:
            unmatched += 1
            continue
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except Exception as exc:
            warnings.append("%s：读取失败（%s）" % (path.name, exc))
            continue
        boxes = []
        bad_here = 0
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                bad_here += 1
                continue
            try:
                cls_idx = int(float(parts[0]))
                x, y, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except Exception:
                bad_here += 1
                continue
            if cls_idx < 0 or cls_idx > 999:
                bad_here += 1
                continue
            cleaned = _clean_box(x, y, w, h)
            if not cleaned:
                bad_here += 1
                continue
            boxes.append(
                {
                    "class_name": class_name_for_index(cls_idx),
                    **dict(zip(("x", "y", "w", "h"), cleaned)),
                }
            )
        bad_lines += bad_here
        if bad_here and raw.strip():
            warnings.append("%s：跳过 %d 行无效标注" % (path.name, bad_here))
        records.append({"image": image, "boxes": boxes, "file": path.name})
    if bad_lines:
        warnings.append("TXT 标注共跳过 %d 行无效内容" % bad_lines)
    if generated_defaults:
        warnings.append("未找到类别表，已使用默认类别名：" + "、".join(generated_defaults))
    return records, unmatched, len(files), warnings


def _parse_xml(
    root: Path, explicit_file: Optional[Path], project_id: str
) -> Tuple[List[Dict[str, Any]], int, int, List[str]]:
    files = [explicit_file] if explicit_file else [
        p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() == ".xml"
    ]
    files = [p for p in files if p]
    match = _build_image_lookup(project_id)
    records: List[Dict[str, Any]] = []
    unmatched = 0
    warnings: List[str] = []
    for path in files:
        try:
            root_el = ET.parse(str(path)).getroot()
        except Exception as exc:
            warnings.append("%s：XML 解析失败（%s）" % (path.name, exc))
            continue
        filename = (root_el.findtext("filename") or "").strip()
        image = match(filename=filename or None, file_stem=path.stem)
        if not image:
            unmatched += 1
            continue
        width, height = image["width"], image["height"]
        try:
            w_text = root_el.findtext("size/width")
            h_text = root_el.findtext("size/height")
            if w_text and h_text:
                width, height = int(float(w_text)), int(float(h_text))
        except Exception:
            width, height = image["width"], image["height"]
        if width <= 0 or height <= 0:
            warnings.append("%s：图片尺寸无效" % path.name)
            continue
        boxes = []
        for obj in root_el.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if not name:
                continue
            try:
                xmin = float(obj.findtext("bndbox/xmin"))
                ymin = float(obj.findtext("bndbox/ymin"))
                xmax = float(obj.findtext("bndbox/xmax"))
                ymax = float(obj.findtext("bndbox/ymax"))
            except Exception:
                continue
            x1, x2 = max(0.0, xmin), min(float(width), xmax)
            y1, y2 = max(0.0, ymin), min(float(height), ymax)
            if x2 <= x1 or y2 <= y1:
                continue
            cleaned = _clean_box(
                ((x1 + x2) / 2) / width,
                ((y1 + y2) / 2) / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            )
            if cleaned:
                boxes.append({"class_name": name, **dict(zip(("x", "y", "w", "h"), cleaned))})
        records.append({"image": image, "boxes": boxes, "file": path.name, "manifest_name": filename or None})
    return records, unmatched, len(files), warnings


def _parse_json(
    root: Path, explicit_file: Optional[Path], project_id: str
) -> Tuple[List[Dict[str, Any]], int, int, List[str]]:
    files = [explicit_file] if explicit_file else [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() == ".json" and p.name.lower() not in MANIFEST_NAMES
    ]
    files = [p for p in files if p]
    match = _build_image_lookup(project_id)
    records_by_image: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    unmatched = 0
    usable_files = 0
    for path in files:
        try:
            data = _read_json(path)
        except Exception:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("images"), list) or not isinstance(data.get("categories"), list):
            continue
        usable_files += 1
        cat_names: Dict[Any, str] = {}
        for cat in data.get("categories", []):
            if isinstance(cat, dict) and "id" in cat and "name" in cat:
                cat_names[cat["id"]] = str(cat["name"]).strip()
        annotations_by_image: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
        for ann in data.get("annotations", []):
            if isinstance(ann, dict):
                annotations_by_image[ann.get("image_id")].append(ann)
        for entry in data.get("images", []):
            if not isinstance(entry, dict):
                continue
            image = match(
                explicit_id=entry.get("yolo_label_id") or entry.get("label_loop_id"),
                filename=entry.get("file_name") or entry.get("filename"),
            )
            if not image:
                unmatched += 1
                continue
            width, height = image["width"], image["height"]
            try:
                width = int(float(entry.get("width") or width))
                height = int(float(entry.get("height") or height))
            except Exception:
                width, height = image["width"], image["height"]
            if width <= 0 or height <= 0:
                warnings.append("%s：图片尺寸无效" % path.name)
                continue
            boxes = []
            for ann in annotations_by_image.get(entry.get("id"), []):
                cat_name = cat_names.get(ann.get("category_id"))
                bbox = ann.get("bbox")
                if not cat_name or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                    continue
                try:
                    left, top, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                except Exception:
                    continue
                if bw <= 0 or bh <= 0:
                    continue
                cleaned = _clean_box(
                    (left + bw / 2) / width,
                    (top + bh / 2) / height,
                    bw / width,
                    bh / height,
                )
                if cleaned:
                    boxes.append({"class_name": cat_name, **dict(zip(("x", "y", "w", "h"), cleaned))})
            records_by_image[image["id"]] = {
                "image": image,
                "boxes": boxes,
                "file": path.name,
                "manifest_name": entry.get("file_name") or image["filename"],
            }
    if not usable_files and files:
        warnings.append("JSON 文件不是可识别的 COCO 标注结构")
    records = list(records_by_image.values())
    return records, unmatched, usable_files, warnings


def import_annotations(
    project_id: str, raw_path: str, format_name: str = "auto", overwrite: bool = False
) -> Dict[str, Any]:
    """Import TXT/XML/COCO annotations into a project.

    Matching priority: project image id / yolo_label_id -> original file name ->
    unique original file stem. Existing annotated images are skipped unless
    overwrite=True. Files are represented on disk; unmatched entries are reported.
    """
    path_text = (raw_path or "").strip().strip('"')
    if not path_text:
        raise ValueError("请选择标注文件夹或标注文件")
    source = Path(path_text).expanduser()
    if not source.is_absolute():
        raise ValueError("请选择绝对路径的标注文件夹或文件")
    if not source.exists():
        raise ValueError("标注路径不存在：%s" % raw_path)
    root = source.parent if source.is_file() else source
    explicit_file = source if source.is_file() else None
    if not store.get_project(project_id):
        raise ValueError("项目不存在")
    manifest = _find_manifest(root)
    chosen = _detect_format(root, format_name, manifest, explicit_file)
    if chosen == "txt":
        records, unmatched, files_scanned, warnings = _parse_txt(root, explicit_file, project_id)
    elif chosen == "xml":
        records, unmatched, files_scanned, warnings = _parse_xml(root, explicit_file, project_id)
    else:
        records, unmatched, files_scanned, warnings = _parse_json(root, explicit_file, project_id)
    if not records and files_scanned == 0:
        raise ValueError("在选择的路径下没有找到 %s 标注文件" % chosen.upper())

    status_lookup = _manifest_lookup(manifest)
    project_classes = store.list_classes(project_id)
    name_to_key = {c["name"].casefold(): c["key"] for c in project_classes}
    class_names: List[str] = []
    for record in records:
        for box in record["boxes"]:
            name = box.pop("class_name")
            box["_name"] = name
            if name.casefold() not in {n.casefold() for n in class_names}:
                class_names.append(name)
    added_classes: List[str] = []
    for name in class_names:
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
                warnings.append("类别“%s”无法创建，已跳过相关框" % add_name)

    summary = {
        "format": chosen,
        "files_scanned": files_scanned,
        "imported": 0,
        "skipped_existing": 0,
        "unmatched": unmatched,
        "added_classes": added_classes,
        "imported_confirmed": 0,
        "imported_negative": 0,
        "imported_draft": 0,
        "warnings": warnings[:20],
    }
    with store.db() as conn:
        for record in records:
            image = record["image"]
            entry = status_lookup(image)
            boxes = []
            for raw_box in record["boxes"]:
                key = name_to_key.get(raw_box["_name"].casefold())
                if not key:
                    continue
                cleaned = _clean_box(raw_box["x"], raw_box["y"], raw_box["w"], raw_box["h"])
                if not cleaned:
                    continue
                boxes.append(
                    {
                        "class_id": key,
                        "x": cleaned[0],
                        "y": cleaned[1],
                        "w": cleaned[2],
                        "h": cleaned[3],
                    }
                )
            if entry and entry.get("status") in ("draft", "confirmed", "negative"):
                status_name = entry["status"]
            else:
                status_name = "confirmed" if boxes else "negative"
            if status_name == "confirmed" and not boxes:
                status_name = "negative"
            if status_name == "negative":
                boxes = []
            if image["status"] != "unlabeled" and not overwrite:
                summary["skipped_existing"] += 1
                continue
            serialized = json.dumps(boxes, ensure_ascii=False, separators=(",", ":"))
            min_score = None
            conn.execute(
                """
                UPDATE images SET boxes = ?, box_count = ?, min_score = ?, status = ?,
                    source = 'imported', review_flag = ?, model_id = NULL, updated_at = ?
                WHERE project_id = ? AND id = ?
                """,
                (
                    serialized,
                    len(boxes),
                    min_score,
                    status_name,
                    "manual" if status_name == "draft" else None,
                    store.now_iso(),
                    project_id,
                    image["id"],
                ),
            )
            summary["imported"] += 1
            summary["imported_" + status_name] += 1
    summary["stats"] = store.stats(project_id)
    summary["classes"] = store.list_classes(project_id)
    return summary
