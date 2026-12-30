from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from xml.dom import minidom

import yaml

from . import store


EXPORT_FORMATS = {
    "txt": {
        "label": "TXT · YOLO",
        "description": "每张图片一个 YOLO 标签文件，附带 data.yaml 与 classes.txt。",
        "ext": ".txt",
        "directory": "labels",
    },
    "xml": {
        "label": "XML · Pascal VOC",
        "description": "每张图片一个 Pascal VOC 标注 XML，包含类别与像素坐标框。",
        "ext": ".xml",
        "directory": "annotations",
    },
    "json": {
        "label": "JSON · COCO",
        "description": "标准的 COCO 检测标注 JSON，包含 images、annotations、categories。",
        "ext": ".json",
        "directory": "annotations",
    },
}


def _safe_name(value: str) -> str:
    bad = '<>:"/\\|?*'
    cleaned = "".join("_" if (ch in bad or ord(ch) < 32) else ch for ch in value).strip(". ")
    return cleaned[:70] or "dataset"


def annotation_stem(filename: str) -> str:
    """Return the annotation base name: the original image file name without extension."""
    value = Path(filename or "image").stem
    cleaned = "".join("_" if (ch in '<>:"/\\|?*' or ord(ch) < 32) else ch for ch in value).strip(". ")
    return cleaned or "image"


def annotation_stems(images: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map image id -> annotation stem, keeping original names and avoiding collisions.

    The first image with a given name keeps the exact original stem. Any later
    image whose stem collides (case-insensitively, as on Windows) gets a short
    image-id suffix so that no annotation can overwrite another.
    """
    result: Dict[str, str] = {}
    used = set()
    for image in images:
        candidate = annotation_stem(image["filename"])
        if candidate.lower() in used:
            suffix = image["id"]
            candidate = "%s_%s" % (annotation_stem(image["filename"]), suffix[-6:])
            length = min(len(suffix), 12)
            while candidate.lower() in used and length < len(suffix):
                length = min(len(suffix), length + 3)
                candidate = "%s_%s" % (annotation_stem(image["filename"]), suffix[-length:])
            while candidate.lower() in used:
                candidate = "%s_%s" % (annotation_stem(image["filename"]), suffix)
                suffix += "x"
        used.add(candidate.lower())
        result[image["id"]] = candidate
    return result


def _group_of(image: Dict[str, Any]) -> str:
    return "draft" if image["status"] == "draft" else "confirmed"


def _yolo_line(index: int, box: Dict[str, Any]) -> str:
    x, y, w, h = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
    return "%d %.6f %.6f %.6f %.6f" % (index, x, y, w, h)


def _relative_path(folder: Path, path: Path) -> str:
    return path.relative_to(folder).as_posix()


def _write_manifest(output: Path, manifest: Dict[str, Any]) -> None:
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _write_txt(
    output: Path,
    images: List[Dict[str, Any]],
    stems: Dict[str, str],
    mapping: Dict[str, int],
    classes: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> List[str]:
    files: List[str] = []
    for image in images:
        group = _group_of(image)
        target_dir = output / "labels" / group
        target_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for box in image.get("boxes", []):
            key = box.get("class_id")
            if key in mapping:
                lines.append(_yolo_line(mapping[key], box))
        target = target_dir / (stems[image["id"]] + ".txt")
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        files.append(_relative_path(output, target))
        manifest["images"].append(
            {
                "id": image["id"],
                "filename": image["filename"],
                "status": image["status"],
                "source": image["source"],
                "split": image.get("split"),
                "boxes": image["box_count"],
                "annotation_file": _relative_path(output, target),
            }
        )
    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: c["name"] for i, c in enumerate(classes)},
        "note": "导出包只包含标注；运行 YOLO 前请把图片放到 images/{train,val,test}。",
    }
    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    files.append("data.yaml")
    return files


def _build_voc_xml(
    image: Dict[str, Any], boxes: List[Dict[str, Any]], classes_by_key: Dict[str, Dict[str, Any]]
) -> bytes:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = _group_of(image)
    ET.SubElement(root, "filename").text = image["filename"]
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "YOLO Label Loop"
    size = ET.SubElement(root, "size")
    width, height = int(image["width"]), int(image["height"])
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for box in boxes:
        cls = classes_by_key.get(box.get("class_id"))
        if not cls:
            continue
        x, y, w, h = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
        x1 = int(round(max(0.0, min(1.0, x - w / 2)) * width))
        y1 = int(round(max(0.0, min(1.0, y - h / 2)) * height))
        x2 = int(round(max(0.0, min(1.0, x + w / 2)) * width))
        y2 = int(round(max(0.0, min(1.0, y + h / 2)) * height))
        if x2 <= x1:
            x2 = min(width, x1 + 1)
        if y2 <= y1:
            y2 = min(height, y1 + 1)
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = cls["name"]
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(max(0, min(width - 1, x1)))
        ET.SubElement(bndbox, "ymin").text = str(max(0, min(height - 1, y1)))
        ET.SubElement(bndbox, "xmax").text = str(max(0, min(width - 1, x2)))
        ET.SubElement(bndbox, "ymax").text = str(max(0, min(height - 1, y2)))
    raw = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    pretty = minidom.parseString(raw).toprettyxml(indent="  ", encoding="utf-8")
    return pretty


def _write_xml(
    output: Path,
    images: List[Dict[str, Any]],
    stems: Dict[str, str],
    classes: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> List[str]:
    files: List[str] = []
    by_key = {c["key"]: c for c in classes}
    for image in images:
        group = _group_of(image)
        target_dir = output / "annotations" / group
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / (stems[image["id"]] + ".xml")
        target.write_bytes(_build_voc_xml(image, image.get("boxes", []), by_key))
        files.append(_relative_path(output, target))
        manifest["images"].append(
            {
                "id": image["id"],
                "filename": image["filename"],
                "status": image["status"],
                "source": image["source"],
                "split": image.get("split"),
                "boxes": image["box_count"],
                "annotation_file": _relative_path(output, target),
            }
        )
    return files


def _coco_document(
    project: Dict[str, Any],
    group_images: List[Dict[str, Any]],
    classes: List[Dict[str, Any]],
    mapping: Dict[str, int],
    group: str,
) -> Dict[str, Any]:
    categories = [
        {"id": i + 1, "name": cls["name"], "supercategory": "object"}
        for i, cls in enumerate(classes)
    ]
    coco: Dict[str, Any] = {
        "info": {
            "description": "%s · %s" % (project["name"], group),
            "version": "1.0",
            "date_created": store.now_iso(),
            "contributor": "YOLO Label Loop",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": categories,
    }
    annotation_id = 1
    for image_id, image in enumerate(group_images, 1):
        width, height = int(image["width"]), int(image["height"])
        coco["images"].append(
            {
                "id": image_id,
                "file_name": image["filename"],
                "width": width,
                "height": height,
                "split": image.get("split"),
                "status": image["status"],
                "source": image["source"],
                "yolo_label_id": image["id"],
            }
        )
        for box in image.get("boxes", []):
            key = box.get("class_id")
            if key not in mapping:
                continue
            x, y, bw, bh = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
            left = max(0.0, min(1.0, x - bw / 2)) * width
            top = max(0.0, min(1.0, y - bh / 2)) * height
            bw_px = min(width - left, bw * width)
            bh_px = min(height - top, bh * height)
            if bw_px <= 0 or bh_px <= 0:
                continue
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": mapping[key] + 1,
                    "bbox": [round(left, 2), round(top, 2), round(bw_px, 2), round(bh_px, 2)],
                    "area": round(bw_px * bh_px, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            annotation_id += 1
    return coco


def _write_json(
    output: Path,
    project: Dict[str, Any],
    images: List[Dict[str, Any]],
    classes: List[Dict[str, Any]],
    mapping: Dict[str, int],
    include_drafts: bool,
    manifest: Dict[str, Any],
) -> List[str]:
    files: List[str] = []
    groups = [
        ("confirmed", [img for img in images if img["status"] != "draft"]),
        ("draft", [img for img in images if img["status"] == "draft"]),
    ]
    target_dir = output / "annotations"
    target_dir.mkdir(parents=True, exist_ok=True)
    by_id = {img["id"]: img for img in images}
    written_images = set()
    for group, group_images in groups:
        if not group_images:
            continue
        name = ("%s.json" % group) if include_drafts else "instances.json"
        target = target_dir / name
        target.write_text(
            json.dumps(
                _coco_document(project, group_images, classes, mapping, group),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        files.append(_relative_path(output, target))
        for image in group_images:
            written_images.add(image["id"])
            manifest["images"].append(
                {
                    "id": image["id"],
                    "filename": image["filename"],
                    "status": image["status"],
                    "source": image["source"],
                    "split": image.get("split"),
                    "boxes": image["box_count"],
                    "annotation_file": _relative_path(output, target),
                }
            )
    return files


def build_export(
    output: Path,
    project: Dict[str, Any],
    classes: List[Dict[str, Any]],
    fmt: str,
    include_drafts: bool,
) -> Dict[str, Any]:
    fmt = (fmt or "txt").lower()
    if fmt not in EXPORT_FORMATS:
        raise ValueError("导出格式只支持 txt、xml 或 json")
    if not classes:
        raise ValueError("项目还没有类别，无法导出")
    stats = store.stats(project["id"])
    images = store.list_export_images(project["id"], include_drafts)
    stems = annotation_stems(images)
    mapping = {c["key"]: i for i, c in enumerate(classes)}
    export_format = EXPORT_FORMATS[fmt]
    manifest: Dict[str, Any] = {
        "project": project["name"],
        "format": fmt,
        "format_label": export_format["label"],
        "exported_at": store.now_iso(),
        "classes": [{"index": i, "key": c["key"], "name": c["name"]} for i, c in enumerate(classes)],
        "included_statuses": ["confirmed", "negative"] + (["draft"] if include_drafts else []),
        "counts": {
            "exported_images": len(images),
            "confirmed_and_negative": stats["confirmed"] + stats["negative"],
            "confirmed": stats["confirmed"],
            "negative": stats["negative"],
            "draft": stats["draft"],
            "unlabeled": stats["unlabeled"],
            "boxes": sum(img["box_count"] for img in images),
        },
        "verified_complete": stats["unlabeled"] == 0 and stats["draft"] == 0,
        "images": [],
        "files": [],
        "notes": [
            "导出只包含标注与清单，不包含图片。",
            "confirmed/ 目录包含人工确认与已确认无目标；draft/ 目录是未确认草稿。",
            "classes.txt 给出类别顺序；不同格式的类别编号规则见 README.txt。",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "classes.txt").write_text("\n".join(c["name"] for c in classes) + "\n", encoding="utf-8")
    files = ["classes.txt"]
    if fmt == "txt":
        files += _write_txt(output, images, stems, mapping, classes, manifest)
    elif fmt == "xml":
        files += _write_xml(output, images, stems, classes, manifest)
    else:
        files += _write_json(output, project, images, classes, mapping, include_drafts, manifest)
    manifest["files"] = files
    complete = manifest["verified_complete"]
    readme_name = "README.txt" if complete else "NOT_READY.txt"
    (output / readme_name).write_text(_export_readme(manifest, complete), encoding="utf-8")
    manifest["files"].append(readme_name)
    manifest["files"].append("manifest.json")
    _write_manifest(output, manifest)
    return manifest


def _export_readme(manifest: Dict[str, Any], complete: bool) -> str:
    fmt = manifest["format"]
    lines = [
        "YOLO 闭环标注台导出包",
        "",
        "项目：" + str(manifest["project"]),
        "格式：" + str(manifest["format_label"]),
        "状态：" + ("所有图片都已完成人工确认。" if complete else "仍存在未标注或模型草稿，不能视为完整训练集。"),
        "",
        "目录说明：",
    ]
    if fmt == "txt":
        lines += [
            "- labels/confirmed/*.txt：YOLO 标签（class x_center y_center width height，均归一化）。",
            "- labels/draft/*.txt：模型 / 手动草稿。",
            "- data.yaml：按当前类别顺序生成，图片需要另行放到 images/{train,val,test}。",
        ]
    elif fmt == "xml":
        lines += [
            "- annotations/confirmed/*.xml：Pascal VOC 标注，坐标已换算为图片像素。",
            "- annotations/draft/*.xml：模型 / 手动草稿。",
        ]
    else:
        lines += [
            "- annotations/instances.json：仅已确认图片的 COCO 检测标注。",
            "- 包含草稿时改为 annotations/confirmed.json 与 annotations/draft.json，避免混淆。",
            "- COCO 的 image_id 从 1 开始，category_id 从 1 开始，按 classes.txt 顺序。",
        ]
    lines += [
        "",
        "manifest.json 记录每张图片的状态、来源、数据划分和对应标注文件。",
        "本包不包含图片文件。",
    ]
    return "\n".join(lines) + "\n"


def export_to_folder(
    project: Dict[str, Any],
    classes: List[Dict[str, Any]],
    raw_path: str,
    fmt: str,
    include_drafts: bool,
    mode: str = "subfolder",
    overwrite: bool = False,
) -> Dict[str, Any]:
    path_text = (raw_path or "").strip().strip('"')
    if not path_text:
        raise ValueError("请填写导出文件夹路径")
    base = Path(path_text).expanduser()
    if not base.is_absolute():
        raise ValueError("请填写绝对路径，例如 D:\\exports")
    if base.exists() and not base.is_dir():
        raise ValueError("导出路径不是文件夹")
    fmt = (fmt or "txt").lower()
    if fmt not in EXPORT_FORMATS:
        raise ValueError("导出格式只支持 txt、xml 或 json")
    mode = (mode or "subfolder").lower()
    if mode not in ("direct", "subfolder"):
        raise ValueError("导出位置模式只支持 direct（直接写入所选文件夹）或 subfolder（新建子文件夹）")

    if mode == "direct":
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="studio_export_stage_") as staging_root:
            staging = Path(staging_root) / "export"
            manifest = build_export(staging, project, classes, fmt, include_drafts)
            manifest["export_mode"] = "direct"
            manifest["export_target"] = str(base.resolve())
            _write_manifest(staging, manifest)
            collisions = [rel for rel in manifest["files"] if (base / rel).exists()]
            if collisions and not overwrite:
                raise ValueError(
                    "所选文件夹中已有 %d 个同名导出文件。请确认覆盖后再直接导出，或改用“新建子文件夹”模式。"
                    % len(collisions)
                )
            for rel in manifest["files"]:
                destination = base / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(staging / rel, destination)
        return {
            "path": str(base.resolve()),
            "manifest": manifest,
            "mode": "direct",
            "mode_label": "直接写入所选文件夹",
            "overwritten": len(collisions),
        }

    base.mkdir(parents=True, exist_ok=True)
    scope = "with_drafts" if include_drafts else "confirmed"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    leaf = "%s_%s_%s_%s" % (_safe_name(project["name"]), stamp, scope, fmt)
    target = base / leaf
    suffix = 2
    while target.exists():
        target = base / ("%s_%d" % (leaf, suffix))
        suffix += 1
    target.mkdir(parents=True)
    manifest = build_export(target, project, classes, fmt, include_drafts)
    manifest["export_mode"] = "subfolder"
    manifest["export_target"] = str(target.resolve())
    _write_manifest(target, manifest)
    return {
        "path": str(target.resolve()),
        "manifest": manifest,
        "mode": "subfolder",
        "mode_label": "新建子文件夹",
        "overwritten": 0,
    }


def create_export_zip(
    project: Dict[str, Any], classes: List[Dict[str, Any]], fmt: str, include_drafts: bool
) -> Tuple[str, Dict[str, Any]]:
    staging_root = tempfile.mkdtemp(prefix="studio_export_dir_")
    staging = Path(staging_root) / "export"
    try:
        manifest = build_export(staging, project, classes, fmt, include_drafts)
        fd, zip_path = tempfile.mkstemp(prefix="studio_export_", suffix=".zip")
        os.close(fd)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    archive.write(str(path), path.relative_to(staging).as_posix())
        return zip_path, manifest
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
