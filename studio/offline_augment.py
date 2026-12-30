from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from xml.dom import minidom
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

import yaml

from . import augment, config, offline_geometry as geom, offline_params, store


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FILL_COLOR = (114, 114, 114)
ALIGNED_DEFAULT_SEED = offline_params.DEFAULT_SEED


def _safe_name(value: str, limit: int = 70) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value or ""))
    cleaned = cleaned.strip(". ")
    return cleaned[:limit] or "dataset"


def _unique_output_dir(parent: Path, leaf: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / leaf
    suffix = 2
    while candidate.exists():
        candidate = parent / ("%s_%d" % (leaf, suffix))
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# Configuration stored per project
# ---------------------------------------------------------------------------


CUSTOM_SCHEMES_SETTING = "augment_schemes"
MAX_CUSTOM_SCHEMES = 50


def default_config(project_id: str) -> Dict[str, Any]:
    return {
        "path": str((config.project_dir(project_id) / "augmented").resolve()),
        "copies": 1,
        "copies_mode": "fixed",
        "preset": "standard",
        "params": offline_params.default_params("standard"),
        "seed": ALIGNED_DEFAULT_SEED,
        "label": offline_params.OFFLINE_AUGMENT_PRESETS["standard"]["label"],
        "customized": False,
        "custom_id": None,
        "custom_name": "",
        "scheme_id": "builtin:standard",
    }


def _clean_scheme_name(raw: Any) -> str:
    name = " ".join(str(raw or "").split()).strip()
    if not name:
        raise ValueError("请给自定义方案命名")
    if len(name) > 30:
        raise ValueError("方案名称不能超过 30 个字符")
    return name


def _sanitize_schemes(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, Any]] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        scheme_id = str(item.get("id") or "").strip()
        if not scheme_id or scheme_id in seen:
            continue
        name = " ".join(str(item.get("name") or "").split()).strip()[:30]
        if not name:
            continue
        preset = item.get("preset") or "standard"
        if preset not in offline_params.OFFLINE_AUGMENT_PRESETS:
            preset = "standard"
        try:
            stored_params = item.get("params") or {}
            if offline_params.is_legacy_params(stored_params):
                stored_params = offline_params.migrate_legacy_params(stored_params)
            resolved = offline_params.resolve_config(
                preset, stored_params, 1, ALIGNED_DEFAULT_SEED, strict=False
            )
        except ValueError:
            continue
        seen.add(scheme_id)
        result.append(
            {
                "id": scheme_id,
                "name": name,
                "preset": resolved["preset"],
                "params": resolved["params"],
                "created_at": str(item.get("created_at") or ""),
                "updated_at": str(item.get("updated_at") or ""),
            }
        )
    return result


def list_custom_schemes(project_id: str) -> List[Dict[str, Any]]:
    return _sanitize_schemes(store.get_setting(project_id, CUSTOM_SCHEMES_SETTING))


def _write_custom_schemes(project_id: str, schemes: Sequence[Dict[str, Any]]) -> None:
    store.set_setting(project_id, CUSTOM_SCHEMES_SETTING, _sanitize_schemes(list(schemes)))


def get_custom_scheme(project_id: str, scheme_id: str) -> Optional[Dict[str, Any]]:
    for scheme in list_custom_schemes(project_id):
        if scheme["id"] == scheme_id:
            return scheme
    return None


def _persist_active(
    project_id: str,
    path: str,
    copies: int,
    resolved: Dict[str, Any],
    custom_id: Optional[str] = None,
    custom_name: str = "",
    copies_mode: str = "fixed",
) -> Dict[str, Any]:
    store.set_setting(
        project_id,
        "offline_augment",
        {
            "path": path,
            "copies": resolved["copies"],
            "copies_mode": offline_params.validate_copies_mode(copies_mode),
            "preset": resolved["preset"],
            "params": resolved["params"],
            "seed": resolved["seed"],
            "custom_id": custom_id,
            "custom_name": custom_name,
        },
    )
    return get_config(project_id)


def get_config(project_id: str) -> Dict[str, Any]:
    raw = store.get_setting(project_id, "offline_augment")
    default = default_config(project_id)
    if not isinstance(raw, dict):
        return default
    path = str(raw.get("path") or default["path"])
    preset = raw.get("preset") or "standard"
    if preset not in offline_params.OFFLINE_AUGMENT_PRESETS:
        preset = "standard"
    custom_id = str(raw.get("custom_id") or "").strip() or None
    custom_name = ""
    custom_scheme = get_custom_scheme(project_id, custom_id) if custom_id else None
    if custom_scheme:
        preset = custom_scheme["preset"]
        custom_name = custom_scheme["name"]
        raw_params = custom_scheme["params"]
    else:
        custom_id = None
        raw_params = raw.get("params") or {}
        if offline_params.is_legacy_params(raw_params):
            raw_params = offline_params.migrate_legacy_params(raw_params)
    try:
        resolved = offline_params.resolve_config(
            preset,
            raw_params,
            raw.get("copies") or 1,
            raw.get("seed", ALIGNED_DEFAULT_SEED),
            strict=False,
        )
    except ValueError:
        resolved = offline_params.resolve_config("standard", {}, 1, ALIGNED_DEFAULT_SEED)
        preset = "standard"
        custom_id = None
        custom_name = ""
    try:
        folder = Path(path).expanduser()
        if folder.is_absolute() and not (folder.exists() and not folder.is_dir()):
            folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    try:
        copies_mode = offline_params.validate_copies_mode(raw.get("copies_mode"))
    except ValueError:
        copies_mode = "fixed"
    return {
        "path": path,
        "copies": resolved["copies"],
        "copies_mode": copies_mode,
        "preset": resolved["preset"],
        "params": resolved["params"],
        "seed": resolved["seed"],
        "label": custom_name if custom_id else resolved["label"],
        "customized": bool(custom_id) or resolved["customized"],
        "custom_id": custom_id,
        "custom_name": custom_name,
        "scheme_id": ("custom:" + custom_id) if custom_id else ("builtin:" + resolved["preset"]),
    }


def set_config(
    project_id: str,
    raw_path: Optional[str] = None,
    copies: Optional[Any] = None,
    preset: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    seed: Optional[Any] = None,
    copies_mode: Optional[Any] = None,
) -> Dict[str, Any]:
    """Update the active augmentation working config.

    Omitted fields keep their previously stored value.  If the active scheme is a
    named custom scheme, its saved parameters are updated too (auto-save).
    """
    current = get_config(project_id)
    path_text = (
        str(raw_path if raw_path is not None else current["path"]).strip().strip('"')
    )
    if not path_text:
        raise ValueError("请填写增强后保存路径")
    folder = Path(path_text).expanduser()
    if not folder.is_absolute():
        raise ValueError("增强后保存路径请填写绝对路径，例如 D:\\exports")
    if folder.exists() and not folder.is_dir():
        raise ValueError("增强后保存路径不是文件夹")
    folder.mkdir(parents=True, exist_ok=True)
    resolved_path = str(folder.resolve())
    chosen_preset = preset if preset is not None else current["preset"]
    chosen_copies = copies if copies is not None else current["copies"]
    chosen_seed = seed if seed is not None else current["seed"]
    chosen_copies_mode = offline_params.validate_copies_mode(
        copies_mode if copies_mode is not None else current["copies_mode"]
    )
    incoming_params = current["params"] if params is None else params
    if preset is not None and params is None:
        incoming_params = offline_params.default_params(preset)
    if params is not None and preset is None:
        incoming_params = {**current["params"], **params} if current["preset"] == chosen_preset else params
    config_payload = offline_params.resolve_config(
        chosen_preset, incoming_params, chosen_copies, chosen_seed
    )
    custom_id = current.get("custom_id")
    custom_name = current.get("custom_name") or ""
    if custom_id:
        schemes = list_custom_schemes(project_id)
        updated = False
        for scheme in schemes:
            if scheme["id"] == custom_id:
                scheme["preset"] = config_payload["preset"]
                scheme["params"] = config_payload["params"]
                scheme["updated_at"] = store.now_iso()
                updated = True
                break
        if not updated:
            custom_id = None
            custom_name = ""
        else:
            _write_custom_schemes(project_id, schemes)
    return _persist_active(
        project_id,
        resolved_path,
        config_payload["copies"],
        config_payload,
        custom_id,
        custom_name,
        chosen_copies_mode,
    )


def select_scheme(project_id: str, scheme_id: str) -> Dict[str, Any]:
    current = get_config(project_id)
    text = str(scheme_id or "").strip()
    if text.startswith("builtin:"):
        builtin_id = text.split(":", 1)[1]
    elif text.startswith("custom:"):
        builtin_id = ""
    elif text in offline_params.OFFLINE_AUGMENT_PRESETS:
        builtin_id = text
    else:
        builtin_id = ""
    if builtin_id:
        resolved = offline_params.resolve_config(builtin_id, {}, current["copies"], current["seed"])
        return _persist_active(
            project_id, current["path"], current["copies"], resolved, None, "", current["copies_mode"]
        )
    custom_id = text.split(":", 1)[1] if text.startswith("custom:") else text
    scheme = get_custom_scheme(project_id, custom_id)
    if not scheme:
        raise ValueError("找不到这个自定义增强方案")
    resolved = offline_params.resolve_config(
        scheme["preset"], scheme["params"], current["copies"], current["seed"]
    )
    return _persist_active(
        project_id,
        current["path"],
        current["copies"],
        resolved,
        scheme["id"],
        scheme["name"],
        current["copies_mode"],
    )


def create_custom_scheme(
    project_id: str,
    name: Any,
    preset: str,
    params: Optional[Dict[str, Any]] = None,
    copies: Optional[Any] = None,
    seed: Optional[Any] = None,
) -> Dict[str, Any]:
    clean_name = _clean_scheme_name(name)
    schemes = list_custom_schemes(project_id)
    if any(scheme["name"].casefold() == clean_name.casefold() for scheme in schemes):
        raise ValueError("已存在同名方案，请换一个名称")
    if len(schemes) >= MAX_CUSTOM_SCHEMES:
        raise ValueError("自定义方案已达上限（%d 个）" % MAX_CUSTOM_SCHEMES)
    current = get_config(project_id)
    resolved = offline_params.resolve_config(
        preset or current["preset"],
        current["params"] if params is None else params,
        current["copies"] if copies is None else copies,
        current["seed"] if seed is None else seed,
    )
    now = store.now_iso()
    scheme = {
        "id": "s_" + uuid.uuid4().hex[:8],
        "name": clean_name,
        "preset": resolved["preset"],
        "params": resolved["params"],
        "created_at": now,
        "updated_at": now,
    }
    schemes.append(scheme)
    _write_custom_schemes(project_id, schemes)
    return _persist_active(
        project_id,
        current["path"],
        resolved["copies"],
        resolved,
        scheme["id"],
        scheme["name"],
        current["copies_mode"],
    )


def rename_custom_scheme(project_id: str, scheme_id: str, name: Any) -> Dict[str, Any]:
    clean_name = _clean_scheme_name(name)
    schemes = list_custom_schemes(project_id)
    target = next((scheme for scheme in schemes if scheme["id"] == scheme_id), None)
    if not target:
        raise ValueError("找不到这个自定义增强方案")
    if any(
        scheme["id"] != scheme_id and scheme["name"].casefold() == clean_name.casefold()
        for scheme in schemes
    ):
        raise ValueError("已存在同名方案，请换一个名称")
    target["name"] = clean_name
    target["updated_at"] = store.now_iso()
    _write_custom_schemes(project_id, schemes)
    raw = store.get_setting(project_id, "offline_augment")
    if isinstance(raw, dict) and raw.get("custom_id") == scheme_id:
        raw["custom_name"] = clean_name
        store.set_setting(project_id, "offline_augment", raw)
    return get_config(project_id)


def delete_custom_scheme(project_id: str, scheme_id: str) -> Dict[str, Any]:
    schemes = list_custom_schemes(project_id)
    target = next((scheme for scheme in schemes if scheme["id"] == scheme_id), None)
    if not target:
        raise ValueError("找不到这个自定义增强方案")
    raw = store.get_setting(project_id, "offline_augment")
    was_active = isinstance(raw, dict) and raw.get("custom_id") == scheme_id
    schemes = [scheme for scheme in schemes if scheme["id"] != scheme_id]
    _write_custom_schemes(project_id, schemes)
    if was_active:
        return select_scheme(project_id, "builtin:" + target.get("preset", "standard"))
    return get_config(project_id)


# ---------------------------------------------------------------------------
# Label conversion (internal boxes are normalized: name, x, y, w, h, flags)
# ---------------------------------------------------------------------------


def parse_voc_bytes(data: bytes, fallback_size: Optional[Tuple[int, int]] = None) -> Tuple[int, int, List[Dict[str, Any]]]:
    root = ET.fromstring(data)
    try:
        width = int(float(root.findtext("size/width") or 0))
        height = int(float(root.findtext("size/height") or 0))
    except Exception:
        width, height = 0, 0
    if (width <= 0 or height <= 0) and fallback_size:
        width, height = fallback_size
    if width <= 0 or height <= 0:
        raise ValueError("标注缺少有效的图片尺寸")
    boxes: List[Dict[str, Any]] = []
    for obj in root.findall("object"):
        name = " ".join((obj.findtext("name") or "").splitlines()).strip()
        if not name:
            continue
        try:
            xmin = float(obj.findtext("bndbox/xmin"))
            ymin = float(obj.findtext("bndbox/ymin"))
            xmax = float(obj.findtext("bndbox/xmax"))
            ymax = float(obj.findtext("bndbox/ymax"))
        except Exception:
            continue
        x1, x2 = max(0.0, min(float(width), xmin)), max(0.0, min(float(width), xmax))
        y1, y2 = max(0.0, min(float(height), ymin)), max(0.0, min(float(height), ymax))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        try:
            truncated = 1 if int(float(obj.findtext("truncated") or "0")) else 0
        except Exception:
            truncated = 0
        try:
            difficult = 1 if int(float(obj.findtext("difficult") or "0")) else 0
        except Exception:
            difficult = 0
        boxes.append(
            {
                "name": name,
                "x": ((x1 + x2) / 2) / width,
                "y": ((y1 + y2) / 2) / height,
                "w": (x2 - x1) / width,
                "h": (y2 - y1) / height,
                "pose": (obj.findtext("pose") or "Unspecified").strip() or "Unspecified",
                "truncated": truncated,
                "difficult": difficult,
            }
        )
    return width, height, boxes


def write_voc_xml(path: Path, filename: str, width: int, height: int, boxes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "images"
    ET.SubElement(root, "filename").text = filename
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Offline Augmentation"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(int(width))
    ET.SubElement(size, "height").text = str(int(height))
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    written: List[Dict[str, Any]] = []
    for box in boxes:
        x = float(box["x"])
        y = float(box["y"])
        bw = float(box["w"])
        bh = float(box["h"])
        x1 = int(round(max(0.0, min(1.0, x - bw / 2)) * width))
        y1 = int(round(max(0.0, min(1.0, y - bh / 2)) * height))
        x2 = int(round(max(0.0, min(1.0, x + bw / 2)) * width))
        y2 = int(round(max(0.0, min(1.0, y + bh / 2)) * height))
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = str(box.get("name") or "")
        ET.SubElement(obj, "pose").text = str(box.get("pose") or "Unspecified")
        ET.SubElement(obj, "truncated").text = str(int(box.get("truncated") or 0))
        ET.SubElement(obj, "difficult").text = str(int(box.get("difficult") or 0))
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(x1)
        ET.SubElement(bndbox, "ymin").text = str(y1)
        ET.SubElement(bndbox, "xmax").text = str(x2)
        ET.SubElement(bndbox, "ymax").text = str(y2)
        written.append(box)
    raw = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    pretty = minidom.parseString(raw).toprettyxml(indent="  ", encoding="utf-8")
    path.write_bytes(pretty)
    return written


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def _load_bytes_rgb(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def _save_jpeg(image: Image.Image, path: Path, quality: int = 92) -> None:
    image.convert("RGB").save(str(path), "JPEG", quality=quality, optimize=False)


def _shift_hue(image: Image.Image, amount: float) -> Image.Image:
    if abs(amount) < 1e-9:
        return image
    hsv = image.convert("HSV")
    hue, saturation, value = hsv.split()
    shift = int(round(amount * 255))
    hue = hue.point(lambda p: (p + shift) % 256)
    return Image.merge("HSV", (hue, saturation, value)).convert("RGB")


def _apply_photo(image: Image.Image, params: Dict[str, float], rng: random.Random) -> Tuple[Image.Image, str]:
    out = image
    used = []
    if params.get("hsv_h", 0) > 0:
        out = _shift_hue(out, rng.uniform(-params["hsv_h"], params["hsv_h"]))
        used.append("hue")
    if params.get("hsv_s", 0) > 0:
        out = ImageEnhance.Color(out).enhance(max(0.1, 1.0 + rng.uniform(-params["hsv_s"], params["hsv_s"])))
        used.append("saturation")
    if params.get("hsv_v", 0) > 0:
        out = ImageEnhance.Brightness(out).enhance(max(0.1, 1.0 + rng.uniform(-params["hsv_v"], params["hsv_v"])))
        used.append("brightness")
    return out, "hsv(" + ",".join(used) + ")" if used else ""


def _erase(
    image: Image.Image,
    params: Dict[str, Any],
    rng: random.Random,
    force: bool = False,
) -> Tuple[Image.Image, str]:
    probability = float(params.get("erasing", 0) or 0)
    if probability <= 0 or (not force and rng.random() >= probability):
        return image, ""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    width, height = out.size
    try:
        fill = tuple(int(c * 0.78) for c in out.resize((1, 1)).getpixel((0, 0)))
    except Exception:
        fill = FILL_COLOR
    count = max(1, min(8, int(params.get("erasing_blocks", 2) or 2)))
    area_min = max(0.001, float(params.get("erasing_area_min", 0.2) or 0.2) / 100.0)
    area_max = max(area_min, float(params.get("erasing_area_max", 2.0) or 2.0) / 100.0)
    for _ in range(count):
        area = rng.uniform(area_min, area_max) * width * height
        aspect = math.exp(rng.uniform(math.log(0.3), math.log(3.3)))
        rw = max(1, min(width, int(round(math.sqrt(area * aspect)))))
        rh = max(1, min(height, int(round(math.sqrt(area / aspect)))))
        rx = rng.randint(0, max(0, width - rw))
        ry = rng.randint(0, max(0, height - rh))
        draw.rectangle([rx, ry, rx + max(1, rw) - 1, ry + max(1, rh) - 1], fill=fill)
    return out, "erasing"


def _augment_pipeline(
    image: Image.Image,
    boxes: Sequence[Dict[str, Any]],
    params: Dict[str, Any],
    rng: random.Random,
    *,
    angle: Optional[float] = None,
    force: bool = False,
    selected_category: Optional[str] = None,
    selected_categories: Optional[Sequence[str]] = None,
) -> Tuple[Image.Image, List[Dict[str, Any]], str]:
    """Reference-style geometric pipeline followed by our pixel transforms.

    Order: global arbitrary rotation -> 90/180/270 rotation -> horizontal flip ->
    vertical flip -> scale/fill back -> random crop/resize -> color adjust -> erase.
    With ``selected_category=None`` each of the eight probability categories is
    sampled independently (``force`` makes every enabled branch execute once).
    With ``selected_category=<key>`` only that category executes, in addition to
    the global ``rotate_any`` switch.
    """
    out = image.convert("RGB").copy()
    out_boxes = [dict(box) for box in boxes]
    ops: List[str] = []
    if params.get("rotate_any"):
        a = float(angle) if angle is not None else rng.uniform(float(params["angle_min"]), float(params["angle_max"]))
        out, out_boxes = geom.rotate_arbitrary(
            out, out_boxes, a, params["border_mode"], params["border_value"]
        )
        ops.append("rotate(angle=%.2f)" % a)

    def want(key: str) -> bool:
        if selected_categories is not None:
            return key in selected_categories
        if selected_category is not None:
            return selected_category == key
        p = float(params.get(key, 0) or 0)
        return p > 0 and (force or rng.random() < p)

    if want("rotate90"):
        k = rng.choice([1, 2, 3])
        out, out_boxes = geom.rotate90_image(out, out_boxes, k)
        ops.append("rotate90(%d)" % (k * 90))
    if want("fliplr"):
        out, out_boxes = geom.flip_image(out, out_boxes, True)
        ops.append("fliplr")
    if want("flipud"):
        out, out_boxes = geom.flip_image(out, out_boxes, False)
        ops.append("flipud")
    if want("scale"):
        factor = rng.uniform(float(params["scale_min"]), float(params["scale_max"]))
        out, out_boxes = geom.scale_to_original(out, out_boxes, factor, params["border_value"])
        ops.append("scale(%.3f)" % factor)
    if want("crop"):
        ratio = rng.uniform(float(params["crop_min"]), float(params["crop_max"]))
        width, height = out.size
        crop_w = max(1, int(round(width * ratio)))
        crop_h = max(1, int(round(height * ratio)))
        left = rng.randint(0, max(0, width - crop_w))
        top = rng.randint(0, max(0, height - crop_h))
        out, out_boxes = geom.random_crop(out, out_boxes, ratio, left, top)
        ops.append("crop(ratio=%.3f,left=%d,top=%d)" % (ratio, left, top))
    if want("adjust"):
        out, photo_op = _apply_photo(out, params, rng)
        if photo_op:
            ops.append(photo_op)
    if want("erasing"):
        out, erase_op = _erase(out, params, rng, force=True)
        if erase_op:
            ops.append(erase_op)
    return out, out_boxes, ";".join(ops) or "none"


def augment_single(
    image: Image.Image,
    boxes: Sequence[Dict[str, Any]],
    params: Dict[str, Any],
    rng: random.Random,
    *,
    angle: Optional[float] = None,
    force: bool = False,
) -> Tuple[Image.Image, List[Dict[str, Any]], str]:
    return _augment_pipeline(image, boxes, params, rng, angle=angle, force=force)


def _compose_mosaic(
    anchor_image: Image.Image,
    anchor_boxes: Sequence[Dict[str, Any]],
    partners: Sequence[Tuple[Image.Image, Sequence[Dict[str, Any]]]],
    rng: random.Random,
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    items: List[Tuple[Image.Image, Sequence[Dict[str, Any]]]] = [(anchor_image, anchor_boxes)]
    items.extend(list(partners)[:3])
    while len(items) < 4:
        items.append((anchor_image, anchor_boxes))
    rng.shuffle(items)
    width, height = anchor_image.size
    cell_w = [width // 2, width - width // 2]
    cell_h = [height // 2, height - height // 2]
    canvas = Image.new("RGB", (width, height), FILL_COLOR)
    out_boxes: List[Dict[str, Any]] = []
    for index, (image, boxes) in enumerate(items):
        col, row = index % 2, index // 2
        x0, y0 = sum(cell_w[:col]), sum(cell_h[:row])
        cw, ch = cell_w[col], cell_h[row]
        tile = image.convert("RGB").resize((cw, ch), Image.Resampling.BILINEAR)
        canvas.paste(tile, (x0, y0))
        for box in boxes:
            item = dict(box)
            item["x"] = (x0 + float(box["x"]) * cw) / width
            item["y"] = (y0 + float(box["y"]) * ch) / height
            item["w"] = float(box["w"]) * cw / width
            item["h"] = float(box["h"]) * ch / height
            out_boxes.append(item)
    return canvas, out_boxes


def augment_mosaic(
    anchor_image: Image.Image,
    anchor_boxes: Sequence[Dict[str, Any]],
    partners: Sequence[Tuple[Image.Image, Sequence[Dict[str, Any]]]],
    params: Dict[str, Any],
    rng: random.Random,
    *,
    angle: Optional[float] = None,
    force: bool = False,
) -> Tuple[Image.Image, List[Dict[str, Any]], str]:
    canvas, boxes = _compose_mosaic(anchor_image, anchor_boxes, partners, rng)
    out, out_boxes, ops = _augment_pipeline(canvas, boxes, params, rng, angle=angle, force=force)
    return out, out_boxes, "mosaic" + ("" if ops == "none" else ";" + ops)


def _partner_indices(total: int, exclude: int, rng: random.Random, count: int = 3) -> List[int]:
    if total <= 1:
        return []
    chosen: List[int] = []
    seen = {exclude}
    while len(chosen) < min(count, total - 1):
        candidate = rng.randrange(total)
        if candidate in seen:
            continue
        seen.add(candidate)
        chosen.append(candidate)
    return chosen


def _draw_fixed_categories(params: Dict[str, Any], rng: random.Random) -> set:
    """Independent Bernoulli draws for the 8 shares, with a weighted fallback.

    If no category fires, one category is picked with probability proportional
    to its share (restricted to nonzero shares), so an augmented copy is never
    a no-op while the supplied shares are nonzero.
    """
    active = [
        key
        for key in offline_params.PROBABILITY_KEYS
        if float(params.get(key, 0) or 0) > 1e-9
    ]
    chosen = set()
    for key in active:
        if rng.random() < float(params[key]):
            chosen.add(key)
    if not chosen and active:
        total = sum(float(params[key]) for key in active)
        threshold = rng.random() * total
        acc = 0.0
        for key in active:
            acc += float(params[key])
            if threshold <= acc:
                chosen.add(key)
                break
        if not chosen:
            chosen.add(active[-1])
    return chosen


def _output_base(source: Dict[str, Any]) -> str:
    group = _safe_name(source.get("group") or "data", 18)
    stem = _safe_name(source.get("stem") or "image", 64)
    return "%s_%s_%s" % (source["id"], group, stem)


def _class_counts(boxes: Sequence[Dict[str, Any]]) -> Counter:
    return Counter(str(box.get("name") or "") for box in boxes)


def generate_source_outputs(
    source: Dict[str, Any],
    idx: int,
    records: Sequence[Dict[str, Any]],
    anchor_image: Image.Image,
    anchor_boxes: Sequence[Dict[str, Any]],
    partner_loader: Callable[[int], Tuple[Image.Image, List[Dict[str, Any]]]],
    images_dir: Path,
    labels_dir: Path,
    copies: int,
    params: Dict[str, Any],
    seed: int,
    original_bytes: Optional[bytes] = None,
    copies_mode: str = "fixed",
) -> Dict[str, Any]:
    """Write one source's original copy plus augmented copies and return rows/counts.

    ``copies_mode='fixed'`` produces N samples using the independent probability
    shares.  ``copies_mode='active_categories'`` produces exactly one sample for
    each of the eight categories whose share is greater than zero.
    """
    width, height = anchor_image.size
    base_name = _output_base(source)
    rows: List[Dict[str, Any]] = []
    counts: Counter = Counter()

    orig_base = base_name + "__orig"
    orig_name = orig_base + ".jpg"
    if original_bytes:
        (images_dir / orig_name).write_bytes(original_bytes)
    else:
        _save_jpeg(anchor_image, images_dir / orig_name, quality=94)
    written_original = write_voc_xml(labels_dir / (orig_base + ".xml"), orig_name, width, height, anchor_boxes)
    rows.append(
        {
            "base": orig_base,
            "image": orig_name,
            "label": orig_base + ".xml",
            "kind": "original",
            "variant": 0,
            "source_id": source["id"],
            "group": source.get("group") or "",
            "source_archive": source.get("source_archive") or "",
            "source_entry": source.get("source_entry") or source.get("stem") or "",
            "width": width,
            "height": height,
            "boxes": len(written_original),
            "ops": "none",
        }
    )
    counts.update(_class_counts(written_original))
    if copies_mode == "active_categories":
        active_keys = offline_params.active_categories(params)
        plan: List[Tuple[int, Optional[str]]] = [(i + 1, key) for i, key in enumerate(active_keys)]
    else:
        active_keys = []
        plan = [(variant, None) for variant in range(1, copies + 1)]
    total_variants = len(plan)
    for variant, selected_category in plan:
        if selected_category:
            category_index = offline_params.PROBABILITY_KEYS.index(selected_category) + 1
            rng = random.Random(seed + idx * 1000003 + category_index * 7919)
        else:
            rng = random.Random(seed + idx * 1000003 + variant * 7919)
        angle = None
        if params.get("rotate_any"):
            angle = geom.choose_angle(
                float(params["angle_min"]),
                float(params["angle_max"]),
                str(params.get("angle_mode") or "random"),
                idx,
                variant,
                len(records),
                total_variants,
                rng,
            )
        prefix: List[str] = []
        base_image: Image.Image = anchor_image
        base_boxes: Sequence[Dict[str, Any]] = anchor_boxes
        selected_for_pipeline: Optional[str] = selected_category
        selected_categories_for_pipeline: Optional[Sequence[str]] = None
        mosaic_triggered = False
        if copies_mode == "fixed":
            chosen = _draw_fixed_categories(params, rng)
            mosaic_triggered = "mosaic" in chosen
            selected_categories_for_pipeline = [key for key in chosen if key != "mosaic"]
        elif selected_category == "mosaic":
            mosaic_triggered = True
        if mosaic_triggered:
            partners = []
            if len(records) > 1:
                for partner_idx in _partner_indices(len(records), idx, rng, 3):
                    try:
                        partners.append(partner_loader(partner_idx))
                    except Exception:
                        continue
            base_image, base_boxes = _compose_mosaic(anchor_image, anchor_boxes, partners, rng)
            prefix.append("mosaic")
            if copies_mode == "active_categories":
                selected_for_pipeline = "__global_only__"
        out_image, out_boxes, ops = _augment_pipeline(
            base_image,
            base_boxes,
            params,
            rng,
            angle=angle,
            selected_category=selected_for_pipeline,
            selected_categories=selected_categories_for_pipeline,
        )
        if prefix:
            ops = ";".join(prefix + ([] if ops == "none" else [ops]))
        aug_base = "%s__aug%02d" % (base_name, variant)
        aug_name = aug_base + ".jpg"
        _save_jpeg(out_image, images_dir / aug_name, quality=92)
        written_aug = write_voc_xml(labels_dir / (aug_base + ".xml"), aug_name, out_image.width, out_image.height, out_boxes)
        rows.append(
            {
                "base": aug_base,
                "image": aug_name,
                "label": aug_base + ".xml",
                "kind": "augmented",
                "variant": variant,
                "category": selected_category or "",
                "source_id": source["id"],
                "group": source.get("group") or "",
                "source_archive": source.get("source_archive") or "",
                "source_entry": source.get("source_entry") or source.get("stem") or "",
                "width": out_image.width,
                "height": out_image.height,
                "boxes": len(written_aug),
                "ops": ops,
            }
        )
        counts.update(_class_counts(written_aug))
    return {"rows": rows, "class_counts": dict(counts)}


def _write_common_files(
    output_dir: Path,
    summary: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    class_counts: Counter,
) -> None:
    classes = sorted(class_counts.keys(), key=lambda name: (-class_counts[name], name))
    (output_dir / "classes.txt").write_text("\n".join(classes) + ("\n" if classes else ""), encoding="utf-8")
    summary["classes"] = classes
    summary["class_count"] = len(classes)
    summary["class_counts"] = dict(sorted(class_counts.items(), key=lambda item: (-item[1], item[0])))
    summary["total_objects"] = int(sum(class_counts.values()))
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "image",
        "label",
        "kind",
        "variant",
        "category",
        "source_id",
        "group",
        "source_archive",
        "source_entry",
        "width",
        "height",
        "boxes",
        "ops",
    ]
    with (output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    params = summary.get("params") or {}
    lines = [
        "YOLO 标注台 · 离线数据增强输出",
        "",
        "目录：images/ 放图片，labels/ 放 Pascal VOC XML 标注。",
        "classes.txt：类别名称（按出现频次排序）。",
        "summary.json：数据量、增强参数和类别计数汇总。",
        "manifest.csv：每张输出图片的来源、类型、增强操作、尺寸和框数。",
        "",
        "增强方案：%s" % summary.get("preset", ""),
        "增强方案名称：%s" % summary.get("preset_label", ""),
        "参数版本：%s；随机种子：%s。" % (summary.get("schema_version", ""), summary.get("seed", "")),
        "原始图片：%s 张；增强图片：%s 张；总图片/标签：%s 对。" % (
            summary.get("original_images"),
            summary.get("augmented_images"),
            summary.get("total_images"),
        ),
        "每个原图生成增强图片：%s 份。" % summary.get("copies_per_image"),
        "参数：%s" % json.dumps(params, ensure_ascii=False),
        "",
        "几何变换顺序：任意角度旋转 → 90/180/270° 旋转 → 水平/垂直翻转 → 缩放回原尺寸 → 随机裁剪 → 颜色 → 擦除；Mosaic 在几何变换之前组合。",
        "裁剪或旋转后，完全在画面外的框会被丢弃，部分出界的框会被裁剪并标记 truncated=1。",
        "自定义参数可保存为 JSON 后通过 --params-file 重新生成；完整可复现参数见 summary.json。",
        "",
        "说明：这是离线增强数据，不是人工标注集；训练前请按需抽查。",
    ]
    (output_dir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# External archive dataset (Pascal VOC pairs in zip files)
# ---------------------------------------------------------------------------


def _normalize_staged_image(data: bytes) -> Tuple[bytes, int, int]:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        exif = image.getexif()
        orientation = exif.get(274, 1) if exif else 1
        if image.format == "JPEG" and orientation == 1 and image.mode == "RGB":
            width, height = image.size
            return data, width, height
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        width, height = normalized.size
        buffer = io.BytesIO()
        normalized.save(buffer, "JPEG", quality=95, optimize=False)
        return buffer.getvalue(), width, height


def _group_from_archive(name: str) -> str:
    match = re.search(r"(B_\d+)", name, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return _safe_name(Path(name).stem, 24)


def extract_voc_archives(source_dir: Path, staging_dir: Path, limit: Optional[int] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    staging_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    archives_meta: List[Dict[str, Any]] = []
    errors: List[str] = []
    counter = 0
    used_groups: Counter = Counter()

    def handle_zip(zf: zipfile.ZipFile, archive_name: str, origin: str, depth: int = 0) -> None:
        nonlocal counter
        image_entries: Dict[str, zipfile.ZipInfo] = {}
        xml_entries: Dict[str, zipfile.ZipInfo] = {}
        nested_entries: List[Tuple[str, zipfile.ZipInfo]] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            low = name.lower()
            if low.endswith(".zip"):
                nested_entries.append((Path(name).name, info))
                continue
            ext = Path(name).suffix.lower()
            stem = Path(name).stem.lower()
            if ext in IMAGE_EXTENSIONS:
                if stem in image_entries:
                    errors.append("%s：重复图片文件名 %s，已保留第一个" % (archive_name, Path(name).name))
                    continue
                image_entries[stem] = info
            elif ext == ".xml":
                if stem in xml_entries:
                    errors.append("%s：重复标注文件名 %s，已保留第一个" % (archive_name, Path(name).name))
                    continue
                xml_entries[stem] = info
        paired = sorted(set(image_entries) & set(xml_entries))
        archive_group = _group_from_archive(archive_name)
        used_groups[archive_group] += 1
        if used_groups[archive_group] > 1:
            archive_group = "%s_%d" % (archive_group, used_groups[archive_group])
        paired_count = 0
        for stem in paired:
            if limit is not None and len(records) >= limit:
                break
            image_info, xml_info = image_entries[stem], xml_entries[stem]
            try:
                raw_image = zf.read(image_info)
                normalized, width, height = _normalize_staged_image(raw_image)
                raw_xml = zf.read(xml_info)
                _, _, boxes = parse_voc_bytes(raw_xml, (width, height))
            except Exception as exc:
                errors.append("%s/%s：%s" % (archive_name, image_info.filename, exc))
                continue
            counter += 1
            source_id = "%06d" % counter
            stage_image = staging_dir / (source_id + ".jpg")
            stage_meta = staging_dir / (source_id + ".json")
            stage_image.write_bytes(normalized)
            box_count = len(boxes)
            source = {
                "id": source_id,
                "group": archive_group,
                "stem": Path(image_info.filename).stem,
                "image_file": stage_image.name,
                "meta_file": stage_meta.name,
                "source_archive": origin if depth == 0 else "%s :: %s" % (origin, archive_name),
                "source_entry": image_info.filename,
                "width": width,
                "height": height,
            }
            stage_meta.write_text(json.dumps({"boxes": boxes}, ensure_ascii=False), encoding="utf-8")
            records.append(source)
            paired_count += 1
        images_only = sorted(set(image_entries) - set(xml_entries))
        xmls_only = sorted(set(xml_entries) - set(image_entries))
        for stem in images_only:
            errors.append("%s：图片没有对应 XML，已跳过：%s" % (archive_name, image_entries[stem].filename))
        for stem in xmls_only:
            errors.append("%s：XML 没有对应图片，已跳过：%s" % (archive_name, xml_entries[stem].filename))
        archives_meta.append(
            {
                "archive": archive_name,
                "origin": origin,
                "group": archive_group,
                "images": len(image_entries),
                "xmls": len(xml_entries),
                "paired": paired_count,
                "orphan_images": len(images_only),
                "orphan_xmls": len(xmls_only),
            }
        )
        for nested_name, nested_info in sorted(nested_entries):
            try:
                nested_bytes = zf.read(nested_info)
                with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested_zip:
                    handle_zip(nested_zip, nested_name, origin, depth + 1)
            except Exception as exc:
                errors.append("%s：内部压缩包读取失败 %s（%s）" % (archive_name, nested_name, exc))

    for outer in sorted(source_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(outer) as zf:
                handle_zip(zf, outer.name, outer.name, 0)
        except Exception as exc:
            errors.append("%s：压缩包读取失败（%s）" % (outer.name, exc))
    return records, archives_meta, errors


_WORKER_STATE: Dict[str, Any] = {}


def _worker_init(stage_dir: str, images_dir: str, labels_dir: str, records: List[Dict[str, Any]], copies: int, params: Dict[str, Any], seed: int, copies_mode: str = "fixed") -> None:
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "stage": Path(stage_dir),
            "images": Path(images_dir),
            "labels": Path(labels_dir),
            "records": records,
            "copies": copies,
            "params": params,
            "seed": seed,
            "copies_mode": copies_mode,
        }
    )


def _worker_process(idx: int) -> Dict[str, Any]:
    state = _WORKER_STATE
    records = state["records"]
    source = records[idx]
    stage_dir: Path = state["stage"]
    image_path = stage_dir / source["image_file"]
    meta_path = stage_dir / source["meta_file"]
    anchor_image = _load_rgb(image_path)
    boxes = json.loads(meta_path.read_text(encoding="utf-8")).get("boxes", [])
    original_bytes = image_path.read_bytes()

    def load_partner(partner_idx: int) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        row = records[partner_idx]
        return (
            _load_rgb(stage_dir / row["image_file"]),
            json.loads((stage_dir / row["meta_file"]).read_text(encoding="utf-8")).get("boxes", []),
        )

    return generate_source_outputs(
        source,
        idx,
        records,
        anchor_image,
        boxes,
        load_partner,
        state["images"],
        state["labels"],
        state["copies"],
        state["params"],
        state["seed"],
        original_bytes=original_bytes,
        copies_mode=state.get("copies_mode") or "fixed",
    )


def augment_zip_dataset(
    source_dir: Path,
    output_parent: Path,
    preset: str = "standard",
    copies: int = 1,
    params: Optional[Dict[str, Any]] = None,
    workers: Optional[int] = None,
    seed: int = ALIGNED_DEFAULT_SEED,
    limit: Optional[int] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    copies_mode: str = "fixed",
    label_override: Optional[str] = None,
) -> Dict[str, Any]:
    source_dir = Path(source_dir).resolve()
    output_parent = Path(output_parent).resolve()
    if not source_dir.is_dir():
        raise ValueError("数据源文件夹不存在：%s" % source_dir)
    resolved = offline_params.resolve_config(preset, params, copies, seed)
    if label_override:
        resolved["label"] = str(label_override)
        resolved["customized"] = True
    copies = resolved["copies"]
    seed = resolved["seed"]
    runtime_params = resolved["params"]
    copies_mode = offline_params.validate_copies_mode(copies_mode)
    active_keys = offline_params.active_categories(runtime_params) if copies_mode == "active_categories" else []
    effective_copies = len(active_keys) if copies_mode == "active_categories" else copies
    output_parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    staging_dir = Path(tempfile.mkdtemp(prefix="studio_aug_stage_", dir=str(output_parent)))
    try:
        records, archives_meta, errors = extract_voc_archives(source_dir, staging_dir, limit=limit)
        if not records:
            raise ValueError("没有在压缩包中找到成对的图片与 Pascal VOC XML 标注")
        source_objects = 0
        for record in records:
            meta = json.loads((staging_dir / record["meta_file"]).read_text(encoding="utf-8"))
            source_objects += len(meta.get("boxes", []))
        output_dir = _unique_output_dir(
            output_parent,
            "%s_%s_%s" % (_safe_name(source_dir.name), resolved["label"].replace(" · ", "_"), _stamp()),
        )
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        workers = int(workers or min(12, max(1, (os.cpu_count() or 4) - 2)))
        if len(records) < 4:
            workers = 1
        rows: List[Dict[str, Any]] = []
        class_counts: Counter = Counter()
        if workers <= 1 or len(records) < 4:
            _worker_init(str(staging_dir), str(images_dir), str(labels_dir), records, copies, runtime_params, seed, copies_mode)
            for idx in range(len(records)):
                result = _worker_process(idx)
                rows.extend(result["rows"])
                class_counts.update(result["class_counts"])
                if progress:
                    progress(idx + 1, len(records))
        else:
            import multiprocessing as mp

            with mp.Pool(
                processes=workers,
                initializer=_worker_init,
                initargs=(str(staging_dir), str(images_dir), str(labels_dir), records, copies, runtime_params, seed, copies_mode),
            ) as pool:
                for idx, result in enumerate(pool.imap_unordered(_worker_process, range(len(records)), chunksize=6), 1):
                    rows.extend(result["rows"])
                    class_counts.update(result["class_counts"])
                    if progress:
                        progress(idx, len(records))
        rows.sort(key=lambda row: (row["source_id"], 0 if row["kind"] == "original" else 1, row["variant"]))
        original_images = len(records)
        augmented_images = original_images * effective_copies
        summary: Dict[str, Any] = {
            "generated_at": store.now_iso(),
            "source": str(source_dir),
            "output_dir": str(output_dir),
            "preset": resolved["preset"],
            "preset_label": resolved["label"],
            "schema_version": resolved["schema_version"],
            "customized": resolved["customized"],
            "params": runtime_params,
            "copies_mode": copies_mode,
            "copies_per_image": effective_copies,
            "active_categories": active_keys,
            "seed": seed,
            "workers": workers,
            "source_images": original_images,
            "source_objects": source_objects,
            "original_images": original_images,
            "augmented_images": augmented_images,
            "total_images": original_images + augmented_images,
            "total_labels": original_images + augmented_images,
            "archives": archives_meta,
            "errors": errors[:100],
            "error_count": len(errors),
            "duration_seconds": round(time.time() - started, 2),
        }
        _write_common_files(output_dir, summary, rows, class_counts)
        return summary
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Offline augmentation for the current project's confirmed training images
# ---------------------------------------------------------------------------


def _project_sources(project_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    classes = {c["key"]: c for c in store.list_classes(project_id)}
    images = [i for i in store.get_confirmed_images(project_id) if i["status"] == "confirmed" and i.get("boxes")]
    has_split = any(image.get("split") for image in images)
    if has_split:
        images = [image for image in images if image.get("split") == "train"]
    records: List[Dict[str, Any]] = []
    for index, image in enumerate(images, 1):
        boxes = []
        for box in image.get("boxes", []):
            cls = classes.get(box.get("class_id"))
            if not cls:
                continue
            boxes.append(
                {
                    "name": cls["name"],
                    "x": float(box["x"]),
                    "y": float(box["y"]),
                    "w": float(box["w"]),
                    "h": float(box["h"]),
                    "pose": "Unspecified",
                    "truncated": 0,
                    "difficult": 0,
                }
            )
        if not boxes:
            continue
        records.append(
            {
                "id": "%06d" % (len(records) + 1),
                "group": "project",
                "stem": Path(image["filename"]).stem,
                "source_archive": "",
                "source_entry": image["filename"],
                "image_path": str(config.images_dir(project_id) / image["stored_name"]),
                "width": image["width"],
                "height": image["height"],
                "boxes": boxes,
                "source_split": image.get("split"),
            }
        )
    return records, classes


def count_project_sources(project_id: str) -> int:
    return len(_project_sources(project_id)[0])


def make_offline_previews(
    project_id: str,
    preset: str = "standard",
    params: Optional[Dict[str, Any]] = None,
    copies: Any = 1,
    seed: Any = ALIGNED_DEFAULT_SEED,
    copies_mode: str = "fixed",
) -> List[Dict[str, Any]]:
    """Render representative before/after cards using the *offline* schema.

    Two single-image cards are returned (one "all enabled branches forced" for
    easy inspection, one actual probability-respecting sample), plus a Mosaic
    card when Mosaic is enabled and enough source images exist.
    """
    resolved = offline_params.resolve_config(preset, params, copies, seed)
    runtime_params = resolved["params"]
    copies_mode = offline_params.validate_copies_mode(copies_mode)
    records, classes_by_key = _project_sources(project_id)
    if not records:
        return []
    class_map = {c["name"]: c for c in classes_by_key.values()}
    folder = config.previews_dir(project_id)
    folder.mkdir(parents=True, exist_ok=True)
    base_rng = random.Random(resolved["seed"])
    order = list(range(len(records)))
    base_rng.shuffle(order)
    sample_indices = order[: min(2, len(order))]
    results: List[Dict[str, Any]] = []
    token = uuid.uuid4().hex[:10]

    def load(index: int) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        row = records[index]
        return _load_rgb(Path(row["image_path"])), [dict(box) for box in row["boxes"]]

    def draw(image: Image.Image, boxes: Sequence[Dict[str, Any]]) -> Image.Image:
        draw_boxes = []
        for box in boxes:
            item = dict(box)
            item["class_id"] = item.get("name") or ""
            draw_boxes.append(item)
        return augment._draw_boxes(image, draw_boxes, class_map)

    def angle_for(position: float, rng: random.Random) -> Optional[float]:
        if not runtime_params.get("rotate_any"):
            return None
        if runtime_params.get("angle_mode") == "even":
            lo, hi = float(runtime_params["angle_min"]), float(runtime_params["angle_max"])
            return lo + (hi - lo) * position
        return rng.uniform(float(runtime_params["angle_min"]), float(runtime_params["angle_max"]))

    def save_pair(index: int, before_boxes, after_image, after_boxes, caption: str, op: str, suffix: str) -> None:
        image, _ = load(index)
        before = draw(image, before_boxes)
        after = draw(after_image, after_boxes)
        before_name = "offline_%s_%s_before.jpg" % (token, suffix)
        after_name = "offline_%s_%s_after.jpg" % (token, suffix)
        before.save(folder / before_name, "JPEG", quality=88)
        after.save(folder / after_name, "JPEG", quality=88)
        results.append(
            {
                "filename": records[index]["source_entry"],
                "before": before_name,
                "after": after_name,
                "caption": caption,
                "op": op,
            }
        )

    if copies_mode == "active_categories":
        active_keys = offline_params.active_categories(runtime_params)
        if not active_keys:
            if sample_indices:
                idx = sample_indices[0]
                image, boxes = load(idx)
                caption = "当前没有非零占比的类别；不会生成增强副本，只会保留原图"
                save_pair(idx, boxes, image, boxes, caption, "none", "active_none")
            return results
        labels = offline_params.PROBABILITY_LABELS
        for position, key in enumerate(active_keys[:4]):
            idx = sample_indices[position % len(sample_indices)]
            image, boxes = load(idx)
            category_index = offline_params.PROBABILITY_KEYS.index(key)
            rng = random.Random(resolved["seed"] + 101 + category_index * 37)
            angle = angle_for([0.25, 0.5, 0.75, 0.2][position % 4], rng)
            if key == "mosaic":
                partners: List[Tuple[Image.Image, Sequence[Dict[str, Any]]]] = []
                for partner_idx in _partner_indices(len(records), idx, rng, 3):
                    try:
                        partners.append(load(partner_idx))
                    except Exception:
                        continue
                base_image, base_boxes = _compose_mosaic(image, boxes, partners, rng)
                out_image, out_boxes, ops = _augment_pipeline(
                    base_image,
                    base_boxes,
                    runtime_params,
                    rng,
                    angle=angle,
                    selected_category="__global_only__",
                )
            else:
                out_image, out_boxes, ops = _augment_pipeline(
                    image,
                    boxes,
                    runtime_params,
                    rng,
                    angle=angle,
                    selected_category=key,
                )
            caption = "按占比逐项增强 · %s · 每类 1 份" % labels[key]
            if ops != "none":
                caption += " · " + ops
            save_pair(idx, boxes, out_image, out_boxes, caption, key, "active_%d" % position)
        return results

    # Card 1: every enabled single-image branch once. This makes each setting visible.
    if sample_indices:
        idx = sample_indices[0]
        image, boxes = load(idx)
        rng = random.Random(resolved["seed"] + 17)
        out_image, out_boxes, ops = _augment_pipeline(
            image,
            boxes,
            runtime_params,
            rng,
            angle=angle_for(0.8, rng),
            force=True,
        )
        caption = "固定份数模式 · 所有非零类别强制触发示例（正式按概率）· " + (ops if ops != "none" else "未启用单图变换")
        save_pair(idx, boxes, out_image, out_boxes, caption, "forced", "forced")

    # Card 2: the actual stochastic pipeline (mosaic is shown separately below).
    if len(sample_indices) > 1:
        idx = sample_indices[1]
        image, boxes = load(idx)
        rng = random.Random(resolved["seed"] + 29)
        angle = angle_for(0.35, rng)
        chosen = _draw_fixed_categories(runtime_params, rng)
        base_image = image
        base_boxes = boxes
        prefix: List[str] = []
        if "mosaic" in chosen:
            partners: List[Tuple[Image.Image, Sequence[Dict[str, Any]]]] = []
            for partner_idx in _partner_indices(len(records), idx, rng, 3):
                try:
                    partners.append(load(partner_idx))
                except Exception:
                    continue
            base_image, base_boxes = _compose_mosaic(image, boxes, partners, rng)
            prefix.append("mosaic")
        out_image, out_boxes, ops = _augment_pipeline(
            base_image,
            base_boxes,
            runtime_params,
            rng,
            angle=angle,
            selected_categories=[key for key in chosen if key != "mosaic"],
        )
        if prefix:
            ops = ";".join(prefix + ([] if ops == "none" else [ops]))
        caption = "按概率随机抽样（至少保底一项）· " + ops
        save_pair(idx, boxes, out_image, out_boxes, caption, "random", "random")

    # Card 3: Mosaic + enabled transforms, when Mosaic is on.
    if float(runtime_params.get("mosaic", 0) or 0) > 0 and len(records) >= 4 and sample_indices:
        idx = sample_indices[0]
        image, boxes = load(idx)
        rng = random.Random(resolved["seed"] + 41)
        partners: List[Tuple[Image.Image, Sequence[Dict[str, Any]]]] = []
        for partner_idx in _partner_indices(len(records), idx, rng, 3):
            try:
                partners.append(load(partner_idx))
            except Exception:
                continue
        if partners:
            mosaic, mosaic_boxes = _compose_mosaic(image, boxes, partners, rng)
            out_image, out_boxes, ops = _augment_pipeline(
                mosaic,
                mosaic_boxes,
                runtime_params,
                rng,
                angle=angle_for(0.5, rng),
                force=True,
            )
            caption = "Mosaic + 几何/颜色/擦除（全触发）" + ("" if ops == "none" else " · " + ops)
            save_pair(idx, boxes, out_image, out_boxes, caption, "mosaic", "mosaic")
    return results


def is_augmentation_active(params: Dict[str, Any]) -> bool:
    for key in offline_params.PROBABILITY_KEYS:
        if float(params.get(key, 0) or 0) > 0:
            return True
    if params.get("rotate_any") and (
        abs(float(params.get("angle_min", 0) or 0)) > 1e-9
        or abs(float(params.get("angle_max", 0) or 0)) > 1e-9
    ):
        return True
    return False


def _yolo_txt_to_boxes(path: Path, class_names: Sequence[str]) -> List[Dict[str, Any]]:
    boxes: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return boxes
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_index = int(float(parts[0]))
            x, y, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if class_index < 0 or class_index >= len(class_names) or w <= 0 or h <= 0:
            continue
        boxes.append(
            {
                "name": str(class_names[class_index]),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "pose": "Unspecified",
                "truncated": 0,
                "difficult": 0,
            }
        )
    return boxes


def _boxes_to_yolo_txt(boxes: Sequence[Dict[str, Any]], name_to_index: Dict[str, int]) -> str:
    lines: List[str] = []
    for box in boxes:
        class_index = name_to_index.get(str(box.get("name") or ""))
        if class_index is None:
            continue
        try:
            x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        except (KeyError, TypeError, ValueError):
            continue
        w = min(1.0, max(0.0, w))
        h = min(1.0, max(0.0, h))
        if w <= 0 or h <= 0:
            continue
        lines.append("%d %.6f %.6f %.6f %.6f" % (class_index, x, y, w, h))
    return "\n".join(lines) + ("\n" if lines else "")


def build_online_training_augmentation(
    snapshot_root: Path,
    class_names: Sequence[str],
    output_dir: Path,
    params: Dict[str, Any],
    copies: int,
    seed: int = ALIGNED_DEFAULT_SEED,
    progress: Optional[Callable[[int, int], None]] = None,
    cancel: Optional[Callable[[], None]] = None,
    copies_mode: str = "fixed",
) -> Dict[str, Any]:
    """Materialize the active scheme for in-studio training without user export.

    Original snapshot training images are kept and ``copies`` augmented versions
    are generated with the *same* pipeline as offline export.  Validation/test
    images are never augmented and continue to point at the immutable snapshot.
    """
    snapshot_root = Path(snapshot_root)
    output_dir = Path(output_dir)
    copies_mode = offline_params.validate_copies_mode(copies_mode)
    active_keys = offline_params.active_categories(params) if copies_mode == "active_categories" else []
    if copies_mode == "active_categories":
        plan: List[Tuple[int, Optional[str]]] = [(i + 1, key) for i, key in enumerate(active_keys)]
    else:
        plan = [(variant, None) for variant in range(1, int(copies) + 1)]
    total_variants = len(plan)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    train_images_out = output_dir / "images" / "train"
    train_labels_out = output_dir / "labels" / "train"
    train_images_out.mkdir(parents=True, exist_ok=True)
    train_labels_out.mkdir(parents=True, exist_ok=True)
    train_images_in = snapshot_root / "images" / "train"
    train_labels_in = snapshot_root / "labels" / "train"
    name_to_index = {str(name): index for index, name in enumerate(class_names)}
    records: List[Dict[str, Any]] = []
    original_images = 0
    original_negatives = 0
    for image_path in sorted(train_images_in.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS or not image_path.is_file():
            continue
        original_images += 1
        label_path = train_labels_in / (image_path.stem + ".txt")
        if not label_path.exists():
            raise ValueError("训练快照缺少标签：%s" % label_path)
        dst_image = train_images_out / image_path.name
        dst_label = train_labels_out / label_path.name
        try:
            os.link(str(image_path), str(dst_image))
        except OSError:
            shutil.copy2(str(image_path), str(dst_image))
        try:
            os.link(str(label_path), str(dst_label))
        except OSError:
            shutil.copy2(str(label_path), str(dst_label))
        boxes = _yolo_txt_to_boxes(label_path, class_names)
        if boxes:
            records.append(
                {
                    "idx": len(records),
                    "path": image_path,
                    "stem": image_path.stem,
                    "boxes": boxes,
                }
            )
        else:
            original_negatives += 1
    cache: Dict[int, Tuple[Image.Image, List[Dict[str, Any]]]] = {}
    cache_limit = 32

    def load_record(index: int) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        cached = cache.get(index)
        if cached is not None:
            return cached
        record = records[index]
        image = _load_rgb(record["path"])
        boxes = [dict(box) for box in record["boxes"]]
        if len(cache) >= cache_limit:
            cache.pop(next(iter(cache)))
        cache[index] = (image, boxes)
        return image, boxes

    augmented_images = 0
    zero_box_augmented = 0
    for record in records:
        if cancel:
            cancel()
        idx = int(record["idx"])
        anchor_image, anchor_boxes = load_record(idx)
        for variant, selected_category in plan:
            if cancel:
                cancel()
            if selected_category:
                category_index = offline_params.PROBABILITY_KEYS.index(selected_category) + 1
                rng = random.Random(seed + idx * 1000003 + category_index * 7919)
            else:
                rng = random.Random(seed + idx * 1000003 + variant * 7919)
            angle = None
            if params.get("rotate_any"):
                angle = geom.choose_angle(
                    float(params["angle_min"]),
                    float(params["angle_max"]),
                    str(params.get("angle_mode") or "random"),
                    idx,
                    variant,
                    len(records),
                    total_variants,
                    rng,
                )
            base_image: Image.Image = anchor_image
            base_boxes: Sequence[Dict[str, Any]] = anchor_boxes
            selected_for_pipeline: Optional[str] = selected_category
            selected_categories_for_pipeline: Optional[Sequence[str]] = None
            mosaic_triggered = False
            if copies_mode == "fixed":
                chosen = _draw_fixed_categories(params, rng)
                mosaic_triggered = "mosaic" in chosen
                selected_categories_for_pipeline = [key for key in chosen if key != "mosaic"]
            elif selected_category == "mosaic":
                mosaic_triggered = True
            if mosaic_triggered:
                partners: List[Tuple[Image.Image, Sequence[Dict[str, Any]]]] = []
                if len(records) > 1:
                    for partner_idx in _partner_indices(len(records), idx, rng, 3):
                        try:
                            partners.append(load_record(partner_idx))
                        except Exception:
                            continue
                base_image, base_boxes = _compose_mosaic(anchor_image, anchor_boxes, partners, rng)
                if copies_mode == "active_categories":
                    selected_for_pipeline = "__global_only__"
            out_image, out_boxes, _ = _augment_pipeline(
                base_image,
                base_boxes,
                params,
                rng,
                angle=angle,
                selected_category=selected_for_pipeline,
                selected_categories=selected_categories_for_pipeline,
            )
            out_stem = "%s__online_aug%02d" % (record["stem"], variant)
            _save_jpeg(out_image, train_images_out / (out_stem + ".jpg"), quality=92)
            (train_labels_out / (out_stem + ".txt")).write_text(
                _boxes_to_yolo_txt(out_boxes, name_to_index), encoding="utf-8"
            )
            augmented_images += 1
            if not out_boxes:
                zero_box_augmented += 1
        if progress:
            progress(idx + 1, len(records))
    data = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": str((snapshot_root / "images" / "val").resolve()),
        "names": {index: str(name) for index, name in enumerate(class_names)},
    }
    test_dir = snapshot_root / "images" / "test"
    if test_dir.is_dir():
        data["test"] = str(test_dir.resolve())
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {
        "data_yaml": str(yaml_path),
        "root": str(output_dir.resolve()),
        "original_train_images": original_images,
        "original_negatives": original_negatives,
        "positive_sources": len(records),
        "augmented_images": augmented_images,
        "images_train_total": original_images + augmented_images,
        "zero_box_augmented": zero_box_augmented,
        "copies_mode": copies_mode,
        "active_categories": active_keys,
        "augmented_per_positive_source": total_variants,
    }


def run_project_offline(
    project_id: str,
    base_path: str,
    copies: int,
    params: Optional[Dict[str, Any]] = None,
    preset: str = "standard",
    progress: Optional[Callable[[int, int], None]] = None,
    seed: int = ALIGNED_DEFAULT_SEED,
    label_override: Optional[str] = None,
    copies_mode: str = "fixed",
) -> Dict[str, Any]:
    project = store.get_project(project_id)
    if not project:
        raise ValueError("项目不存在")
    resolved = offline_params.resolve_config(preset, params, copies, seed)
    if label_override:
        resolved["label"] = str(label_override)
        resolved["customized"] = True
    copies = resolved["copies"]
    seed = resolved["seed"]
    runtime_params = resolved["params"]
    copies_mode = offline_params.validate_copies_mode(copies_mode)
    active_keys = offline_params.active_categories(runtime_params) if copies_mode == "active_categories" else []
    effective_copies = len(active_keys) if copies_mode == "active_categories" else copies
    records, _ = _project_sources(project_id)
    if not records:
        raise ValueError("没有可增强的已确认训练图片（需要带标注框）")
    output_parent = Path(base_path).expanduser()
    if not output_parent.is_absolute():
        raise ValueError("增强后保存路径必须填写绝对路径")
    if output_parent.exists() and not output_parent.is_dir():
        raise ValueError("增强后保存路径不是文件夹")
    output_parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    output_dir = _unique_output_dir(
        output_parent,
        "%s_%s_%s" % (_safe_name(project["name"]), resolved["label"].replace(" · ", "_"), _stamp()),
    )
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    rows: List[Dict[str, Any]] = []
    class_counts: Counter = Counter()
    source_objects = 0

    def load_partner(index: int) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        row = records[index]
        return _load_rgb(Path(row["image_path"])), [dict(box) for box in row["boxes"]]

    for index, source in enumerate(records):
        anchor = _load_rgb(Path(source["image_path"]))
        original_bytes = Path(source["image_path"]).read_bytes() if Path(source["image_path"]).suffix.lower() in (".jpg", ".jpeg") else None
        result = generate_source_outputs(
            source,
            index,
            records,
            anchor,
            source["boxes"],
            load_partner,
            images_dir,
            labels_dir,
            copies,
            runtime_params,
            seed,
            original_bytes=original_bytes,
            copies_mode=copies_mode,
        )
        source_objects += len(source["boxes"])
        rows.extend(result["rows"])
        class_counts.update(result["class_counts"])
        if progress:
            progress(index + 1, len(records))
    rows.sort(key=lambda row: (row["source_id"], 0 if row["kind"] == "original" else 1, row["variant"]))
    original_images = len(records)
    augmented_images = original_images * effective_copies
    summary: Dict[str, Any] = {
        "generated_at": store.now_iso(),
        "source": "project:%s" % project_id,
        "project": project["name"],
        "output_dir": str(output_dir),
        "preset": resolved["preset"],
        "preset_label": resolved["label"],
        "schema_version": resolved["schema_version"],
        "customized": resolved["customized"],
        "params": runtime_params,
        "copies_mode": copies_mode,
        "copies_per_image": effective_copies,
        "active_categories": active_keys,
        "seed": seed,
        "source_images": original_images,
        "source_objects": source_objects,
        "original_images": original_images,
        "augmented_images": augmented_images,
        "total_images": original_images + augmented_images,
        "total_labels": original_images + augmented_images,
        "errors": [],
        "error_count": 0,
        "duration_seconds": round(time.time() - started, 2),
    }
    _write_common_files(output_dir, summary, rows, class_counts)
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="离线增强 Pascal VOC zip 数据集（几何参考 data-aug-tool + 我们的 Mosaic/颜色/擦除）"
    )
    parser.add_argument("--source", required=True, help="包含 zip 数据集的文件夹")
    parser.add_argument("--output-parent", required=True, help="输出父文件夹；会自动新建子文件夹")
    parser.add_argument("--preset", default="standard", choices=sorted(offline_params.OFFLINE_AUGMENT_PRESETS))
    parser.add_argument("--params-file", default="", help="UI 复制的自定义参数 JSON 文件")
    parser.add_argument("--copies", type=int, default=1, help="每个原图生成增强图份数 1-%d" % offline_params.MAX_COPIES)
    parser.add_argument("--copies-mode", default="fixed", choices=["fixed", "active_categories"], help="fixed=固定份数按概率随机；active_categories=每个非零占比类别各 1 份")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=offline_params.DEFAULT_SEED)
    args = parser.parse_args()
    if args.params_file:
        resolved = offline_params.read_custom_params_file(
            Path(args.params_file), args.preset, args.copies, args.seed, args.copies_mode
        )
    else:
        resolved = offline_params.resolve_config(args.preset, {}, args.copies, args.seed)
        resolved["copies_mode"] = offline_params.validate_copies_mode(args.copies_mode)
    preset = resolved["preset"]
    copies = resolved["copies"]
    runtime_params = resolved["params"]
    seed = resolved["seed"]
    copies_mode = resolved["copies_mode"]
    summary = augment_zip_dataset(
        Path(args.source),
        Path(args.output_parent),
        preset=preset,
        copies=copies,
        params=runtime_params,
        copies_mode=copies_mode,
        label_override=resolved.get("label_override"),
        workers=args.workers or None,
        seed=seed,
        limit=args.limit or None,
        progress=lambda done, total: print("PROGRESS %d/%d" % (done, total), flush=True) if done % 50 == 0 or done == total else None,
    )
    print(json.dumps({
        "output_dir": summary["output_dir"],
        "source_images": summary["source_images"],
        "original_images": summary["original_images"],
        "augmented_images": summary["augmented_images"],
        "total_images": summary["total_images"],
        "total_labels": summary["total_labels"],
        "class_count": summary.get("class_count"),
        "total_objects": summary.get("total_objects"),
        "duration_seconds": summary.get("duration_seconds"),
        "error_count": summary.get("error_count"),
        "preset": summary.get("preset"),
        "preset_label": summary.get("preset_label"),
        "schema_version": summary.get("schema_version"),
        "copies_mode": summary.get("copies_mode"),
        "copies_per_image": summary.get("copies_per_image"),
        "active_categories": summary.get("active_categories"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
