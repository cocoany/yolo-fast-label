from __future__ import annotations

import math
import random
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from . import config, store


def _rgb(hex_color: str) -> Tuple[int, int, int]:
    value = hex_color.lstrip("#")
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore
    except Exception:
        return (232, 93, 63)


def _font(size: int = 15) -> Any:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for candidate in candidates:
        try:
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_boxes(
    image: Image.Image, boxes: List[Dict[str, Any]], class_map: Dict[str, Dict[str, Any]]
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _font(15)
    w, h = canvas.size
    for box in boxes:
        cls = class_map.get(box.get("class_id"))
        if not cls:
            continue
        x, y, bw, bh = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        x1, y1 = max(0, int((x - bw / 2) * w)), max(0, int((y - bh / 2) * h))
        x2, y2 = min(w - 1, int((x + bw / 2) * w)), min(h - 1, int((y + bh / 2) * h))
        if x2 <= x1 or y2 <= y1:
            continue
        color = _rgb(cls["color"])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = cls["name"]
        try:
            text_box = draw.textbbox((0, 0), label, font=font)
            tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        except Exception:
            tw, th = 44, 16
        ty = max(0, y1 - th - 6)
        draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=color)
        draw.text((x1 + 5, ty + 1), label, fill=(255, 255, 255), font=font)
    return canvas


def _flip_boxes(boxes: List[Dict[str, Any]], horizontal: bool = True) -> List[Dict[str, Any]]:
    result = []
    for box in boxes:
        copy = dict(box)
        if horizontal:
            copy["x"] = 1.0 - float(box["x"])
        else:
            copy["y"] = 1.0 - float(box["y"])
        result.append(copy)
    return result


def _rotate_boxes(
    boxes: List[Dict[str, Any]], angle: float, width: int, height: int
) -> List[Dict[str, Any]]:
    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    result: List[Dict[str, Any]] = []
    for box in boxes:
        cx, cy = float(box["x"]) * width, float(box["y"]) * height
        bw, bh = float(box["w"]) * width, float(box["h"]) * height
        corners = [
            (cx - bw / 2, cy - bh / 2),
            (cx + bw / 2, cy - bh / 2),
            (cx + bw / 2, cy + bh / 2),
            (cx - bw / 2, cy + bh / 2),
        ]
        rotated = []
        for px, py in corners:
            dx, dy = px - width / 2, py - height / 2
            rx = dx * cos_t + dy * sin_t
            ry = -dx * sin_t + dy * cos_t
            rotated.append((rx + width / 2, ry + height / 2))
        xs = [p[0] for p in rotated]
        ys = [p[1] for p in rotated]
        x1, x2 = max(0.0, min(xs)), min(float(width), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(height), max(ys))
        nw, nh = (x2 - x1) / width, (y2 - y1) / height
        if nw < 0.004 or nh < 0.004:
            continue
        copy = dict(box)
        copy["x"] = ((x1 + x2) / 2) / width
        copy["y"] = ((y1 + y2) / 2) / height
        copy["w"] = nw
        copy["h"] = nh
        result.append(copy)
    return result


def _crop_boxes(
    boxes: List[Dict[str, Any]], crop: Tuple[int, int, int, int], width: int, height: int
) -> List[Dict[str, Any]]:
    left, top, right, bottom = crop
    crop_w, crop_h = max(1, right - left), max(1, bottom - top)
    result: List[Dict[str, Any]] = []
    for box in boxes:
        x1 = (float(box["x"]) - float(box["w"]) / 2) * width
        x2 = (float(box["x"]) + float(box["w"]) / 2) * width
        y1 = (float(box["y"]) - float(box["h"]) / 2) * height
        y2 = (float(box["y"]) + float(box["h"]) / 2) * height
        nx1, nx2 = max(left, x1), min(right, x2)
        ny1, ny2 = max(top, y1), min(bottom, y2)
        nw, nh = (nx2 - nx1) / crop_w, (ny2 - ny1) / crop_h
        if nw < 0.006 or nh < 0.006:
            continue
        copy = dict(box)
        copy["x"] = ((nx1 + nx2) / 2 - left) / crop_w
        copy["y"] = ((ny1 + ny2) / 2 - top) / crop_h
        copy["w"] = nw
        copy["h"] = nh
        result.append(copy)
    return result


def _shift_hue(image: Image.Image, amount: float) -> Image.Image:
    if amount <= 0:
        return image
    hsv = image.convert("HSV")
    hue, saturation, value = hsv.split()
    shift = int(round(amount * 255 * 1.2))
    hue = hue.point(lambda p: (p + shift) % 256)
    return Image.merge("HSV", (hue, saturation, value)).convert("RGB")


def _apply_preview_op(
    image: Image.Image,
    boxes: List[Dict[str, Any]],
    op: str,
    rng: random.Random,
    params: Dict[str, float],
) -> Tuple[Image.Image, List[Dict[str, Any]], str]:
    if op == "flip":
        return (
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            _flip_boxes(boxes, True),
            "水平翻转 · 框同步镜像（概率 %.2f）" % params["fliplr"],
        )
    if op == "flipud":
        return (
            image.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            _flip_boxes(boxes, False),
            "垂直翻转 · 框同步镜像（概率 %.2f）" % params["flipud"],
        )
    if op == "color":
        out = ImageEnhance.Brightness(image).enhance(1.0 + min(0.45, params["hsv_v"] * 0.45))
        out = ImageEnhance.Contrast(out).enhance(1.0 + min(0.35, params["hsv_v"] * 0.3))
        out = ImageEnhance.Color(out).enhance(1.0 + min(0.7, params["hsv_s"] * 0.65))
        out = _shift_hue(out, min(0.03, params["hsv_h"]))
        return out, [dict(box) for box in boxes], "颜色扰动 · 框不变"
    if op == "rotate":
        limit = max(0.0, min(float(params["degrees"]), 30.0))
        angle = rng.choice([-1, 1]) * rng.uniform(max(1.0, limit * 0.45), max(1.0, limit))
        out = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
        return (
            out,
            _rotate_boxes(boxes, angle, image.width, image.height),
            "旋转 %+.1f°（上限 %.0f°）· 框重新计算" % (angle, params["degrees"]),
        )
    if op == "jitter":
        width, height = image.size
        zoom = 1.0 + min(0.4, params["scale"] * 0.5) if params["scale"] > 0 else 1.12
        crop_w = max(16, int(round(width / zoom)))
        crop_h = max(16, int(round(height / zoom)))
        max_dx = max(0, int(round((width - crop_w) * max(0.3, params["translate"] * 3))))
        max_dy = max(0, int(round((height - crop_h) * max(0.3, params["translate"] * 3))))
        left = rng.randint(0, max_dx) if max_dx else 0
        top = rng.randint(0, max_dy) if max_dy else 0
        crop = (left, top, left + crop_w, top + crop_h)
        out = image.crop(crop).resize((width, height), Image.Resampling.BICUBIC)
        return (
            out,
            _crop_boxes(boxes, crop, width, height),
            "随机平移 / 缩放 · 框按裁剪重新计算",
        )
    if op == "erase":
        out = image.copy()
        draw = ImageDraw.Draw(out)
        width, height = out.size
        gray = tuple(int(c * 0.78) for c in out.resize((1, 1)).getpixel((0, 0)))
        for _ in range(max(1, int(round(params["erasing"] * 3)))):
            rw, rh = int(width * rng.uniform(0.04, 0.12)), int(height * rng.uniform(0.04, 0.12))
            rx, ry = rng.randint(0, max(0, width - rw)), rng.randint(0, max(0, height - rh))
            draw.rectangle([rx, ry, rx + rw, ry + rh], fill=gray)
        return out, [dict(box) for box in boxes], "随机擦除 · 模拟遮挡"
    return image.copy(), [dict(box) for box in boxes], "保持原图"


def _effective_preview_ops(params: Dict[str, float]) -> List[str]:
    ops: List[str] = []
    if params["fliplr"] > 0:
        ops.append("flip")
    if params["degrees"] > 0:
        ops.append("rotate")
    if params["hsv_s"] > 0 or params["hsv_v"] > 0 or params["hsv_h"] > 0:
        ops.append("color")
    if params["translate"] > 0 or params["scale"] > 0:
        ops.append("jitter")
    if params["erasing"] > 0:
        ops.append("erase")
    if params["mosaic"] > 0:
        ops.append("mosaic")
    if params["flipud"] > 0:
        ops.append("flipud")
    return ops[:6] if ops else ["none"]


def _load_image(project_id: str, row: Dict[str, Any]) -> Optional[Image.Image]:
    path = config.images_dir(project_id) / row["stored_name"]
    if not path.exists():
        return None
    try:
        with Image.open(path) as source:
            source.load()
            return ImageOps_fit(source, row["width"], row["height"])
    except Exception:
        return None


def _make_mosaic(
    images: List[Image.Image], width: int, height: int
) -> Image.Image:
    canvas = Image.new("RGB", (width, height), (24, 30, 26))
    half_w, half_h = width // 2, height // 2
    for index, image in enumerate(images[:4]):
        tile = image.resize((half_w, half_h), Image.Resampling.BICUBIC)
        canvas.paste(tile, ((index % 2) * half_w, (index // 2) * half_h))
    return canvas


def _mosaic_boxes(boxes_list: List[List[Dict[str, Any]]], width: int, height: int) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for index, boxes in enumerate(boxes_list[:4]):
        offset_x, offset_y = (index % 2) * 0.5, (index // 2) * 0.5
        for box in boxes:
            copy = dict(box)
            copy["x"] = (float(box["x"]) * 0.5) + offset_x
            copy["y"] = (float(box["y"]) * 0.5) + offset_y
            copy["w"] = float(box["w"]) * 0.5
            copy["h"] = float(box["h"]) * 0.5
            result.append(copy)
    return result


def make_previews(
    project_id: str, preset_name: str, params: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    try:
        resolved = config.resolve_augment(preset_name, params)
    except ValueError:
        raise
    runtime_params = resolved["params"]
    images = [
        img
        for img in store.get_confirmed_images(project_id)
        if img["status"] == "confirmed" and img.get("boxes")
    ]
    if not images:
        return []
    # Once a split exists, only training images are eligible. Before the first
    # training run there is no split yet, so confirmed images are preview samples.
    train_images = [img for img in images if img.get("split") == "train"]
    pool = train_images or images
    classes = {c["key"]: c for c in store.list_classes(project_id)}
    rng = random.Random()
    samples = rng.sample(pool, min(6, len(pool)))
    ops = _effective_preview_ops(runtime_params)
    folder = config.previews_dir(project_id)
    folder.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    for index, op in enumerate(ops):
        if op == "mosaic" and len(samples) >= 2:
            chosen = [samples[(index + j) % len(samples)] for j in range(min(4, len(samples)))]
            loaded = [(_load_image(project_id, row), row) for row in chosen]
            loaded = [(image, row) for image, row in loaded if image is not None]
            if not loaded:
                continue
            first_image, first_row = loaded[0]
            before = _draw_boxes(first_image, first_row.get("boxes", []), classes)
            mosaic = _make_mosaic([image for image, _ in loaded], first_image.width, first_image.height)
            merged = []
            for image, row in loaded:
                merged.extend(row.get("boxes", []))
            after = _draw_boxes(
                mosaic,
                _mosaic_boxes([row.get("boxes", []) for _, row in loaded], first_image.width, first_image.height),
                classes,
            )
            caption = "Mosaic 拼图（最多 4 张图，概率 %.2f）" % runtime_params["mosaic"]
            filename = first_row["filename"]
        else:
            row = samples[index % len(samples)]
            image = _load_image(project_id, row)
            if image is None:
                continue
            boxes = row.get("boxes", [])
            before = _draw_boxes(image, boxes, classes)
            after_image, after_boxes, caption = _apply_preview_op(
                image, boxes, op if op != "mosaic" else "none", rng, runtime_params
            )
            after = _draw_boxes(after_image, after_boxes, classes)
            filename = row["filename"]
        token = uuid.uuid4().hex[:10]
        before_name = "%s_%d_before.jpg" % (token, index)
        after_name = "%s_%d_after.jpg" % (token, index)
        before.save(folder / before_name, "JPEG", quality=88)
        after.save(folder / after_name, "JPEG", quality=88)
        results.append(
            {
                "filename": filename,
                "before": before_name,
                "after": after_name,
                "caption": caption,
                "op": op,
            }
        )
    return results


def ImageOps_fit(image: Image.Image, width: int, height: int) -> Image.Image:
    """Account for EXIF orientation without changing pixels unnecessarily."""
    try:
        from PIL import ImageOps

        transposed = ImageOps.exif_transpose(image)
    except Exception:
        transposed = image
    if transposed.size != (width, height):
        return transposed.resize((width, height))
    return transposed
