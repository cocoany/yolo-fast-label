from __future__ import annotations

import io
import math
import random
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import importer, store


WIDTH, HEIGHT = 640, 420


def _hex_to_rgb(color: str) -> Tuple[int, int, int]:
    value = color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore


def _font(size: int) -> Any:
    for candidate in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _background(rng: random.Random, location: str) -> Image.Image:
    if location == "city":
        top, bottom = (193, 211, 226), (231, 222, 204)
    elif location == "park":
        top, bottom = (183, 213, 184), (217, 224, 190)
    else:
        top, bottom = (189, 207, 224), (226, 218, 202)
    image = Image.new("RGB", (WIDTH, HEIGHT), top)
    draw = ImageDraw.Draw(image)
    horizon = rng.randint(145, 190)
    for y in range(horizon):
        blend = y / max(1, horizon)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * blend) for i in range(3))
        draw.line([(0, y), (WIDTH, y)], fill=color)
    far = (111, 135, 128) if location != "city" else (112, 125, 139)
    for _ in range(6):
        x = rng.randint(-40, WIDTH)
        w = rng.randint(70, 160)
        h = rng.randint(30, 85)
        draw.rectangle([x, horizon - h, x + w, horizon + 6], fill=far)
    draw.rectangle([0, horizon, WIDTH, HEIGHT], fill=(72, 78, 83))
    draw.polygon(
        [(WIDTH // 2 - 46, horizon), (WIDTH // 2 + 46, horizon), (WIDTH - 80, HEIGHT), (80, HEIGHT)],
        fill=(93, 98, 102),
    )
    for i in range(5):
        y1 = horizon + 18 + i * 44
        y2 = y1 + 15 + i * 6
        spread = (y1 - horizon) * 1.35 + 12
        draw.line([(WIDTH // 2, y1), (WIDTH // 2, y2)], fill=(230, 218, 170), width=5 + i * 2)
    for _ in range(15):
        x = rng.randint(0, WIDTH)
        y = rng.randint(horizon + 8, HEIGHT - 8)
        draw.ellipse([x, y, x + rng.randint(2, 9), y + rng.randint(1, 3)], fill=(84, 89, 94))
    image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
    return image


def _vehicle(
    image: Image.Image, rng: random.Random, x: int, y: int, w: int, h: int
) -> None:
    draw = ImageDraw.Draw(image)
    body = rng.choice([(196, 67, 51), (52, 97, 139), (218, 203, 165), (72, 122, 104), (193, 143, 52)])
    dark = tuple(max(0, int(c * 0.62)) for c in body)
    draw.ellipse([x - 2, y + h - 10, x + w + 2, y + h + 3], fill=(31, 35, 39))
    draw.rounded_rectangle([x, y + h * 0.27, x + w, y + h], radius=max(8, int(h * 0.18)), fill=body)
    draw.polygon(
        [
            (x + w * 0.2, y + h * 0.32),
            (x + w * 0.34, y + h * 0.04),
            (x + w * 0.68, y + h * 0.04),
            (x + w * 0.82, y + h * 0.32),
        ],
        fill=body,
    )
    draw.polygon(
        [
            (x + w * 0.27, y + h * 0.28),
            (x + w * 0.37, y + h * 0.10),
            (x + w * 0.50, y + h * 0.10),
            (x + w * 0.50, y + h * 0.28),
        ],
        fill=(170, 208, 220),
    )
    draw.polygon(
        [
            (x + w * 0.54, y + h * 0.10),
            (x + w * 0.67, y + h * 0.10),
            (x + w * 0.75, y + h * 0.28),
            (x + w * 0.54, y + h * 0.28),
        ],
        fill=(156, 197, 212),
    )
    draw.line([(x, y + h * 0.73), (x + w, y + h * 0.73)], fill=dark, width=2)
    wheel_r = max(8, int(h * 0.14))
    for cx in (x + w * 0.22, x + w * 0.80):
        draw.ellipse(
            [cx - wheel_r, y + h - wheel_r, cx + wheel_r, y + h + wheel_r * 0.3],
            fill=(26, 29, 31),
        )
        draw.ellipse(
            [cx - wheel_r * 0.42, y + h - wheel_r * 0.45, cx + wheel_r * 0.42, y + h + wheel_r * 0.02],
            fill=(156, 163, 166),
        )


def _person(image: Image.Image, rng: random.Random, x: int, y: int, w: int, h: int) -> None:
    draw = ImageDraw.Draw(image)
    palette = [(42, 88, 132), (176, 76, 64), (62, 118, 96), (117, 84, 143), (64, 69, 76)]
    coat = rng.choice(palette)
    pants = (38, 45, 58) if rng.random() < 0.7 else (85, 72, 59)
    head_r = max(6, int(w * 0.25))
    head_cx = x + w * 0.5
    head_cy = y + head_r + 2
    draw.ellipse([head_cx - head_r, y, head_cx + head_r, y + head_r * 2], fill=(215, 176, 142))
    draw.ellipse(
        [head_cx - head_r, y - 1, head_cx + head_r, y + head_r * 0.9],
        fill=rng.choice([(50, 41, 35), (83, 64, 45), (34, 38, 44)]),
    )
    draw.rounded_rectangle(
        [x + w * 0.13, y + head_r * 2 - 2, x + w * 0.87, y + h * 0.63],
        radius=max(4, int(w * 0.12)),
        fill=coat,
    )
    leg_top = y + h * 0.58
    draw.rectangle([x + w * 0.23, leg_top, x + w * 0.47, y + h], fill=pants)
    draw.rectangle([x + w * 0.53, leg_top, x + w * 0.77, y + h], fill=pants)
    draw.rounded_rectangle([x + w * 0.16, y + h - 7, x + w * 0.46, y + h + 2], radius=3, fill=(31, 33, 36))
    draw.rounded_rectangle([x + w * 0.54, y + h - 7, x + w * 0.84, y + h + 2], radius=3, fill=(31, 33, 36))
    draw.line([(x + w * 0.17, y + h * 0.30), (x + w * 0.04, y + h * 0.56)], fill=coat, width=max(4, int(w * 0.16)))
    draw.line([(x + w * 0.83, y + h * 0.30), (x + w * 0.96, y + h * 0.56)], fill=coat, width=max(4, int(w * 0.16)))


def _make_scene(
    rng: random.Random, class_names: List[str], negative: bool = False
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    location = rng.choice(["city", "park", "road"])
    image = _background(rng, location)
    boxes: List[Dict[str, Any]] = []
    if negative:
        return image, boxes
    occupied: List[Tuple[int, int, int, int]] = []
    count = rng.randint(1, 3)
    for _ in range(count):
        name = rng.choice(class_names)
        for _attempt in range(25):
            if name == "车辆":
                w = rng.randint(86, 158)
                h = int(w * rng.uniform(0.44, 0.56))
                x = rng.randint(34, WIDTH - w - 34)
                y = rng.randint(215, HEIGHT - h - 34)
            else:
                h = rng.randint(82, 138)
                w = int(h * rng.uniform(0.35, 0.43))
                x = rng.randint(36, WIDTH - w - 36)
                y = rng.randint(178, HEIGHT - h - 38)
            rect = (x - 6, y - 6, x + w + 6, y + h + 6)
            overlap = False
            for old in occupied:
                if not (rect[2] < old[0] or rect[0] > old[2] or rect[3] < old[1] or rect[1] > old[3]):
                    overlap = True
                    break
            if overlap:
                continue
            occupied.append(rect)
            if name == "车辆":
                _vehicle(image, rng, x, y, w, h)
            else:
                _person(image, rng, x, y, w, h)
            boxes.append(
                {
                    "class_id": "车辆" if name == "车辆" else "行人",
                    "x": (x + w / 2) / WIDTH,
                    "y": (y + h / 2) / HEIGHT,
                    "w": w / WIDTH,
                    "h": h / HEIGHT,
                    "label": name,
                }
            )
            break
    return image, boxes


def create_demo_project() -> Dict[str, Any]:
    project = store.create_project("演示：道路目标", is_demo=True)
    pid = project["id"]
    vehicle = store.add_class(pid, "车辆")
    person = store.add_class(pid, "行人")
    class_keys = {"车辆": vehicle["key"], "行人": person["key"]}
    rng = random.Random(20261229)
    # 31 confirmed positives + 3 confirmed negatives + 14 model-ready unlabeled images.
    plan = [("pos", 31), ("neg", 3), ("unlabeled", 14)]
    index = 0
    for kind, count in plan:
        for _ in range(count):
            index += 1
            positive = kind != "neg"
            image, boxes = _make_scene(rng, ["车辆", "行人"], negative=not positive)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=91, optimize=True)
            filename = "road_demo_%03d.jpg" % index
            status, row = importer.import_image_bytes(pid, filename, buf.getvalue(), source="demo")
            if status != "imported" or not row:
                continue
            if kind == "unlabeled":
                continue
            if kind == "neg":
                store.update_labels(pid, row["id"], [], "negative")
            else:
                normalized = []
                for box in boxes:
                    normalized.append(
                        {
                            "class_id": class_keys[box["label"]],
                            "x": round(box["x"], 6),
                            "y": round(box["y"], 6),
                            "w": round(box["w"], 6),
                            "h": round(box["h"], 6),
                        }
                    )
                store.update_labels(pid, row["id"], normalized, "confirm")
    return project
