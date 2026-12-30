"""Label-preserving geometric transforms for offline augmentation.

Geometry follows the same conventions as the reference ``data-aug-tool``
(``augment/geometry.py`` and ``augment/transforms.py``): bounding boxes are
stored in normalized ``x/y/w/h`` form; arbitrary rotation applies the exact
same affine matrix to the image and to the four box corners; rotations by
90/180/270 degrees are exact; random crop drops boxes outside the crop and
clips partially visible boxes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


Box = Dict[str, Any]


def _to_px(box: Box, width: int, height: int) -> Tuple[float, float, float, float]:
    cx, cy = float(box["x"]) * width, float(box["y"]) * height
    bw, bh = float(box["w"]) * width, float(box["h"]) * height
    return cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0


def _from_px(
    box: Box,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    *,
    clipped: bool = False,
    min_px: float = 1.0,
) -> Optional[Box]:
    x1 = max(0.0, min(float(x1), float(width)))
    x2 = max(0.0, min(float(x2), float(width)))
    y1 = max(0.0, min(float(y1), float(height)))
    y2 = max(0.0, min(float(y2), float(height)))
    if width <= 0 or height <= 0 or x2 - x1 < min_px or y2 - y1 < min_px:
        return None
    item = dict(box)
    item["x"] = ((x1 + x2) / 2.0) / width
    item["y"] = ((y1 + y2) / 2.0) / height
    item["w"] = (x2 - x1) / width
    item["h"] = (y2 - y1) / height
    if clipped:
        item["truncated"] = 1
    return item


def flip_boxes(boxes: Sequence[Box], horizontal: bool) -> List[Box]:
    result: List[Box] = []
    for box in boxes:
        copy = dict(box)
        if horizontal:
            copy["x"] = 1.0 - float(box["x"])
        else:
            copy["y"] = 1.0 - float(box["y"])
        result.append(copy)
    return result


def flip_image(image: Image.Image, boxes: Sequence[Box], horizontal: bool) -> Tuple[Image.Image, List[Box]]:
    method = Image.Transpose.FLIP_LEFT_RIGHT if horizontal else Image.Transpose.FLIP_TOP_BOTTOM
    return image.transpose(method), flip_boxes(boxes, horizontal)


def rotate90_boxes(boxes: Sequence[Box], k: int) -> List[Box]:
    k %= 4
    if k == 0:
        return [dict(box) for box in boxes]
    result: List[Box] = []
    for box in boxes:
        copy = dict(box)
        cx, cy, bw, bh = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        if k == 1:  # 90 degrees clockwise: (x, y) -> (1-y, x)
            copy.update({"x": 1.0 - cy, "y": cx, "w": bh, "h": bw})
        elif k == 2:  # 180 degrees
            copy.update({"x": 1.0 - cx, "y": 1.0 - cy, "w": bw, "h": bh})
        else:  # 270 degrees clockwise
            copy.update({"x": cy, "y": 1.0 - cx, "w": bh, "h": bw})
        result.append(copy)
    return result


def rotate90_image(image: Image.Image, boxes: Sequence[Box], k: int) -> Tuple[Image.Image, List[Box]]:
    k %= 4
    if k == 0:
        return image.copy(), [dict(box) for box in boxes]
    # PIL ROTATE_270 is 90 degrees clockwise (reference k=1).
    method = {
        1: Image.Transpose.ROTATE_270,
        2: Image.Transpose.ROTATE_180,
        3: Image.Transpose.ROTATE_90,
    }[k]
    return image.transpose(method), rotate90_boxes(boxes, k)


def rotate_corners_aabb(box: Box, matrix: np.ndarray, width: int, height: int) -> Optional[Box]:
    x1, y1, x2, y2 = _to_px(box, width, height)
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    xs: List[float] = []
    ys: List[float] = []
    for x, y in corners:
        nx = float(matrix[0, 0]) * x + float(matrix[0, 1]) * y + float(matrix[0, 2])
        ny = float(matrix[1, 0]) * x + float(matrix[1, 1]) * y + float(matrix[1, 2])
        xs.append(nx)
        ys.append(ny)
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    clipped = min_x < 0.0 or min_y < 0.0 or max_x > width or max_y > height
    return _from_px(box, min_x, min_y, max_x, max_y, width, height, clipped=clipped)


def rotate_arbitrary(
    image: Image.Image,
    boxes: Sequence[Box],
    angle: float,
    border_mode: str = "constant",
    border_value: int = 0,
) -> Tuple[Image.Image, List[Box]]:
    """Rotate around the image center; angle sign matches cv2.warpAffine."""
    width, height = image.size
    if abs(float(angle)) < 1e-9:
        return image.copy(), [dict(box) for box in boxes]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), float(angle), 1.0)
    source = np.asarray(image.convert("RGB"))
    mode = cv2.BORDER_REFLECT_101 if border_mode == "reflect" else cv2.BORDER_CONSTANT
    value = int(max(0, min(255, int(border_value))))
    output = cv2.warpAffine(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=mode,
        borderValue=(value, value, value),
    )
    new_boxes: List[Box] = []
    for box in boxes:
        transformed = rotate_corners_aabb(box, matrix, width, height)
        if transformed is not None:
            new_boxes.append(transformed)
    return Image.fromarray(output, "RGB"), new_boxes


def scale_to_original(
    image: Image.Image,
    boxes: Sequence[Box],
    factor: float,
    fill_value: int = 0,
) -> Tuple[Image.Image, List[Box]]:
    """Resize by ``factor`` then center-crop (zoom in) or center-pad (zoom out).

    The output always has the original image dimensions.
    """
    width, height = image.size
    factor = float(factor)
    if factor <= 0:
        return image.copy(), [dict(box) for box in boxes]
    sw = max(1, int(round(width * factor)))
    sh = max(1, int(round(height * factor)))
    source = np.asarray(image.convert("RGB"))
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(source, (sw, sh), interpolation=interp)

    if sw >= width and sh >= height:
        x0, y0 = (sw - width) // 2, (sh - height) // 2
        output = np.ascontiguousarray(resized[y0:y0 + height, x0:x0 + width])
        new_boxes: List[Box] = []
        for box in boxes:
            x1, y1, x2, y2 = _to_px(box, sw, sh)
            clipped = x1 < x0 or y1 < y0 or x2 > x0 + width or y2 > y0 + height
            transformed = _from_px(box, x1 - x0, y1 - y0, x2 - x0, y2 - y0, width, height, clipped=clipped)
            if transformed is not None:
                new_boxes.append(transformed)
        return Image.fromarray(output, "RGB"), new_boxes

    x0, y0 = (width - sw) // 2, (height - sh) // 2
    value = int(max(0, min(255, int(fill_value))))
    output = np.full((height, width, 3), value, dtype=np.uint8)
    output[y0:y0 + sh, x0:x0 + sw] = resized
    new_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = _to_px(box, sw, sh)
        transformed = _from_px(box, x1 + x0, y1 + y0, x2 + x0, y2 + y0, width, height)
        if transformed is not None:
            new_boxes.append(transformed)
    return Image.fromarray(output, "RGB"), new_boxes


def random_crop(
    image: Image.Image,
    boxes: Sequence[Box],
    ratio: float,
    left: int,
    top: int,
) -> Tuple[Image.Image, List[Box]]:
    """Crop a ``ratio`` region at (left, top), then resize back to the full size."""
    width, height = image.size
    crop_w = max(1, int(round(width * float(ratio))))
    crop_h = max(1, int(round(height * float(ratio))))
    left = max(0, min(int(left), max(0, width - crop_w)))
    top = max(0, min(int(top), max(0, height - crop_h)))
    source = np.asarray(image.convert("RGB"))
    cropped = source[top:top + crop_h, left:left + crop_w]
    output = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    new_boxes: List[Box] = []
    for box in boxes:
        x1, y1, x2, y2 = _to_px(box, width, height)
        ix1, iy1 = max(x1, float(left)), max(y1, float(top))
        ix2, iy2 = min(x2, float(left + crop_w)), min(y2, float(top + crop_h))
        if ix2 - ix1 < 1.0 or iy2 - iy1 < 1.0:
            continue
        clipped = ix1 > x1 or iy1 > y1 or ix2 < x2 or iy2 < y2
        # Reference crop_px: normalized to the crop region, then scaled to output.
        transformed = _from_px(
            box,
            (ix1 - left) / crop_w * width,
            (iy1 - top) / crop_h * height,
            (ix2 - left) / crop_w * width,
            (iy2 - top) / crop_h * height,
            width,
            height,
            clipped=clipped,
        )
        if transformed is not None:
            new_boxes.append(transformed)
    return Image.fromarray(np.ascontiguousarray(output), "RGB"), new_boxes


def choose_angle(
    angle_min: float,
    angle_max: float,
    mode: str,
    source_index: int,
    variant: int,
    source_count: int,
    copies: int,
    rng,
) -> float:
    """Pick an angle; ``even`` matches the reference tool's global even schedule.

    Reference iterates all sources for variant 1, then all sources for variant 2,
    and assigns linspace(min, max, total)[position].
    """
    if mode != "even":
        return float(rng.uniform(angle_min, angle_max))
    total = max(1, int(source_count) * int(copies))
    if total <= 1:
        return (float(angle_min) + float(angle_max)) / 2.0
    position = (int(variant) - 1) * int(source_count) + int(source_index)
    position = max(0, min(total - 1, position))
    return float(angle_min) + (float(angle_max) - float(angle_min)) * position / float(total - 1)
