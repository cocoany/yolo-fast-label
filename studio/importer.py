from __future__ import annotations

import hashlib
import io
import sqlite3
from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image, ImageOps

from . import config, store


def import_image_bytes(
    project_id: str, filename: str, data: bytes, source: str = "upload"
) -> Tuple[str, Dict[str, Any] | None]:
    """Validate and persist one image.

    Returns ("imported" | "duplicate" | "invalid", image or None).
    Raises ValueError for unsupported or oversized input in interactive uploads.
    """
    name = Path(filename or "image").name
    ext = Path(name).suffix.lower()
    if ext not in config.IMAGE_EXTENSIONS:
        return "invalid", None
    if len(data) == 0 or len(data) > config.MAX_UPLOAD_BYTES:
        raise ValueError("图片为空或超过单张 80MB 限制")
    sha256 = hashlib.sha256(data).hexdigest()
    duplicate = store.find_image_by_sha(project_id, sha256)
    if duplicate:
        return "duplicate", duplicate
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            transposed = ImageOps.exif_transpose(img)
            transposed.load()
            width, height = transposed.size
    except Exception:
        return "invalid", None
    if width < 8 or height < 8:
        return "invalid", None

    image_id = store.new_id("i_")
    stored_name = image_id + ext
    folder = config.images_dir(project_id)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / stored_name
    target.write_bytes(data)
    try:
        store.insert_image(
            project_id,
            image_id=image_id,
            filename=name,
            stored_name=stored_name,
            width=width,
            height=height,
            sha256=sha256,
            source=source,
        )
    except sqlite3.IntegrityError:
        try:
            target.unlink()
        except OSError:
            pass
        return "duplicate", store.find_image_by_sha(project_id, sha256)
    return "imported", store.get_image(project_id, image_id)


def list_image_files(path: Path) -> list:
    if path.is_file():
        return [path] if path.suffix.lower() in config.IMAGE_EXTENSIONS else []
    found = []
    for item in path.rglob("*"):
        try:
            if item.is_file() and item.suffix.lower() in config.IMAGE_EXTENSIONS:
                # Skip hidden/system directories produced by common sync tools.
                if any(part.startswith(".") for part in item.relative_to(path).parts):
                    continue
                found.append(item)
        except OSError:
            continue
    return found
