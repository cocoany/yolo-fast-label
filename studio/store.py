from __future__ import annotations

import json
import random
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from . import config


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:12]


def _connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS classes (
                project_id TEXT NOT NULL,
                key TEXT NOT NULL,
                name TEXT NOT NULL,
                color TEXT NOT NULL,
                position INTEGER NOT NULL,
                PRIMARY KEY (project_id, key)
            );
            CREATE TABLE IF NOT EXISTS images (
                project_id TEXT NOT NULL,
                id TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'unlabeled',
                boxes TEXT NOT NULL DEFAULT '[]',
                box_count INTEGER NOT NULL DEFAULT 0,
                min_score REAL,
                source TEXT NOT NULL DEFAULT 'manual',
                review_flag TEXT,
                split TEXT,
                group_key TEXT,
                model_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (project_id, id),
                UNIQUE (project_id, sha256)
            );
            CREATE INDEX IF NOT EXISTS idx_images_project_status
                ON images(project_id, status, created_at);
            CREATE TABLE IF NOT EXISTS snapshots (
                project_id TEXT NOT NULL,
                id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                manifest TEXT NOT NULL,
                PRIMARY KEY (project_id, id)
            );
            CREATE TABLE IF NOT EXISTS models (
                project_id TEXT NOT NULL,
                id TEXT NOT NULL,
                name TEXT NOT NULL,
                path TEXT NOT NULL,
                classes TEXT NOT NULL,
                class_names TEXT NOT NULL,
                metrics TEXT NOT NULL,
                snapshot_id TEXT NOT NULL,
                config TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (project_id, id)
            );
            CREATE TABLE IF NOT EXISTS external_models (
                project_id TEXT NOT NULL,
                id TEXT NOT NULL,
                name TEXT NOT NULL,
                path TEXT NOT NULL,
                architecture TEXT NOT NULL,
                architecture_label TEXT NOT NULL,
                architecture_source TEXT NOT NULL,
                classes TEXT NOT NULL,
                class_names TEXT NOT NULL,
                config TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (project_id, id)
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                payload TEXT NOT NULL DEFAULT '{}',
                result TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_project_created
                ON jobs(project_id, created_at);
            CREATE TABLE IF NOT EXISTS settings (
                project_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (project_id, key)
            );
            """
        )


def row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


# ---------------------------------------------------------------------------
# Projects and classes
# ---------------------------------------------------------------------------


def list_projects() -> List[Dict[str, Any]]:
    with db() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["stats"] = stats(item["id"])
        result.append(item)
    return result


def get_project(project_id: str) -> Optional[Dict[str, Any]]:
    with db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return row_to_dict(row)


def create_project(name: str, is_demo: bool = False, project_id: Optional[str] = None) -> Dict[str, Any]:
    pid = project_id or new_id("p_")
    created = now_iso()
    clean = name.strip()[:80] or "未命名项目"
    with db() as conn:
        conn.execute(
            "INSERT INTO projects(id, name, is_demo, created_at) VALUES (?, ?, ?, ?)",
            (pid, clean, 1 if is_demo else 0, created),
        )
    config.ensure_project_dirs(pid)
    return get_project(pid) or {}


def list_classes(project_id: str) -> List[Dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM classes WHERE project_id = ? ORDER BY position, key", (project_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def add_class(project_id: str, name: str) -> Dict[str, Any]:
    clean = name.strip()[:40]
    if not clean:
        raise ValueError("类别名称不能为空")
    with db() as conn:
        existing = conn.execute(
            "SELECT 1 FROM classes WHERE project_id = ? AND lower(name) = lower(?)",
            (project_id, clean),
        ).fetchone()
        if existing:
            raise ValueError("类别名称已经存在")
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM classes WHERE project_id = ?", (project_id,)
        ).fetchone()["n"]
        key = new_id("c_")
        color = config.CLASS_COLORS[count % len(config.CLASS_COLORS)]
        conn.execute(
            "INSERT INTO classes(project_id, key, name, color, position) VALUES (?, ?, ?, ?, ?)",
            (project_id, key, clean, color, count),
        )
    return {"project_id": project_id, "key": key, "name": clean, "color": color, "position": count}


def rename_class(project_id: str, key: str, name: str) -> Dict[str, Any]:
    clean = name.strip()[:40]
    if not clean:
        raise ValueError("类别名称不能为空")
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM classes WHERE project_id = ? AND key = ?", (project_id, key)
        ).fetchone()
        if not row:
            raise ValueError("类别不存在")
        duplicate = conn.execute(
            "SELECT 1 FROM classes WHERE project_id = ? AND lower(name) = lower(?) AND key != ?",
            (project_id, clean, key),
        ).fetchone()
        if duplicate:
            raise ValueError("类别名称已经存在")
        conn.execute(
            "UPDATE classes SET name = ? WHERE project_id = ? AND key = ?", (clean, project_id, key)
        )
    return {"project_id": project_id, "key": key, "name": clean}


def delete_class(project_id: str, key: str) -> None:
    with db() as conn:
        row = conn.execute(
            "SELECT 1 FROM classes WHERE project_id = ? AND key = ?", (project_id, key)
        ).fetchone()
        if not row:
            raise ValueError("类别不存在")
        used = False
        for image in conn.execute(
            "SELECT boxes FROM images WHERE project_id = ? AND box_count > 0", (project_id,)
        ).fetchall():
            try:
                boxes = json.loads(image["boxes"])
            except Exception:
                boxes = []
            if any(box.get("class_id") == key for box in boxes):
                used = True
                break
        if used:
            raise ValueError("这个类别已有标注框，不能删除；可以新建项目使用新的类别体系")
        conn.execute("DELETE FROM classes WHERE project_id = ? AND key = ?", (project_id, key))


def delete_classes(project_id: str, class_keys: List[str]) -> Dict[str, Any]:
    """Delete several classes and remove their boxes from every image.

    Mirrors the original tool's batch-delete behaviour, but keeps a readable
    pre-change backup in the project backups folder. At least one class must
    remain. Other classes keep their stable keys; only their order is compacted.
    """
    keys = list(dict.fromkeys(str(key) for key in (class_keys or []) if str(key)))
    if not keys:
        raise ValueError("请先选择要删除的类别")
    delete_set = set(keys)
    now = now_iso()
    with db() as conn:
        rows = [dict(row) for row in conn.execute(
            "SELECT * FROM classes WHERE project_id = ? ORDER BY position, key", (project_id,)
        ).fetchall()]
        existing_keys = {row["key"] for row in rows}
        if any(key not in existing_keys for key in keys):
            raise ValueError("选择的类别中有不存在或已被删除的类别，请刷新后再试")
        remaining = [row for row in rows if row["key"] not in delete_set]
        if not remaining:
            raise ValueError("至少需要保留一个类别")
        deleted = [row for row in rows if row["key"] in delete_set]
        images = conn.execute(
            "SELECT * FROM images WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
        ).fetchall()
        backup = {
            "project_id": project_id,
            "created_at": now,
            "reason": "批量删除类别前的自动备份",
            "classes": rows,
            "images": [],
        }
        for image_row in images:
            image = dict(image_row)
            boxes = _load_boxes(image.get("boxes"))
            backup["images"].append(
                {
                    "id": image["id"],
                    "filename": image["filename"],
                    "status": image["status"],
                    "boxes": boxes,
                    "source": image["source"],
                    "review_flag": image.get("review_flag"),
                    "model_id": image.get("model_id"),
                    "split": image.get("split"),
                    "updated_at": image.get("updated_at"),
                }
            )
        backup_dir = config.project_dir(project_id) / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / (
            "before_delete_classes_%s_%s.json" % (uuid.uuid4().hex[:8], now.replace(":", "").replace("-", "").replace("+", "_")[:15])
        )
        backup_path.write_text(json.dumps(backup, ensure_ascii=False, indent=2), encoding="utf-8")

        placeholders = ",".join("?" for _ in keys)
        conn.execute(
            "DELETE FROM classes WHERE project_id = ? AND key IN (%s)" % placeholders,
            [project_id] + keys,
        )
        for index, row in enumerate(remaining):
            conn.execute(
                "UPDATE classes SET position = ? WHERE project_id = ? AND key = ?",
                (index, project_id, row["key"]),
            )
        boxes_removed = 0
        images_changed = 0
        images_unlabeled = 0
        for image_row in images:
            image = dict(image_row)
            boxes = _load_boxes(image.get("boxes"))
            new_boxes = [box for box in boxes if box.get("class_id") not in delete_set]
            if len(new_boxes) == len(boxes):
                continue
            images_changed += 1
            boxes_removed += len(boxes) - len(new_boxes)
            status = image["status"]
            source = image["source"]
            model_id = image.get("model_id")
            review_flag = image.get("review_flag")
            if not new_boxes and status in ("confirmed", "draft"):
                status = "unlabeled"
                source = "manual"
                model_id = None
                review_flag = None
                images_unlabeled += 1
            conn.execute(
                """
                UPDATE images SET boxes = ?, box_count = ?, min_score = ?, status = ?,
                    source = ?, review_flag = ?, model_id = ?, updated_at = ?
                WHERE project_id = ? AND id = ?
                """,
                (
                    json.dumps(new_boxes, ensure_ascii=False, separators=(",", ":")),
                    len(new_boxes),
                    _min_score(new_boxes) if new_boxes else None,
                    status,
                    source,
                    review_flag,
                    model_id,
                    now,
                    project_id,
                    image["id"],
                ),
            )
    return {
        "deleted_classes": [{"key": row["key"], "name": row["name"]} for row in deleted],
        "boxes_removed": boxes_removed,
        "images_changed": images_changed,
        "images_unlabeled": images_unlabeled,
        "backup_file": str(backup_path.resolve()),
        "classes": list_classes(project_id),
        "stats": stats(project_id),
    }


def get_setting(project_id: str, key: str, default: Any = None) -> Any:
    with db() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE project_id = ? AND key = ?", (project_id, key)
        ).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return default


def set_setting(project_id: str, key: str, value: Any) -> None:
    with db() as conn:
        conn.execute(
            """
            INSERT INTO settings(project_id, key, value, updated_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (project_id, key, json.dumps(value, ensure_ascii=False), now_iso()),
        )


def get_augment_config(project_id: str) -> Dict[str, Any]:
    raw = get_setting(project_id, "augment")
    preset_name = (raw or {}).get("preset", "standard") if isinstance(raw, dict) else "standard"
    if preset_name not in config.AUGMENT_PRESETS:
        preset_name = "standard"
    overrides = raw.get("params") if isinstance(raw, dict) else None
    try:
        resolved = config.resolve_augment(preset_name, overrides)
    except ValueError:
        resolved = config.resolve_augment("standard")
    return {
        "preset": resolved["preset"],
        "params": resolved["params"],
        "label": resolved["label"],
        "customized": resolved["customized"],
    }


def save_augment_config(project_id: str, preset_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    resolved = config.resolve_augment(preset_name, params)
    set_setting(project_id, "augment", {"preset": resolved["preset"], "params": resolved["params"]})
    return resolved


# ---------------------------------------------------------------------------
# Images and labels
# ---------------------------------------------------------------------------


def insert_image(
    project_id: str,
    image_id: str,
    filename: str,
    stored_name: str,
    width: int,
    height: int,
    sha256: str,
    source: str = "upload",
) -> None:
    created = now_iso()
    with db() as conn:
        conn.execute(
            """
            INSERT INTO images(
                project_id, id, filename, stored_name, width, height, sha256,
                status, boxes, box_count, source, group_key, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'unlabeled', '[]', 0, ?, ?, ?, ?)
            """,
            (
                project_id,
                image_id,
                filename,
                stored_name,
                width,
                height,
                sha256,
                source,
                "g_" + image_id,
                created,
                created,
            ),
        )


def find_image_by_sha(project_id: str, sha256: str) -> Optional[Dict[str, Any]]:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM images WHERE project_id = ? AND sha256 = ?", (project_id, sha256)
        ).fetchone()
    return row_to_dict(row)


def get_image(project_id: str, image_id: str) -> Optional[Dict[str, Any]]:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM images WHERE project_id = ? AND id = ?", (project_id, image_id)
        ).fetchone()
    item = row_to_dict(row)
    if item:
        item["boxes"] = _load_boxes(item.get("boxes"))
    return item


def _load_boxes(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    try:
        parsed = json.loads(raw or "[]")
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _min_score(boxes: List[Dict[str, Any]]) -> Optional[float]:
    if not boxes:
        return None
    scores = [box.get("score") for box in boxes]
    if any(score is None for score in scores):
        return None
    return min(float(score) for score in scores)


def _list_filters(filter_name: str) -> Tuple[str, List[Any], str]:
    if filter_name == "all":
        return "", [], "created_at ASC"
    if filter_name == "unlabeled":
        return "status = ?", ["unlabeled"], "created_at ASC"
    if filter_name == "draft":
        return (
            "status = ?",
            ["draft"],
            "CASE review_flag WHEN 'empty' THEN 0 WHEN 'low_conf' THEN 1 WHEN 'manual' THEN 1 ELSE 2 END, updated_at DESC",
        )
    if filter_name == "draft_high":
        return "status = ? AND review_flag = ?", ["draft", "high"], "updated_at DESC"
    if filter_name == "draft_low":
        return "status = ? AND review_flag = ?", ["draft", "low_conf"], "updated_at DESC"
    if filter_name == "draft_empty":
        return "status = ? AND review_flag = ?", ["draft", "empty"], "updated_at DESC"
    if filter_name == "confirmed":
        return "status = ?", ["confirmed"], "updated_at DESC"
    if filter_name == "negative":
        return "status = ?", ["negative"], "updated_at DESC"
    if filter_name == "labeled":
        return "status IN (?, ?)", ["confirmed", "negative"], "updated_at DESC"
    raise ValueError("未知的图片筛选条件")


def list_images(
    project_id: str, filter_name: str = "all", page: int = 1, page_size: int = 24
) -> Dict[str, Any]:
    where, params, order = _list_filters(filter_name)
    page = max(1, int(page))
    page_size = min(100, max(1, int(page_size)))
    clause = "project_id = ?" + ((" AND " + where) if where else "")
    args = [project_id] + params
    with db() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM images WHERE {clause}", args).fetchone()["n"]
        rows = conn.execute(
            f"""
            SELECT id, filename, width, height, status, box_count, min_score, source,
                   review_flag, split, model_id, updated_at
            FROM images WHERE {clause}
            ORDER BY {order} LIMIT ? OFFSET ?
            """,
            args + [page_size, (page - 1) * page_size],
        ).fetchall()
    pages = max(1, (total + page_size - 1) // page_size)
    return {"items": [dict(r) for r in rows], "total": total, "page": page, "pages": pages, "page_size": page_size}


def list_all_images_for_job(project_id: str, scope: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if scope == "unlabeled":
        clause = "project_id = ? AND status = 'unlabeled'"
    elif scope == "unconfirmed":
        clause = "project_id = ? AND status IN ('unlabeled', 'draft')"
    elif scope == "all":
        clause = "project_id = ?"
    elif scope == "stack":
        clause = "project_id = ? AND status = 'draft'"
    else:
        raise ValueError("未知的预标范围")
    args: List[Any] = [project_id]
    sql = f"SELECT * FROM images WHERE {clause} ORDER BY created_at ASC"
    if limit and limit > 0:
        sql += " LIMIT ?"
        args.append(int(limit))
    with db() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def _split_from_hash(project_id: str, group_key: str) -> str:
    # Small local helper to keep later additions stable. Initial split allocation
    # is balanced separately in ensure_splits().
    import hashlib

    digest = hashlib.sha1((project_id + ":" + group_key).encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 20
    if bucket < 15:
        return "train"
    if bucket < 18:
        return "val"
    return "test"


def ensure_splits(project_id: str) -> Dict[str, int]:
    """Lock one stable, group-aware train/val/test split for labelled images."""
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, group_key, split, status, box_count
            FROM images
            WHERE project_id = ? AND status IN ('confirmed', 'negative')
            """,
            (project_id,),
        ).fetchall()
        if not rows:
            return {"train": 0, "val": 0, "test": 0}
        assigned = [r for r in rows if r["split"]]
        if not assigned:
            groups: Dict[str, List[sqlite3.Row]] = {}
            for row in rows:
                groups.setdefault(row["group_key"] or ("group_" + row["id"]), []).append(row)
            rng = random.Random(project_id + ":initial-split")
            positive_keys = [
                key for key, members in groups.items() if any((m["box_count"] or 0) > 0 for m in members)
            ]
            negative_keys = [key for key in groups.keys() if key not in set(positive_keys)]
            rng.shuffle(positive_keys)
            rng.shuffle(negative_keys)
            n = len(rows)
            target_val = max(1, round(n * 0.15)) if n >= 5 else 0
            target_test = max(1, round(n * 0.10)) if n >= 10 else 0
            split_for_group: Dict[str, str] = {}
            # Keep at least one positive group for training, then reserve
            # positives for validation/test so those splits can actually
            # measure detection quality on tiny seed sets.
            train_positive = positive_keys.pop(0) if positive_keys else None
            if train_positive is not None:
                split_for_group[train_positive] = "train"
            if positive_keys and target_val > 0:
                split_for_group[positive_keys.pop(0)] = "val"
            if positive_keys and target_test > 0:
                split_for_group[positive_keys.pop(0)] = "test"
            pool = positive_keys + negative_keys
            rng.shuffle(pool)
            counts_by_split = {"train": 0, "val": 0, "test": 0}
            for key, choice in split_for_group.items():
                counts_by_split[choice] += len(groups[key])
            for choice, target in (("val", target_val), ("test", target_test)):
                while counts_by_split[choice] < target and pool:
                    key = pool.pop(0)
                    split_for_group[key] = choice
                    counts_by_split[choice] += len(groups[key])
            for key in pool:
                split_for_group[key] = "train"
                counts_by_split["train"] += len(groups[key])
            # Degenerate tiny cases: never leave training empty.
            if counts_by_split["train"] == 0 and split_for_group:
                movable = next((key for key, split in split_for_group.items() if split != "train"), None)
                if movable:
                    split_for_group[movable] = "train"
            for group_key, members in groups.items():
                split = split_for_group.get(group_key, "train")
                conn.executemany(
                    "UPDATE images SET split = ? WHERE project_id = ? AND id = ?",
                    [(split, project_id, m["id"]) for m in members],
                )
        else:
            conn.row_factory = sqlite3.Row
            known: Dict[str, str] = {}
            for row in rows:
                if row["split"]:
                    known[row["group_key"] or ("group_" + row["id"])] = row["split"]
            for row in rows:
                if row["split"]:
                    continue
                group_key = row["group_key"] or ("group_" + row["id"])
                split = known.get(group_key) or _split_from_hash(project_id, group_key)
                known[group_key] = split
                conn.execute(
                    "UPDATE images SET split = ? WHERE project_id = ? AND id = ?",
                    (split, project_id, row["id"]),
                )
        counts_rows = conn.execute(
            """
            SELECT split, COUNT(*) AS n FROM images
            WHERE project_id = ? AND status IN ('confirmed', 'negative')
            GROUP BY split
            """,
            (project_id,),
        ).fetchall()
    counts = {"train": 0, "val": 0, "test": 0}
    for row in counts_rows:
        if row["split"] in counts:
            counts[row["split"]] = row["n"]
    return counts


def update_labels(
    project_id: str, image_id: str, boxes: List[Dict[str, Any]], action: str
) -> Dict[str, Any]:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM images WHERE project_id = ? AND id = ?", (project_id, image_id)
        ).fetchone()
        if not row:
            raise ValueError("图片不存在")
        existing = dict(row)
        old_status = existing["status"]
        model_id = existing.get("model_id")
        has_model = bool(model_id)
        if action == "confirm":
            if not boxes:
                raise ValueError("没有标注框。请画框后确认，或使用“确认无目标”")
            status = "confirmed"
            source = "model_reviewed" if has_model else "manual"
            review_flag = None
        elif action == "negative":
            boxes = []
            status = "negative"
            source = "model_reviewed" if has_model else "manual"
            review_flag = None
        elif action == "save":
            if old_status == "confirmed":
                if boxes:
                    status, source, review_flag = "confirmed", existing.get("source", "manual"), None
                else:
                    status, source, review_flag = "draft", "manual", "manual"
            elif old_status == "negative":
                if boxes:
                    status, source, review_flag = "draft", "manual", "manual"
                else:
                    status, source, review_flag = "negative", existing.get("source", "manual"), None
            elif old_status == "draft":
                status = "draft" if boxes else "unlabeled"
                source = "model_reviewed" if has_model and boxes else ("manual" if boxes else existing.get("source", "model"))
                review_flag = existing.get("review_flag") if boxes else None
                if boxes and not review_flag:
                    review_flag = "manual"
            else:
                status = "draft" if boxes else "unlabeled"
                source = "manual" if boxes else "manual"
                review_flag = "manual" if boxes else None
        else:
            raise ValueError("未知的标注操作")

        serialized = json.dumps(boxes, ensure_ascii=False, separators=(",", ":"))
        count = len(boxes)
        score = _min_score(boxes)
        updated = now_iso()
        conn.execute(
            """
            UPDATE images SET boxes = ?, box_count = ?, min_score = ?, status = ?,
                source = ?, review_flag = ?, updated_at = ?
            WHERE project_id = ? AND id = ?
            """,
            (serialized, count, score, status, source, review_flag, updated, project_id, image_id),
        )
    return get_image(project_id, image_id) or {}


def _eligible_for_review_accept(row: sqlite3.Row, min_score: float) -> Optional[List[Dict[str, Any]]]:
    if row["status"] != "draft":
        return None
    boxes = _load_boxes(row["boxes"])
    if not boxes:
        return None
    for box in boxes:
        score = box.get("score")
        if score is None or float(score) < min_score:
            return None
    return boxes


def accept_drafts(
    project_id: str, min_score: float, ids: Optional[List[str]] = None
) -> Dict[str, int]:
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("阈值必须在 0 到 1 之间")
    accepted = 0
    skipped = 0
    with db() as conn:
        if ids:
            placeholders = ",".join("?" for _ in ids)
            rows = conn.execute(
                f"SELECT * FROM images WHERE project_id = ? AND status = 'draft' AND id IN ({placeholders})",
                [project_id] + list(ids),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM images WHERE project_id = ? AND status = 'draft'", (project_id,)
            ).fetchall()
        skipped += (len(ids) - len(rows)) if ids else 0
        updated = now_iso()
        for row in rows:
            boxes = _eligible_for_review_accept(row, min_score)
            if boxes is None:
                skipped += 1
                continue
            conn.execute(
                """
                UPDATE images SET status = 'confirmed', source = 'model_accepted',
                    review_flag = NULL, updated_at = ?
                WHERE project_id = ? AND id = ? AND status = 'draft'
                """,
                (updated, project_id, row["id"]),
            )
            accepted += 1
    return {"accepted": accepted, "skipped": skipped}


def stats(project_id: str) -> Dict[str, int]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT status, review_flag, COUNT(*) AS n, SUM(box_count) AS boxes
            FROM images WHERE project_id = ? GROUP BY status, review_flag
            """,
            (project_id,),
        ).fetchall()
    result = {
        "total": 0,
        "unlabeled": 0,
        "draft": 0,
        "draft_high": 0,
        "draft_low": 0,
        "draft_empty": 0,
        "draft_manual": 0,
        "confirmed": 0,
        "negative": 0,
        "labeled": 0,
        "boxes": 0,
    }
    for row in rows:
        count = int(row["n"] or 0)
        boxes = int(row["boxes"] or 0)
        status = row["status"]
        flag = row["review_flag"]
        result["total"] += count
        result["boxes"] += boxes
        if status in ("unlabeled", "draft", "confirmed", "negative"):
            result[status] += count
        if status == "draft":
            if flag == "high":
                result["draft_high"] += count
            elif flag == "empty":
                result["draft_empty"] += count
            elif flag == "manual":
                result["draft_manual"] += count
            else:
                result["draft_low"] += count
    result["labeled"] = result["confirmed"] + result["negative"]
    return result


def get_confirmed_images(project_id: str) -> List[Dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT * FROM images
            WHERE project_id = ? AND status IN ('confirmed', 'negative')
            ORDER BY created_at ASC
            """,
            (project_id,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["boxes"] = _load_boxes(item["boxes"])
        result.append(item)
    return result


def list_export_images(project_id: str, include_drafts: bool) -> List[Dict[str, Any]]:
    statuses = ["confirmed", "negative"] + (["draft"] if include_drafts else [])
    placeholders = ",".join("?" for _ in statuses)
    with db() as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM images
            WHERE project_id = ? AND status IN ({placeholders})
            ORDER BY status, split, created_at ASC
            """,
            [project_id] + statuses,
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["boxes"] = _load_boxes(item["boxes"])
        result.append(item)
    return result


def save_prediction(
    project_id: str,
    image_id: str,
    boxes: List[Dict[str, Any]],
    review_flag: str,
    model_id: str,
    started_at: str,
    overwrite_all: bool = False,
) -> bool:
    """Write a model draft.

    Normal scopes protect human-confirmed and negative images. The explicit
    "all" scope may replace any status, but still skips images edited after the
    job started (updated_at guard).
    """
    serialized = json.dumps(boxes, ensure_ascii=False, separators=(",", ":"))
    count = len(boxes)
    score = _min_score(boxes) if boxes else None
    with db() as conn:
        status_clause = "" if overwrite_all else "AND status IN ('unlabeled', 'draft')"
        cursor = conn.execute(
            f"""
            UPDATE images SET boxes = ?, box_count = ?, min_score = ?, status = 'draft',
                source = 'model', review_flag = ?, model_id = ?, updated_at = ?
            WHERE project_id = ? AND id = ? {status_clause} AND updated_at <= ?
            """,
            (
                serialized,
                count,
                score,
                review_flag,
                model_id,
                now_iso(),
                project_id,
                image_id,
                started_at,
            ),
        )
    return cursor.rowcount > 0


def save_stacked_prediction(
    project_id: str,
    image_id: str,
    new_boxes: List[Dict[str, Any]],
    selected_classes: List[str],
    model_id: str,
    started_at: str,
    review_threshold: float,
) -> Dict[str, Any]:
    """Merge a new model's predictions into an existing draft.

    Only untouched model boxes whose class is in ``selected_classes`` are
    replaced. Boxes of other classes and manually edited boxes are preserved.
    Confirmed / negative images and images edited after the job started are
    never touched.
    """
    selected = {str(key) for key in (selected_classes or []) if key}
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM images WHERE project_id = ? AND id = ?", (project_id, image_id)
        ).fetchone()
        if not row:
            return {"saved": False, "count": 0, "model_boxes": 0, "manual_preserved": False}
        existing = dict(row)
        if existing.get("status") != "draft" or str(existing.get("updated_at") or "") > str(started_at or ""):
            return {"saved": False, "count": 0, "model_boxes": 0, "manual_preserved": False}
        try:
            existing_boxes = json.loads(existing.get("boxes") or "[]")
        except (TypeError, ValueError):
            existing_boxes = []
        if not isinstance(existing_boxes, list):
            existing_boxes = []
        kept: List[Dict[str, Any]] = []
        manual_preserved = False
        for box in existing_boxes:
            if not isinstance(box, dict):
                continue
            is_model_box = box.get("source") == "model" or (box.get("source") is None and box.get("score") is not None)
            if is_model_box and str(box.get("class_id") or "") in selected:
                continue
            if not is_model_box:
                manual_preserved = True
            kept.append(box)
        final_boxes = kept + [dict(box) for box in (new_boxes or [])]

        def sort_key(box: Dict[str, Any]) -> float:
            score = box.get("score")
            return -float(score) if isinstance(score, (int, float)) else 0.0

        final_boxes.sort(key=sort_key)
        model_scores = [float(box["score"]) for box in final_boxes if box.get("score") is not None]
        if not final_boxes:
            review_flag = "empty"
        elif any(score < float(review_threshold) for score in model_scores):
            review_flag = "low_conf"
        elif any(box.get("score") is None for box in final_boxes):
            review_flag = "manual"
        else:
            review_flag = "high"
        serialized = json.dumps(final_boxes, ensure_ascii=False, separators=(",", ":"))
        updated = now_iso()
        cursor = conn.execute(
            """
            UPDATE images SET boxes = ?, box_count = ?, min_score = ?, status = 'draft',
                source = ?, review_flag = ?, model_id = ?, updated_at = ?
            WHERE project_id = ? AND id = ? AND status = 'draft' AND updated_at <= ?
            """,
            (
                serialized,
                len(final_boxes),
                _min_score(final_boxes),
                "model" if not manual_preserved else (existing.get("source") or "manual"),
                review_flag,
                model_id,
                updated,
                project_id,
                image_id,
                started_at,
            ),
        )
    return {
        "saved": cursor.rowcount > 0,
        "count": len(final_boxes),
        "model_boxes": len(new_boxes or []),
        "manual_preserved": manual_preserved,
        "review_flag": review_flag,
    }


# ---------------------------------------------------------------------------
# Snapshot, models, jobs
# ---------------------------------------------------------------------------


def insert_snapshot(project_id: str, snapshot_id: str, manifest: Dict[str, Any]) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO snapshots(project_id, id, created_at, manifest) VALUES (?, ?, ?, ?)",
            (project_id, snapshot_id, now_iso(), json.dumps(manifest, ensure_ascii=False)),
        )


def snapshot_count(project_id: str) -> int:
    with db() as conn:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM snapshots WHERE project_id = ?", (project_id,)
        ).fetchone()["n"]


def insert_model(project_id: str, model: Dict[str, Any]) -> None:
    with db() as conn:
        conn.execute(
            """
            INSERT INTO models(project_id, id, name, path, classes, class_names, metrics, snapshot_id, config, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                model["id"],
                model["name"],
                model["path"],
                json.dumps(model["classes"], ensure_ascii=False),
                json.dumps(model["class_names"], ensure_ascii=False),
                json.dumps(model["metrics"], ensure_ascii=False),
                model["snapshot_id"],
                json.dumps(model["config"], ensure_ascii=False),
                model["created_at"],
            ),
        )


def list_models(project_id: str) -> List[Dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM models WHERE project_id = ? ORDER BY created_at DESC", (project_id,)
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for key in ("classes", "class_names", "metrics", "config"):
            try:
                item[key] = json.loads(item[key])
            except Exception:
                item[key] = [] if key in ("classes", "class_names") else {}
        result.append(item)
    return result


def get_model(project_id: str, model_id: str) -> Optional[Dict[str, Any]]:
    for model in list_models(project_id):
        if model["id"] == model_id:
            return model
    return None


def model_count(project_id: str) -> int:
    with db() as conn:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM models WHERE project_id = ?", (project_id,)
        ).fetchone()["n"]


def insert_external_model(project_id: str, model: Dict[str, Any]) -> None:
    with db() as conn:
        conn.execute(
            """
            INSERT INTO external_models(
                project_id, id, name, path, architecture, architecture_label,
                architecture_source, classes, class_names, config, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                model["id"],
                model["name"],
                model["path"],
                model["architecture"],
                model["architecture_label"],
                model["architecture_source"],
                json.dumps(model["classes"], ensure_ascii=False),
                json.dumps(model["class_names"], ensure_ascii=False),
                json.dumps(model["config"], ensure_ascii=False),
                model["created_at"],
            ),
        )


def list_external_models(project_id: str) -> List[Dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM external_models WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for key in ("classes", "class_names", "config"):
            try:
                item[key] = json.loads(item[key])
            except Exception:
                item[key] = [] if key in ("classes", "class_names") else {}
        item["metrics"] = {}
        item["is_custom"] = True
        result.append(item)
    return result


def get_external_model(project_id: str, model_id: str) -> Optional[Dict[str, Any]]:
    for model in list_external_models(project_id):
        if model["id"] == model_id:
            return model
    return None


def get_any_model(project_id: str, model_id: str) -> Optional[Dict[str, Any]]:
    model = get_model(project_id, model_id)
    if model:
        model["is_custom"] = False
        return model
    return get_external_model(project_id, model_id)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def insert_job(job_id: str, project_id: str, kind: str, payload: Dict[str, Any]) -> None:
    created = now_iso()
    with db() as conn:
        conn.execute(
            """
            INSERT INTO jobs(id, project_id, kind, status, progress, message, payload, created_at, updated_at)
            VALUES (?, ?, ?, 'queued', 0, '等待执行', ?, ?, ?)
            """,
            (job_id, project_id, kind, json.dumps(payload, ensure_ascii=False), created, created),
        )


def update_job(
    job_id: str,
    progress: Optional[float] = None,
    message: Optional[str] = None,
    status: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> None:
    sets = ["updated_at = ?"]
    args: List[Any] = [now_iso()]
    if progress is not None:
        sets.append("progress = ?")
        args.append(max(0.0, min(1.0, float(progress))))
    if message is not None:
        sets.append("message = ?")
        args.append(str(message)[:2000])
    if status is not None:
        sets.append("status = ?")
        args.append(status)
    if result is not None:
        sets.append("result = ?")
        args.append(json.dumps(result, ensure_ascii=False))
    args.append(job_id)
    with db() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", args)


def request_job_cancel(job_id: str) -> None:
    with db() as conn:
        conn.execute(
            "UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE id = ?", (now_iso(), job_id)
        )


def is_cancel_requested(job_id: str) -> bool:
    with db() as conn:
        row = conn.execute(
            "SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return bool(row and row["cancel_requested"])


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        return None
    item = dict(row)
    for key in ("payload", "result"):
        try:
            item[key] = json.loads(item[key]) if item.get(key) else None
        except Exception:
            item[key] = None
    return item


def list_jobs(project_id: str, limit: int = 8) -> Dict[str, Any]:
    with db() as conn:
        active_row = conn.execute(
            """
            SELECT * FROM jobs WHERE project_id = ? AND status IN ('running', 'queued')
            ORDER BY CASE status WHEN 'running' THEN 0 ELSE 1 END, created_at ASC LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        recent_rows = conn.execute(
            "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
            (project_id, limit),
        ).fetchall()
        queued = conn.execute(
            "SELECT job_id FROM (SELECT id AS job_id, status FROM jobs WHERE project_id = ?) WHERE status = 'queued'",
            (project_id,),
        ).fetchall()
    def clean(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        if not row:
            return None
        item = dict(row)
        for key in ("payload", "result"):
            try:
                item[key] = json.loads(item[key]) if item.get(key) else None
            except Exception:
                item[key] = None
        return item

    return {
        "active": clean(active_row),
        "recent": [clean(r) for r in recent_rows],
        "queued_count": len(queued),
    }


def active_job_count() -> int:
    with db() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued', 'running')"
        ).fetchone()
    return int(row["n"])


def set_queued_jobs_cancelled() -> None:
    """On startup no worker is alive yet; queued jobs from a prior process cannot resume."""
    with db() as conn:
        rows = conn.execute(
            "SELECT id, project_id, kind, payload FROM jobs WHERE status IN ('queued', 'running')"
        ).fetchall()
        for row in rows:
            conn.execute(
                """
                UPDATE jobs SET status = 'failed', message = '服务重启，任务已中断，请重新提交',
                    updated_at = ? WHERE id = ?
                """,
                (now_iso(), row["id"]),
            )
        return rows


# ---------------------------------------------------------------------------
# Training preflight
# ---------------------------------------------------------------------------


def training_preflight(project_id: str) -> Dict[str, Any]:
    classes = list_classes(project_id)
    images = get_confirmed_images(project_id)
    if len(images) < 5:
        return {
            "ok": False,
            "errors": ["至少需要 5 张已确认图片（含已确认无目标）才能开始第一轮训练。"],
            "warnings": [],
            "counts": {"train": 0, "val": 0, "test": 0},
            "confirmed": len(images),
        }
    if not classes:
        return {
            "ok": False,
            "errors": ["请先创建至少一个类别并在图片上画出标注框。"],
            "warnings": [],
            "counts": {"train": 0, "val": 0, "test": 0},
            "confirmed": len(images),
        }
    splits = ensure_splits(project_id)
    images = get_confirmed_images(project_id)
    class_map = {c["key"]: c for c in classes}
    split_pos = {"train": 0, "val": 0, "test": 0}
    for image in images:
        boxes = image.get("boxes", [])
        if boxes and image["split"] in split_pos:
            split_pos[image["split"]] += 1
    errors: List[str] = []
    warnings: List[str] = []
    if splits.get("train", 0) < 1 or split_pos["train"] < 1:
        errors.append("训练集里没有带标注框的图片。")
    if splits.get("val", 0) < 1 or split_pos["val"] < 1:
        errors.append("验证集里没有带标注框的图片，无法判断模型效果。请再多确认几张图片。")
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "counts": splits,
            "confirmed": len(images),
        }
    train_classes = set()
    val_classes = set()
    for image in images:
        for box in image.get("boxes", []):
            cid = box.get("class_id")
            if cid not in class_map:
                continue
            if image["split"] == "train":
                train_classes.add(cid)
            elif image["split"] == "val":
                val_classes.add(cid)
    missing_val = [class_map[k]["name"] for k in train_classes if k not in val_classes]
    missing_train = [class_map[k]["name"] for k in val_classes if k not in train_classes]
    if missing_val:
        warnings.append("验证集缺少这些类别的标注：" + "、".join(missing_val) + "。这些类别的指标会失真。")
    if missing_train:
        warnings.append("训练集缺少这些类别的标注：" + "、".join(missing_train) + "。模型学不到它们。")
    if splits.get("test", 0) == 0:
        warnings.append("目前没有独立测试集，结果只参考验证集。确认更多数据后会自动保留测试图片。")
    elif split_pos["test"] < 1:
        warnings.append("独立测试集里没有带框图片，最终指标会缺失。")
    if len(images) < 12:
        warnings.append("已确认图片较少，第一轮模型更适合用来辅助预标，不要期待很高的准确率。")
    return {
        "ok": True,
        "errors": errors,
        "warnings": warnings,
        "counts": splits,
        "confirmed": len(images),
        "class_ids": sorted(train_classes | val_classes),
    }
