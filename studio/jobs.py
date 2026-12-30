from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import config, importer, offline_augment, offline_params, store


class JobError(RuntimeError):
    pass


class JobCancelled(RuntimeError):
    pass


class _AugmentCancelled(RuntimeError):
    pass


def _metric_block(box: Any) -> Dict[str, Optional[float]]:
    def value(name: str) -> Optional[float]:
        try:
            raw = getattr(box, name)
            return round(float(raw), 4)
        except Exception:
            return None

    return {
        "mAP50": value("map50"),
        "mAP50-95": value("map"),
        "precision": value("mp"),
        "recall": value("mr"),
    }


def _metrics_from_trainer(trainer: Any) -> Dict[str, Optional[float]]:
    raw = getattr(trainer, "metrics", None) or {}
    def pick(key: str) -> Optional[float]:
        try:
            return round(float(raw.get(key)), 4)
        except Exception:
            return None
    return {
        "mAP50": pick("metrics/mAP50(B)"),
        "mAP50-95": pick("metrics/mAP50-95(B)"),
        "precision": pick("metrics/precision(B)"),
        "recall": pick("metrics/recall(B)"),
    }


def _metrics_from_results_csv(save_dir: Any) -> Dict[str, Optional[float]]:
    path = Path(save_dir) / "results.csv"
    if not path.exists():
        return {"mAP50": None, "mAP50-95": None, "precision": None, "recall": None}
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("empty results.csv")
        last = {str(k).strip(): v for k, v in rows[-1].items()}

        def pick(key: str) -> Optional[float]:
            try:
                return round(float(last[key]), 4)
            except Exception:
                return None

        return {
            "mAP50": pick("metrics/mAP50(B)"),
            "mAP50-95": pick("metrics/mAP50-95(B)"),
            "precision": pick("metrics/precision(B)"),
            "recall": pick("metrics/recall(B)"),
        }
    except Exception:
        return {"mAP50": None, "mAP50-95": None, "precision": None, "recall": None}


def _write_label_file(path: Path, boxes: List[Dict[str, Any]], class_index: Dict[str, int]) -> str:
    lines: List[str] = []
    for box in boxes:
        key = box.get("class_id")
        if key not in class_index:
            continue
        try:
            x, y, w, h = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
        except Exception:
            continue
        w, h = max(0.0, min(1.0, w)), max(0.0, min(1.0, h))
        if w <= 0 or h <= 0:
            continue
        lines.append("%d %.6f %.6f %.6f %.6f" % (class_index[key], x, y, w, h))
    text = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_snapshot(project_id: str, job_id: str, classes: List[Dict[str, Any]], mapping: Dict[str, int]) -> Dict[str, Any]:
    images = store.get_confirmed_images(project_id)
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for image in images:
        if image.get("split") in by_split and image["status"] in ("confirmed", "negative"):
            by_split[image["split"]].append(image)
    count = store.snapshot_count(project_id)
    snapshot_id = "snap_%03d" % (count + 1)
    root = config.snapshots_dir(project_id) / snapshot_id
    if root.exists():
        shutil.rmtree(root)
    for split in by_split:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    manifest_images: List[Dict[str, Any]] = []
    for split in ("train", "val", "test"):
        rows = by_split[split]
        for index, image in enumerate(rows, 1):
            source = config.images_dir(project_id) / image["stored_name"]
            if not source.exists():
                raise JobError("快照失败：找不到图片 %s" % image["filename"])
            ext = Path(image["stored_name"]).suffix.lower()
            dst_image = root / "images" / split / (image["id"] + ext)
            shutil.copy2(str(source), str(dst_image))
            dst_label = root / "labels" / split / (image["id"] + ".txt")
            label_hash = _write_label_file(dst_label, image.get("boxes", []), mapping)
            manifest_images.append(
                {
                    "id": image["id"],
                    "filename": image["filename"],
                    "split": split,
                    "status": image["status"],
                    "source": image["source"],
                    "image_sha256": image["sha256"],
                    "label_sha256": label_hash,
                    "boxes": image["box_count"],
                }
            )
            if index % 10 == 0:
                store.update_job(job_id, progress=0.03, message="生成训练快照：%s / %d 张" % (split, index))
    data_yaml = root / "data.yaml"
    dataset = {
        "path": str(root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": {mapping[c["key"]]: c["name"] for c in classes},
    }
    if by_split["test"]:
        dataset["test"] = "images/test"
    data_yaml.write_text(
        yaml.safe_dump(dataset, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "id": snapshot_id,
        "created_at": store.now_iso(),
        "counts": {split: len(rows) for split, rows in by_split.items()},
        "classes": [{"key": c["key"], "name": c["name"], "index": mapping[c["key"]]} for c in classes],
        "images": manifest_images,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    store.insert_snapshot(project_id, snapshot_id, manifest)
    return {
        "id": snapshot_id,
        "root": root,
        "yaml": data_yaml,
        "counts": manifest["counts"],
        "positive_counts": {
            split: sum(1 for image in rows if image["box_count"] > 0)
            for split, rows in by_split.items()
        },
    }


def _check_cancel(job_id: str, progress: Optional[float] = None, message: Optional[str] = None) -> None:
    if progress is not None or message is not None:
        store.update_job(job_id, progress=progress, message=message)
    if store.is_cancel_requested(job_id):
        raise JobCancelled("任务已取消")


def _train_job(job_id: str, project_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    _check_cancel(job_id)
    preflight = store.training_preflight(project_id)
    if not preflight["ok"]:
        raise JobError("；".join(preflight["errors"]))
    epochs = int(payload.get("epochs", 12))
    imgsz = int(payload.get("imgsz", 640))
    batch = int(payload.get("batch", 8))
    preset_name = payload.get("augment_preset") or "standard"
    try:
        augment_config = offline_params.resolve_config(
            preset_name,
            payload.get("augment_params") or {},
            payload.get("augment_copies") or 1,
            payload.get("augment_seed", offline_params.DEFAULT_SEED),
        )
    except ValueError as exc:
        raise JobError("增强参数无效：%s" % exc)
    try:
        augment_config["copies_mode"] = offline_params.validate_copies_mode(
            payload.get("augment_copies_mode") or "fixed"
        )
    except ValueError as exc:
        raise JobError("增强份数模式无效：%s" % exc)
    augment_params = augment_config["params"]
    if payload.get("augment_label"):
        augment_config["label"] = str(payload["augment_label"])
        augment_config["customized"] = True
    base_name = payload.get("base_model", config.DEFAULT_WEIGHT)
    project_classes = store.list_classes(project_id)
    current_keys = {c["key"] for c in project_classes}
    images = store.get_confirmed_images(project_id)
    used_keys = set()
    for image in images:
        if image.get("split") not in ("train", "val"):
            continue
        for box in image.get("boxes", []):
            if box.get("class_id") in current_keys:
                used_keys.add(box["class_id"])
    classes = [c for c in project_classes if c["key"] in used_keys]
    if not classes:
        raise JobError("训练集和验证集里没有可用的标注框")
    mapping = {c["key"]: i for i, c in enumerate(classes)}
    class_keys = [c["key"] for c in classes]
    class_names = [c["name"] for c in classes]

    previous = None
    if base_name.startswith("model:"):
        previous = store.get_model(project_id, base_name.split(":", 1)[1])
        if not previous:
            raise JobError("找不到作为初始权重的那一轮模型")
        if previous.get("classes") != class_keys:
            raise JobError("当前类别集合与上一轮模型不一致，不能直接续训；请改用通用预训练权重")
        weights = previous["path"]
        base_label = previous["name"]
        prev_config = previous.get("config") or {}
        architecture_base = prev_config.get("architecture_base")
        if architecture_base not in config.AVAILABLE_WEIGHTS:
            previous_base = prev_config.get("base_model")
            architecture_base = previous_base if previous_base in config.AVAILABLE_WEIGHTS else None
    else:
        weight_info = config.AVAILABLE_WEIGHTS.get(base_name)
        if not weight_info:
            raise JobError("未知的基础权重")
        weights = weight_info["path"]
        if not Path(weights).exists():
            _check_cancel(job_id, 0.025, "首次使用 %s，正在下载官方权重…" % base_name)
            try:
                from ultralytics.utils.downloads import attempt_download_asset

                weights = str(attempt_download_asset(Path(weights)))
            except Exception as exc:
                raise JobError(
                    "本机没有 %s，且自动下载失败：%s。请检查网络或手动把权重放到项目根目录。"
                    % (base_name, exc)
                )
        if not Path(weights).exists():
            raise JobError("找不到权重文件：%s" % base_name)
        base_label = weight_info["label"]
        architecture_base = base_name
    if not Path(weights).exists():
        raise JobError("初始权重文件不存在")

    _check_cancel(job_id, 0.02, "检查数据并生成不可变训练快照")
    snapshot = _build_snapshot(project_id, job_id, classes, mapping)
    _check_cancel(job_id, 0.06, "快照 %s 已就绪，正在加载权重" % snapshot["id"])
    try:
        import torch

        device: Any = 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    model_id = "m_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    custom_name = " ".join(str(payload.get("model_name") or "").split())[:60]
    model_name = custom_name or ("第 %d 轮" % (store.model_count(project_id) + 1))
    runs = config.runs_dir(project_id)
    run_dir = runs / model_id
    online_aug_info: Optional[Dict[str, Any]] = None
    train_data_yaml = str(snapshot["yaml"])
    if offline_augment.is_augmentation_active(augment_params):
        _check_cancel(job_id, 0.065, "按当前增强方案准备在线增强训练数据（不导出）")

        def online_aug_cancel() -> None:
            if store.is_cancel_requested(job_id):
                raise JobCancelled("任务已取消")

        def online_aug_progress(done: int, total: int) -> None:
            store.update_job(
                job_id,
                progress=0.065 + 0.03 * done / max(1, total),
                message="在线增强训练数据 · %d / %d 张正向源图 · 方案：%s" % (
                    done,
                    total,
                    augment_config["label"],
                ),
            )

        try:
            online_aug_info = offline_augment.build_online_training_augmentation(
                snapshot["root"],
                class_names,
                runs / (model_id + "_online_aug"),
                augment_params,
                int(augment_config["copies"]),
                int(augment_config["seed"]),
                progress=online_aug_progress,
                cancel=online_aug_cancel,
                copies_mode=augment_config["copies_mode"],
            )
        except JobCancelled:
            raise
        except Exception as exc:
            raise JobError("按当前方案生成在线增强训练数据失败：%s" % exc)
        train_data_yaml = online_aug_info["data_yaml"]
    model = YOLO(weights, task="detect")

    def on_train_epoch_end(trainer: Any) -> None:
        if store.is_cancel_requested(job_id):
            raise JobCancelled("任务已取消")
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        progress = 0.10 + 0.62 * min(1.0, epoch / max(1, epochs))
        store.update_job(
            job_id,
            progress=progress,
            message="训练中 · 第 %d / %d 轮 · %s" % (epoch, epochs, snapshot["id"]),
        )

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    train_args: Dict[str, Any] = {
        "data": train_data_yaml,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": 0,
        "project": str(runs),
        "name": model_id,
        "exist_ok": True,
        "pretrained": True,
        "val": True,
        "plots": False,
        "verbose": False,
        "seed": 0,
        "deterministic": True,
        "cache": False,
        "save": True,
        # The unified scheme is materialized above (for in-studio training) or was
        # already exported by the user. Disable Ultralytics' separate online
        # augmentation so the same scheme is not applied twice.
        "close_mosaic": 0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "erasing": 0.0,
    }
    if device == "cpu":
        train_args["amp"] = False
    trainer = model.train(**train_args)
    _check_cancel(job_id, 0.74, "训练结束，正在读取最佳权重")
    best_path = Path(getattr(trainer, "best", "") or (runs / model_id / "weights" / "best.pt"))
    if not best_path.exists():
        raise JobError("训练结束但没有生成 best.pt，请查看服务日志")
    train_metrics = _metrics_from_trainer(trainer)
    if train_metrics.get("mAP50") is None:
        train_metrics = _metrics_from_results_csv(getattr(trainer, "save_dir", ""))
    _check_cancel(job_id, 0.82, "正在独立测试集上评估（不参与训练和调参）")
    test_metrics: Optional[Dict[str, Optional[float]]] = None
    if snapshot["positive_counts"].get("test", 0) > 0:
        try:
            eval_model = YOLO(str(best_path), task="detect")
            result = eval_model.val(
                data=str(snapshot["yaml"]),
                split="test",
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0,
                project=str(runs),
                name=model_id + "_test",
                exist_ok=True,
                plots=False,
                verbose=False,
            )
            test_metrics = _metric_block(result.box)
        except Exception as exc:
            test_metrics = {"error": str(exc)}  # type: ignore
    metrics: Dict[str, Any] = dict(train_metrics)
    if test_metrics is not None:
        metrics["test"] = test_metrics
    info = {
        "id": model_id,
        "name": model_name,
        "path": str(best_path.resolve()),
        "classes": class_keys,
        "class_names": class_names,
        "metrics": metrics,
        "snapshot_id": snapshot["id"],
        "config": {
            "base_model": base_name,
            "base_label": base_label,
            "architecture_base": architecture_base,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "augment_preset": preset_name,
            "augment_label": augment_config["label"],
            "augment_params": augment_params,
            "augment_customized": augment_config["customized"],
            "augment_copies": augment_config["copies"],
            "augment_copies_mode": augment_config["copies_mode"],
            "augment_seed": augment_config["seed"],
            "online_augmentation": online_aug_info,
            "device": str(device),
            "counts": snapshot["counts"],
            "positive_counts": snapshot["positive_counts"],
        },
        "created_at": store.now_iso(),
    }
    try:
        best_path.with_name(best_path.stem + ".meta.json").write_text(
            json.dumps(
                {
                    "base_model": architecture_base,
                    "base_label": (
                        config.AVAILABLE_WEIGHTS[architecture_base]["label"]
                        if architecture_base in config.AVAILABLE_WEIGHTS
                        else None
                    ),
                    "model_name": model_name,
                    "model_id": model_id,
                    "class_names": class_names,
                    "created_at": info["created_at"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    store.insert_model(project_id, info)
    store.update_job(
        job_id,
        progress=1.0,
        message="训练完成 · 验证集 mAP50 %s" % (train_metrics.get("mAP50") if train_metrics.get("mAP50") is not None else "—"),
    )
    return {"model_id": model_id, "snapshot_id": snapshot["id"], "metrics": metrics}


def _import_path_job(job_id: str, project_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    raw_path = str(payload.get("path", "")).strip()
    if not raw_path:
        raise JobError("请填写本机图片文件夹或单张图片的路径")
    source_path = Path(raw_path).expanduser()
    if not source_path.exists():
        raise JobError("路径不存在：%s" % raw_path)
    files = importer.list_image_files(source_path)
    if not files:
        raise JobError("这个位置没有找到支持的图片格式")
    imported = duplicates = invalid = 0
    _check_cancel(job_id, 0.01, "找到 %d 张图片，开始导入" % len(files))
    for index, file_path in enumerate(files, 1):
        if store.is_cancel_requested(job_id):
            raise JobCancelled("任务已取消")
        try:
            data = file_path.read_bytes()
            status, _ = importer.import_image_bytes(
                project_id, file_path.name, data, source="local_path"
            )
            if status == "imported":
                imported += 1
            elif status == "duplicate":
                duplicates += 1
            else:
                invalid += 1
        except Exception:
            invalid += 1
        if index % 5 == 0 or index == len(files):
            store.update_job(
                job_id,
                progress=0.02 + 0.96 * index / len(files),
                message="导入中 · %d / %d · 新增 %d，重复 %d" % (index, len(files), imported, duplicates),
            )
    store.update_job(job_id, progress=1.0, message="导入完成 · 新增 %d 张，跳过重复 %d 张" % (imported, duplicates))
    return {"imported": imported, "duplicate": duplicates, "invalid": invalid, "total": len(files)}


def _backup_all_labels(project_id: str, job_id: str) -> str:
    with store.db() as conn:
        rows = conn.execute(
            "SELECT * FROM images WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
        ).fetchall()
    images = []
    for row in rows:
        item = dict(row)
        try:
            item["boxes"] = json.loads(item.get("boxes") or "[]")
        except Exception:
            item["boxes"] = []
        images.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "status": item["status"],
                "boxes": item["boxes"],
                "source": item["source"],
                "review_flag": item.get("review_flag"),
                "model_id": item.get("model_id"),
                "split": item.get("split"),
                "updated_at": item.get("updated_at"),
            }
        )
    folder = config.project_dir(project_id) / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (
        "before_predict_all_%s_%s.json"
        % (time.strftime("%Y%m%d_%H%M%S"), job_id[-6:])
    )
    target.write_text(
        json.dumps(
            {
                "project_id": project_id,
                "created_at": store.now_iso(),
                "reason": "全部范围批量预标前的自动备份",
                "classes": store.list_classes(project_id),
                "images": images,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(target.resolve())


def _predict_job(job_id: str, project_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    model_meta = store.get_any_model(project_id, payload.get("model_id", ""))
    if not model_meta:
        raise JobError("找不到选择的模型，请先完成一次训练")
    weights = Path(model_meta["path"])
    if not weights.exists():
        raise JobError("模型权重文件不存在，请重新训练")
    scope = payload.get("scope", "unlabeled")
    if scope not in ("unlabeled", "unconfirmed", "all", "stack"):
        raise JobError("未知的预标范围")
    conf = float(payload.get("conf", 0.25))
    review_threshold = float(payload.get("review_threshold", 0.55))
    if not 0.01 <= conf <= 0.95:
        raise JobError("预标置信度需在 0.01 到 0.95 之间")
    if not 0.01 <= review_threshold <= 0.95:
        raise JobError("复查阈值需在 0.01 到 0.95 之间")
    limit = int(payload.get("limit", 0) or 0)
    started_at = store.now_iso()
    targets = store.list_all_images_for_job(project_id, scope, limit if limit > 0 else None)
    if not targets:
        raise JobError("没有符合条件的图片。")
    class_keys = list(model_meta.get("classes") or [])
    if not class_keys:
        raise JobError("模型缺少类别信息")
    allowed_keys = {c["key"] for c in store.list_classes(project_id)}
    stack_classes: List[str] = []
    stack_class_set: set = set()
    is_stack = scope == "stack"
    if is_stack:
        stack_classes = list(dict.fromkeys(str(key) for key in (payload.get("stack_classes") or []) if key))
        if not stack_classes:
            raise JobError("叠加预标至少需要勾选一个模型类别")
        stack_class_set = set(stack_classes)
        if not stack_class_set.issubset(set(class_keys)):
            raise JobError("勾选的叠加类别不属于当前模型")
        if not stack_class_set.issubset(allowed_keys):
            raise JobError("勾选的叠加类别不在当前项目中，请先在标注工作台补齐类别")
    overwrite_all = scope == "all"
    backup_file = None
    if overwrite_all:
        _check_cancel(job_id, 0.01, "正在备份当前全部标注，之后才会覆盖")
        backup_file = _backup_all_labels(project_id, job_id)
    _check_cancel(job_id, 0.01, "加载模型，准备预标 %d 张" % len(targets))
    try:
        import torch

        device: Any = 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    model = YOLO(str(weights), task="detect")
    try:
        predict_imgsz = int((model_meta.get("config") or {}).get("imgsz") or 640)
    except Exception:
        predict_imgsz = 640
    paths = [str(config.images_dir(project_id) / row["stored_name"]) for row in targets]
    processed = with_boxes = empty = 0
    total_boxes = 0
    stream = model.predict(
        source=paths,
        stream=True,
        conf=conf,
        iou=0.6,
        imgsz=predict_imgsz,
        device=device,
        verbose=False,
    )
    for index, (row, result) in enumerate(zip(targets, stream), 1):
        if store.is_cancel_requested(job_id):
            raise JobCancelled("任务已取消")
        boxes: List[Dict[str, Any]] = []
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is not None:
            for box in raw_boxes:
                try:
                    cls_idx = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    x, y, w, h = [float(v) for v in box.xywhn[0].tolist()]
                    key = class_keys[cls_idx]
                except Exception:
                    continue
                if key not in allowed_keys:
                    continue
                if is_stack and key not in stack_class_set:
                    continue
                boxes.append(
                    {
                        "class_id": key,
                        "x": round(x, 6),
                        "y": round(y, 6),
                        "w": round(w, 6),
                        "h": round(h, 6),
                        "score": round(score, 4),
                        "source": "model",
                    }
                )
        boxes.sort(key=lambda item: -float(item.get("score") or 0))
        if is_stack:
            merged = store.save_stacked_prediction(
                project_id,
                row["id"],
                boxes,
                stack_classes,
                model_meta["id"],
                started_at,
                review_threshold,
            )
            if not merged["saved"]:
                processed += 1
                if index % 4 == 0 or processed == len(targets):
                    store.update_job(
                        job_id,
                        progress=0.01 + 0.98 * processed / len(targets),
                        message="叠加预标中 · %d / %d · 跳过已被人修改的图片" % (processed, len(targets)),
                    )
                continue
            processed += 1
            total_boxes += int(merged.get("model_boxes") or 0)
            if merged.get("count"):
                with_boxes += 1
            else:
                empty += 1
            if index % 4 == 0 or processed == len(targets):
                store.update_job(
                    job_id,
                    progress=0.01 + 0.98 * processed / len(targets),
                    message="叠加预标中 · %d / %d · 有框 %d，空结果 %d" % (processed, len(targets), with_boxes, empty),
                )
            continue
        if not boxes:
            flag = "empty"
            empty += 1
        elif min(float(b.get("score") or 0) for b in boxes) < review_threshold:
            flag = "low_conf"
            with_boxes += 1
        else:
            flag = "high"
            with_boxes += 1
        if boxes:
            total_boxes += len(boxes)
        saved = store.save_prediction(
            project_id,
            row["id"],
            boxes,
            flag,
            model_meta["id"],
            started_at,
            overwrite_all=overwrite_all,
        )
        if not saved:
            # A human edited or confirmed this image after the job started.
            processed += 1
            if index % 4 == 0 or processed == len(targets):
                store.update_job(
                    job_id,
                    progress=0.01 + 0.98 * processed / len(targets),
                    message="预标中 · %d / %d · 跳过已被人修改的图片" % (processed, len(targets)),
                )
            continue
        processed += 1
        if index % 4 == 0 or processed == len(targets):
            store.update_job(
                job_id,
                progress=0.01 + 0.98 * processed / len(targets),
                message="预标中 · %d / %d · 有框 %d，空结果 %d" % (processed, len(targets), with_boxes, empty),
            )
    message = "%s · %d 张草稿（%d 张有框，%d 张空结果），等待复查或批量接受" % (
        "叠加预标完成" if is_stack else "预标完成",
        processed,
        with_boxes,
        empty,
    )
    if backup_file:
        message += "；原标注已备份到 backups/%s" % Path(backup_file).name
    store.update_job(job_id, progress=1.0, message=message)
    return {
        "processed": processed,
        "with_boxes": with_boxes,
        "empty": empty,
        "boxes": total_boxes,
        "model_id": model_meta["id"],
        "scope": scope,
        "stack_classes": stack_classes,
        "backup_file": backup_file,
    }


def _augment_job(job_id: str, project_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    preset = payload.get("preset") or "standard"
    try:
        resolved = offline_params.resolve_config(
            preset,
            payload.get("params") or {},
            payload.get("copies") or 1,
            payload.get("seed", offline_params.DEFAULT_SEED),
        )
    except ValueError as exc:
        raise JobError("增强参数无效：%s" % exc)
    try:
        copies_mode = offline_params.validate_copies_mode(payload.get("copies_mode") or "fixed")
    except ValueError as exc:
        raise JobError("增强份数模式无效：%s" % exc)
    path = str(payload.get("path") or "")
    if not path:
        raise JobError("增强后保存路径为空")
    copies = resolved["copies"]
    label_override = str(payload.get("label") or "") or None

    def progress(done: int, total: int) -> None:
        if store.is_cancel_requested(job_id):
            raise _AugmentCancelled()
        store.update_job(
            job_id,
            progress=0.02 + 0.96 * done / max(1, total),
            message="增强导出中 · %d / %d 张原图 · %s（%s）" % (
                done,
                total,
                label_override or resolved["label"],
                "有占比类别逐项各 1 份" if copies_mode == "active_categories" else "固定份数、按概率抽取",
            ),
        )

    _check_cancel(job_id, 0.01, "准备离线增强数据与输出目录")
    try:
        summary = offline_augment.run_project_offline(
            project_id,
            path,
            copies,
            params=resolved["params"],
            preset=preset,
            seed=resolved["seed"],
            label_override=label_override,
            copies_mode=copies_mode,
            progress=progress,
        )
    except _AugmentCancelled:
        raise JobCancelled("任务已取消，已生成的输出文件会保留在输出目录")
    except ValueError as exc:
        raise JobError(str(exc))
    message = "离线增强完成 · 原图 %d + 增强 %d = 总计 %d 张图片 / %d 个标签；输出：%s" % (
        summary["original_images"],
        summary["augmented_images"],
        summary["total_images"],
        summary["total_labels"],
        Path(summary["output_dir"]).name,
    )
    store.update_job(job_id, progress=1.0, message=message)
    return summary


class JobManager:
    def __init__(self) -> None:
        self._executor: Optional[ThreadPoolExecutor] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._executor is None:
                store.set_queued_jobs_cancelled()
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-job")

    def enqueue(self, project_id: str, kind: str, payload: Dict[str, Any]) -> str:
        if self._executor is None:
            self.start()
        job_id = "j_" + uuid.uuid4().hex[:12]
        store.insert_job(job_id, project_id, kind, payload)
        assert self._executor is not None
        self._executor.submit(self._run, job_id, project_id, kind, payload)
        return job_id

    def cancel(self, job_id: str) -> None:
        store.request_job_cancel(job_id)

    def _run(self, job_id: str, project_id: str, kind: str, payload: Dict[str, Any]) -> None:
        try:
            if store.is_cancel_requested(job_id):
                store.update_job(job_id, message="任务已取消", status="cancelled")
                return
            store.update_job(job_id, progress=0.005, message="开始执行", status="running")
            if kind == "train":
                result = _train_job(job_id, project_id, payload)
            elif kind == "predict":
                result = _predict_job(job_id, project_id, payload)
            elif kind == "import":
                result = _import_path_job(job_id, project_id, payload)
            elif kind == "augment":
                result = _augment_job(job_id, project_id, payload)
            else:
                raise JobError("未知的任务类型")
            if store.is_cancel_requested(job_id):
                store.update_job(job_id, message="任务已取消", status="cancelled")
            else:
                current = store.get_job(job_id) or {}
                store.update_job(
                    job_id,
                    progress=1.0,
                    message=current.get("message") or "任务完成",
                    status="succeeded",
                    result=result,
                )
        except JobCancelled as exc:
            store.update_job(job_id, message=str(exc) or "任务已取消", status="cancelled")
        except JobError as exc:
            traceback.print_exc()
            store.update_job(job_id, message="失败：" + str(exc), status="failed")
        except Exception as exc:
            traceback.print_exc()
            store.update_job(job_id, message="失败：%s" % exc, status="failed")


job_manager = JobManager()
