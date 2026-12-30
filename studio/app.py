from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import (
    __version__,
    augment,
    config,
    custom_models,
    demo,
    exporter,
    importer,
    jobs,
    label_importer,
    model_search,
    offline_augment,
    offline_params,
    quick_export,
    store,
    system_dialogs,
)


app = FastAPI(title="YOLO 闭环标注台", version=__version__)
app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")


@app.on_event("startup")
def _startup() -> None:
    store.init_db()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs.job_manager.start()
    # Existing auto-save folders may predate the class-file feature; keep
    # class.txt / classes.txt up to date as soon as the service starts.
    for project in store.list_projects():
        try:
            quick_export.write_class_files(project["id"])
        except Exception:
            pass


@app.middleware("http")
async def _no_cache_api(request: Any, call_next: Any) -> Any:
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class ProjectIn(BaseModel):
    name: str = ""


class ClassIn(BaseModel):
    name: str


class ClassDeleteIn(BaseModel):
    keys: List[str] = []


class BoxIn(BaseModel):
    class_id: str
    x: float
    y: float
    w: float
    h: float
    score: Optional[float] = None


class LabelsIn(BaseModel):
    boxes: List[BoxIn] = []
    action: str = "save"


class AcceptIn(BaseModel):
    min_score: float = 0.7
    ids: Optional[List[str]] = None


class TrainIn(BaseModel):
    epochs: int = 12
    imgsz: int = 640
    batch: int = 8
    base_model: str = config.DEFAULT_WEIGHT
    augment_preset: Optional[str] = None
    augment_params: Optional[Dict[str, Any]] = None
    augment_copies: Optional[int] = None
    augment_copies_mode: Optional[str] = None
    augment_seed: Optional[int] = None
    augment_scheme_name: Optional[str] = None
    model_name: str = ""


class AugmentIn(BaseModel):
    preset: str = "standard"
    params: Optional[Dict[str, float]] = None


class OfflineAugmentConfigIn(BaseModel):
    path: Optional[str] = None
    copies: Optional[int] = None
    copies_mode: Optional[str] = None
    preset: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None


class OfflineAugmentRunIn(BaseModel):
    preset: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    copies: Optional[int] = None
    copies_mode: Optional[str] = None
    seed: Optional[int] = None


class AugmentSchemeCreateIn(BaseModel):
    name: str
    preset: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    copies: Optional[int] = None
    seed: Optional[int] = None


class AugmentSchemeSelectIn(BaseModel):
    scheme_id: str


class AugmentSchemeRenameIn(BaseModel):
    name: str


class PredictIn(BaseModel):
    model_id: str
    scope: str = "unlabeled"
    conf: float = 0.25
    review_threshold: float = 0.55
    limit: int = 0
    stack_classes: Optional[List[str]] = None


class ImportPathIn(BaseModel):
    path: str


class ExportFolderIn(BaseModel):
    path: str
    format: str = "txt"
    include_drafts: bool = False
    mode: str = "subfolder"
    overwrite: bool = False


class ModelSearchIn(BaseModel):
    query: str


class ModelDownloadIn(BaseModel):
    result_id: str
    target_dir: Optional[str] = None


class ModelSearchConfigIn(BaseModel):
    ai_api_key: Optional[str] = None
    ai_base_url: Optional[str] = None
    ai_model: Optional[str] = None
    ai_active_id: Optional[str] = None
    ai_providers: Optional[List[Dict[str, Any]]] = None
    platform_credentials: Optional[List[Dict[str, Any]]] = None
    clear_keys: bool = False


class ImportAnnotationsIn(BaseModel):
    path: str
    format: str = "auto"
    overwrite: bool = False


class FolderPickIn(BaseModel):
    title: str = "选择文件夹"
    initial_path: str = ""


class FilePickIn(BaseModel):
    title: str = "选择文件"
    initial_path: str = ""
    extensions: List[str] = []


class FolderOpenIn(BaseModel):
    path: str


class QuickExportIn(BaseModel):
    path: str = ""
    format: str = "txt"


class QuickSyncIn(BaseModel):
    image_id: str


class CustomModelInspectIn(BaseModel):
    path: str


class CustomModelRegisterIn(BaseModel):
    path: str
    architecture: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def require_project(project_id: str) -> Dict[str, Any]:
    project = store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return project


def clean_name(value: str, label: str = "名称", limit: int = 80) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="%s不能为空" % label)
    return cleaned[:limit]


def validate_boxes(project_id: str, boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    class_keys = {c["key"] for c in store.list_classes(project_id)}
    cleaned: List[Dict[str, Any]] = []
    for index, box in enumerate(boxes):
        key = str(box.get("class_id", ""))
        if key not in class_keys:
            raise HTTPException(status_code=400, detail="第 %d 个框引用了不存在的类别" % (index + 1))
        try:
            x, y, w, h = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
        except Exception:
            raise HTTPException(status_code=400, detail="第 %d 个框的坐标无效" % (index + 1))
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise HTTPException(status_code=400, detail="框坐标必须是有限数值")
        if w <= 0 or h <= 0:
            raise HTTPException(status_code=400, detail="框的宽高必须大于 0")
        x1, x2 = max(0.0, x - w / 2), min(1.0, x + w / 2)
        y1, y2 = max(0.0, y - h / 2), min(1.0, y + h / 2)
        if x2 - x1 < 0.001 or y2 - y1 < 0.001:
            raise HTTPException(status_code=400, detail="框太小或完全在图片外")
        item: Dict[str, Any] = {
            "class_id": key,
            "x": round((x1 + x2) / 2, 6),
            "y": round((y1 + y2) / 2, 6),
            "w": round(x2 - x1, 6),
            "h": round(y2 - y1, 6),
        }
        score = box.get("score")
        if score is not None:
            value = float(score)
            if math.isfinite(value) and 0.0 <= value <= 1.0:
                item["score"] = round(value, 4)
                item["source"] = box.get("source") or "model"
        cleaned.append(item)
    return cleaned


def _overview(project_id: str) -> Dict[str, Any]:
    return {
        "project": require_project(project_id),
        "classes": store.list_classes(project_id),
        "stats": store.stats(project_id),
        "augment": store.get_augment_config(project_id),
        "offline_augment": offline_augment.get_config(project_id),
        "augment_schemes": offline_augment.list_custom_schemes(project_id),
        "quick_export": quick_export.get_config(project_id),
    }


# ---------------------------------------------------------------------------
# Pages and metadata
# ---------------------------------------------------------------------------


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        str(config.WEB_DIR / "index.html"), headers={"Cache-Control": "no-cache"}
    )


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    return FileResponse(str(config.WEB_DIR / "favicon.svg"), media_type="image/svg+xml")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "version": __version__}


@app.get("/api/meta")
def meta() -> Dict[str, Any]:
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda else None
    except Exception:
        cuda, gpu_name = False, None
    weights = [
        {
            "id": key,
            "label": info["label"],
            "group": info.get("group", "其他"),
            "hint": info["hint"],
            "available": True,
            "downloaded": Path(info["path"]).exists(),
        }
        for key, info in config.AVAILABLE_WEIGHTS.items()
    ]
    presets = []
    for key, preset in config.AUGMENT_PRESETS.items():
        presets.append(
            {
                "id": key,
                "label": preset["label"],
                "tagline": preset["tagline"],
                "description": preset["description"],
                "train": preset["train"],
                "preview": preset["preview"],
            }
        )
    return {
        "version": __version__,
        "device": {"cuda": cuda, "gpu": gpu_name, "cpu": not cuda},
        "weights": weights,
        "augment_presets": presets,
        "augment_params": [
            {"key": key, **spec} for key, spec in config.AUGMENT_PARAM_SPECS.items()
        ],
        "offline_augment_presets": offline_params.presets_for_ui(),
        "offline_augment_params": offline_params.specs_for_ui(),
        "offline_augment_limits": {"max_copies": offline_params.MAX_COPIES},
        "export_formats": [
            {"id": key, **info} for key, info in exporter.EXPORT_FORMATS.items()
        ],
        "limits": {"max_upload_mb": config.MAX_UPLOAD_BYTES // (1024 * 1024)},
    }


@app.post("/api/system/select-folder")
def system_select_folder(payload: FolderPickIn) -> Dict[str, Any]:
    try:
        path = system_dialogs.select_folder(payload.title or "选择文件夹", payload.initial_path or "")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="无法打开文件夹选择窗口：%s" % exc)
    if not path:
        return {"path": None, "cancelled": True}
    return {"path": path, "cancelled": False}


@app.post("/api/system/select-file")
def system_select_file(payload: FilePickIn) -> Dict[str, Any]:
    try:
        path = system_dialogs.select_file(
            payload.title or "选择文件",
            payload.initial_path or "",
            payload.extensions or [".pt"],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="无法打开文件选择窗口：%s" % exc)
    if not path:
        return {"path": None, "cancelled": True}
    return {"path": path, "cancelled": False}


@app.post("/api/system/open-folder")
def system_open_folder(payload: FolderOpenIn) -> Dict[str, Any]:
    try:
        system_dialogs.open_folder(payload.path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="无法打开文件夹：%s" % exc)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------


@app.get("/api/projects")
def projects() -> Dict[str, Any]:
    return {"projects": store.list_projects()}


@app.post("/api/projects")
def create_project(payload: ProjectIn) -> Dict[str, Any]:
    project = store.create_project(clean_name(payload.name, "项目名称"))
    return _overview(project["id"])


@app.post("/api/projects/demo")
def create_demo() -> Dict[str, Any]:
    try:
        project = demo.create_demo_project()
    except Exception as exc:
        raise HTTPException(status_code=500, detail="演示项目创建失败：%s" % exc)
    return _overview(project["id"])


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> Dict[str, Any]:
    return _overview(project_id)


@app.post("/api/projects/{project_id}/classes")
def create_class(project_id: str, payload: ClassIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        created = store.add_class(project_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    quick_export.write_class_files(project_id)
    return {"class": created, "classes": store.list_classes(project_id)}


@app.patch("/api/projects/{project_id}/classes/{class_key}")
def update_class(project_id: str, class_key: str, payload: ClassIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        store.rename_class(project_id, class_key, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    quick_export.write_class_files(project_id)
    return {"classes": store.list_classes(project_id)}


@app.delete("/api/projects/{project_id}/classes/{class_key}")
def remove_class(project_id: str, class_key: str) -> Dict[str, Any]:
    require_project(project_id)
    try:
        store.delete_class(project_id, class_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    quick_export.write_class_files(project_id)
    return {"classes": store.list_classes(project_id)}


@app.post("/api/projects/{project_id}/classes/batch-delete")
def batch_remove_classes(project_id: str, payload: ClassDeleteIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        result = store.delete_classes(project_id, payload.keys)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    quick_export.write_class_files(project_id)
    return result


# ---------------------------------------------------------------------------
# Images and labels
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/images")
def images(
    project_id: str,
    filter: str = Query("all"),
    page: int = Query(1),
    page_size: int = Query(24),
) -> Dict[str, Any]:
    require_project(project_id)
    try:
        return store.list_images(project_id, filter, page, page_size)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/images/upload")
async def upload_images(project_id: str, files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    require_project(project_id)
    if len(files) > 60:
        raise HTTPException(status_code=400, detail="单次最多上传 60 张，请分批导入")
    imported = duplicates = invalid = 0
    errors: List[str] = []
    for upload in files:
        try:
            data = await upload.read()
            if len(data) > config.MAX_UPLOAD_BYTES:
                invalid += 1
                errors.append("%s 超过 80MB" % upload.filename)
                continue
            status, _ = importer.import_image_bytes(
                project_id, upload.filename or "image", data, source="upload"
            )
            if status == "imported":
                imported += 1
            elif status == "duplicate":
                duplicates += 1
            else:
                invalid += 1
        except ValueError as exc:
            invalid += 1
            errors.append(str(exc))
        except Exception:
            invalid += 1
    return {
        "imported": imported,
        "duplicate": duplicates,
        "invalid": invalid,
        "errors": errors[:5],
        "stats": store.stats(project_id),
    }


@app.post("/api/projects/{project_id}/import-path")
def import_local_path(project_id: str, payload: ImportPathIn) -> Dict[str, Any]:
    require_project(project_id)
    raw = (payload.path or "").strip().strip('"')
    if not raw:
        raise HTTPException(status_code=400, detail="请填写图片文件夹或单张图片的路径")
    path = Path(raw).expanduser()
    if not path.exists():
        raise HTTPException(status_code=400, detail="路径不存在：%s" % raw)
    if not importer.list_image_files(path):
        raise HTTPException(status_code=400, detail="这个位置没有找到支持的图片格式")
    job_id = jobs.job_manager.enqueue(project_id, "import", {"path": str(path)})
    return {"job_id": job_id}


@app.get("/api/projects/{project_id}/images/{image_id}")
def image_detail(project_id: str, image_id: str) -> Dict[str, Any]:
    require_project(project_id)
    image = store.get_image(project_id, image_id)
    if not image:
        raise HTTPException(status_code=404, detail="图片不存在")
    return image


@app.get("/api/projects/{project_id}/images/{image_id}/file")
def image_file(project_id: str, image_id: str) -> FileResponse:
    require_project(project_id)
    image = store.get_image(project_id, image_id)
    if not image:
        raise HTTPException(status_code=404, detail="图片不存在")
    path = config.images_dir(project_id) / image["stored_name"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="图片文件已不在磁盘上")
    return FileResponse(
        str(path),
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.put("/api/projects/{project_id}/images/{image_id}/labels")
def put_labels(project_id: str, image_id: str, payload: LabelsIn) -> Dict[str, Any]:
    require_project(project_id)
    if payload.action not in ("save", "confirm", "negative"):
        raise HTTPException(status_code=400, detail="未知的标注操作")
    if not store.get_image(project_id, image_id):
        raise HTTPException(status_code=404, detail="图片不存在")
    boxes = validate_boxes(project_id, [b.model_dump() for b in payload.boxes])
    try:
        image = store.update_labels(project_id, image_id, boxes, payload.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"image": image, "stats": store.stats(project_id)}


@app.post("/api/projects/{project_id}/accept")
def accept_drafts(project_id: str, payload: AcceptIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        result = store.accept_drafts(project_id, float(payload.min_score), payload.ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result["stats"] = store.stats(project_id)
    return result


@app.post("/api/projects/{project_id}/annotations/import")
def import_annotations(project_id: str, payload: ImportAnnotationsIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        return label_importer.import_annotations(
            project_id, payload.path, payload.format, payload.overwrite
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="读取标注失败：%s" % exc)


@app.put("/api/projects/{project_id}/quick-export")
def update_quick_export(project_id: str, payload: QuickExportIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        saved = quick_export.set_config(project_id, payload.path, payload.format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="无法使用这个文件夹：%s" % exc)
    return {"quick_export": saved}


@app.post("/api/projects/{project_id}/quick-export/sync")
def sync_quick_export(project_id: str, payload: QuickSyncIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        return quick_export.sync_image(project_id, payload.image_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="写入自动保存文件夹失败：%s" % exc)


# ---------------------------------------------------------------------------
# Training, augmentation and prediction
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/train/preflight")
def train_preflight(project_id: str) -> Dict[str, Any]:
    require_project(project_id)
    return store.training_preflight(project_id)


@app.get("/api/projects/{project_id}/models")
def models(project_id: str) -> Dict[str, Any]:
    require_project(project_id)
    return {
        "models": store.list_models(project_id),
        "external_models": store.list_external_models(project_id),
    }


@app.get("/api/model-search/config")
def model_search_config() -> Dict[str, Any]:
    return model_search.get_public_config()


@app.put("/api/model-search/config")
def update_model_search_config(payload: ModelSearchConfigIn) -> Dict[str, Any]:
    try:
        return model_search.update_config(payload.dict())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=500, detail="保存搜索设置失败：%s" % exc)


@app.post("/api/model-search/search")
def search_public_models(payload: ModelSearchIn) -> Dict[str, Any]:
    try:
        return model_search.search_models(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="模型搜索失败：%s" % model_search._safe_error(exc))


@app.post("/api/model-search/download")
def download_public_model(payload: ModelDownloadIn) -> Dict[str, Any]:
    try:
        return model_search.download_result(payload.result_id, payload.target_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=500, detail="写入模型文件失败：%s" % exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="模型下载失败：%s" % model_search._safe_error(exc))


@app.post("/api/model-search/download/start")
def start_public_model_download(payload: ModelDownloadIn) -> Dict[str, Any]:
    try:
        return model_search.start_download_task(payload.result_id, payload.target_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="启动模型下载失败：%s" % model_search._safe_error(exc))


@app.get("/api/model-search/download/status/{task_id}")
def public_model_download_status(task_id: str) -> Dict[str, Any]:
    task = model_search.get_download_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="下载任务不存在或已过期")
    return task


@app.post("/api/projects/{project_id}/custom-models/inspect")
def inspect_custom_model(project_id: str, payload: CustomModelInspectIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        return custom_models.inspect_custom_model(project_id, payload.path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="读取模型失败：%s" % exc)


@app.post("/api/projects/{project_id}/custom-models")
def register_custom_model(project_id: str, payload: CustomModelRegisterIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        return custom_models.register_custom_model(project_id, payload.path, payload.architecture)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="载入自定义模型失败：%s" % exc)


@app.put("/api/projects/{project_id}/augment")
def update_augment(project_id: str, payload: AugmentIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        saved = store.save_augment_config(project_id, payload.preset, payload.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"augment": saved}


@app.put("/api/projects/{project_id}/offline-augment")
def update_offline_augment(project_id: str, payload: OfflineAugmentConfigIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        saved = offline_augment.set_config(
            project_id,
            payload.path,
            payload.copies,
            payload.preset,
            payload.params,
            payload.seed,
            payload.copies_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="无法使用增强后保存路径：%s" % exc)
    return {"offline_augment": saved}


@app.get("/api/projects/{project_id}/augment-schemes")
def get_augment_schemes(project_id: str) -> Dict[str, Any]:
    require_project(project_id)
    return {
        "config": offline_augment.get_config(project_id),
        "schemes": offline_augment.list_custom_schemes(project_id),
    }


@app.post("/api/projects/{project_id}/augment-schemes")
def create_augment_scheme(project_id: str, payload: AugmentSchemeCreateIn) -> Dict[str, Any]:
    require_project(project_id)
    current = offline_augment.get_config(project_id)
    try:
        config_payload = offline_augment.create_custom_scheme(
            project_id,
            payload.name,
            payload.preset if payload.preset is not None else current["preset"],
            payload.params if payload.params is not None else current["params"],
            payload.copies if payload.copies is not None else current["copies"],
            payload.seed if payload.seed is not None else current["seed"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "offline_augment": config_payload,
        "augment_schemes": offline_augment.list_custom_schemes(project_id),
    }


@app.post("/api/projects/{project_id}/augment-schemes/select")
def select_augment_scheme(project_id: str, payload: AugmentSchemeSelectIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        config_payload = offline_augment.select_scheme(project_id, payload.scheme_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "offline_augment": config_payload,
        "augment_schemes": offline_augment.list_custom_schemes(project_id),
    }


@app.put("/api/projects/{project_id}/augment-schemes/{scheme_id}")
def rename_augment_scheme(project_id: str, scheme_id: str, payload: AugmentSchemeRenameIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        config_payload = offline_augment.rename_custom_scheme(project_id, scheme_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "offline_augment": config_payload,
        "augment_schemes": offline_augment.list_custom_schemes(project_id),
    }


@app.delete("/api/projects/{project_id}/augment-schemes/{scheme_id}")
def delete_augment_scheme(project_id: str, scheme_id: str) -> Dict[str, Any]:
    require_project(project_id)
    try:
        config_payload = offline_augment.delete_custom_scheme(project_id, scheme_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "offline_augment": config_payload,
        "augment_schemes": offline_augment.list_custom_schemes(project_id),
    }


@app.post("/api/projects/{project_id}/offline-augment/run")
def run_offline_augment(project_id: str, payload: OfflineAugmentRunIn) -> Dict[str, Any]:
    require_project(project_id)
    cfg = offline_augment.get_config(project_id)
    try:
        resolved = offline_params.resolve_config(
            payload.preset if payload.preset is not None else cfg["preset"],
            payload.params if payload.params is not None else cfg["params"],
            payload.copies if payload.copies is not None else cfg["copies"],
            payload.seed if payload.seed is not None else cfg["seed"],
        )
        copies_mode = offline_params.validate_copies_mode(
            payload.copies_mode if payload.copies_mode is not None else cfg["copies_mode"]
        )
        active_categories = offline_params.active_categories(resolved["params"]) if copies_mode == "active_categories" else []
        effective_copies = len(active_categories) if copies_mode == "active_categories" else resolved["copies"]
        label_override = ""
        if (
            cfg.get("custom_id")
            and resolved["preset"] == cfg["preset"]
            and resolved["params"] == cfg["params"]
        ):
            label_override = cfg["label"]
        count = offline_augment.count_project_sources(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if count <= 0:
        raise HTTPException(
            status_code=400,
            detail="没有可增强的已确认训练图片（需要带标注框）。请先确认标注或完成训练划分。",
        )
    job_id = jobs.job_manager.enqueue(
        project_id,
        "augment",
        {
            "path": cfg["path"],
            "copies": resolved["copies"],
            "preset": resolved["preset"],
            "params": resolved["params"],
            "seed": resolved["seed"],
            "label": label_override,
            "copies_mode": copies_mode,
        },
    )
    return {
        "job_id": job_id,
        "source_images": count,
        "path": cfg["path"],
        "copies": resolved["copies"],
        "copies_mode": copies_mode,
        "effective_copies": effective_copies,
        "preset": resolved["preset"],
        "label": label_override or resolved["label"],
        "params": resolved["params"],
        "seed": resolved["seed"],
    }


@app.post("/api/projects/{project_id}/offline-augment/preview")
def offline_augment_preview(project_id: str, payload: OfflineAugmentRunIn) -> Dict[str, Any]:
    require_project(project_id)
    cfg = offline_augment.get_config(project_id)
    try:
        resolved = offline_params.resolve_config(
            payload.preset if payload.preset is not None else cfg["preset"],
            payload.params if payload.params is not None else cfg["params"],
            payload.copies if payload.copies is not None else cfg["copies"],
            payload.seed if payload.seed is not None else cfg["seed"],
        )
        copies_mode = offline_params.validate_copies_mode(
            payload.copies_mode if payload.copies_mode is not None else cfg["copies_mode"]
        )
        label_override = ""
        if (
            cfg.get("custom_id")
            and resolved["preset"] == cfg["preset"]
            and resolved["params"] == cfg["params"]
        ):
            label_override = cfg["label"]
        items = offline_augment.make_offline_previews(
            project_id,
            resolved["preset"],
            resolved["params"],
            resolved["copies"],
            resolved["seed"],
            copies_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = []
    for item in items:
        result.append(
            {
                "filename": item["filename"],
                "caption": item["caption"],
                "op": item["op"],
                "before_url": "/api/projects/%s/previews/%s" % (project_id, item["before"]),
                "after_url": "/api/projects/%s/previews/%s" % (project_id, item["after"]),
            }
        )
    return {
        "preset": resolved["preset"],
        "label": label_override or resolved["label"],
        "customized": resolved["customized"],
        "params": resolved["params"],
        "copies_mode": copies_mode,
        "items": result,
        "count": len(result),
    }


@app.post("/api/projects/{project_id}/train")
def train(project_id: str, payload: TrainIn) -> Dict[str, Any]:
    require_project(project_id)
    if not 1 <= payload.epochs <= 200:
        raise HTTPException(status_code=400, detail="训练轮数需在 1 到 200 之间")
    if payload.imgsz not in (320, 416, 512, 640, 800, 960, 1024):
        raise HTTPException(status_code=400, detail="图片尺寸需是 320–1024 之间的常用值")
    if not 1 <= payload.batch <= 64:
        raise HTTPException(status_code=400, detail="批大小需在 1 到 64 之间")
    current_augment = offline_augment.get_config(project_id)
    try:
        augment_config = offline_params.resolve_config(
            payload.augment_preset if payload.augment_preset is not None else current_augment["preset"],
            payload.augment_params if payload.augment_params is not None else current_augment["params"],
            payload.augment_copies if payload.augment_copies is not None else current_augment["copies"],
            payload.augment_seed if payload.augment_seed is not None else current_augment["seed"],
        )
        copies_mode = offline_params.validate_copies_mode(
            payload.augment_copies_mode if payload.augment_copies_mode is not None else current_augment["copies_mode"]
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="增强参数无效：%s" % exc)
    if payload.augment_scheme_name:
        augment_config["label"] = str(payload.augment_scheme_name)[:60]
        augment_config["customized"] = True
    elif (
        current_augment.get("custom_id")
        and augment_config["preset"] == current_augment["preset"]
        and augment_config["params"] == current_augment["params"]
    ):
        augment_config["label"] = current_augment["label"]
        augment_config["customized"] = True
    if not (payload.base_model in config.AVAILABLE_WEIGHTS or payload.base_model.startswith("model:")):
        raise HTTPException(status_code=400, detail="未知的基础权重")
    if payload.base_model.startswith("model:"):
        if not store.get_model(project_id, payload.base_model.split(":", 1)[1]):
            raise HTTPException(status_code=400, detail="找不到选择的上一轮模型")
    preflight = store.training_preflight(project_id)
    if not preflight["ok"]:
        raise HTTPException(status_code=400, detail="；".join(preflight["errors"]))
    config_payload = payload.model_dump()
    config_payload.update(
        {
            "augment_preset": augment_config["preset"],
            "augment_params": augment_config["params"],
            "augment_copies": augment_config["copies"],
            "augment_copies_mode": copies_mode,
            "augment_seed": augment_config["seed"],
            "augment_label": augment_config["label"],
            "augment_customized": augment_config["customized"],
        }
    )
    job_id = jobs.job_manager.enqueue(project_id, "train", config_payload)
    return {"job_id": job_id, "preflight": preflight}


@app.post("/api/projects/{project_id}/augment-preview")
def augment_preview(project_id: str, payload: AugmentIn) -> Dict[str, Any]:
    require_project(project_id)
    try:
        resolved = config.resolve_augment(payload.preset, payload.params)
        items = augment.make_previews(project_id, payload.preset, payload.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = []
    for item in items:
        result.append(
            {
                "filename": item["filename"],
                "caption": item["caption"],
                "op": item["op"],
                "before_url": "/api/projects/%s/previews/%s" % (project_id, item["before"]),
                "after_url": "/api/projects/%s/previews/%s" % (project_id, item["after"]),
            }
        )
    return {
        "preset": payload.preset,
        "label": resolved["label"],
        "customized": resolved["customized"],
        "params": resolved["params"],
        "items": result,
        "count": len(result),
    }


@app.get("/api/projects/{project_id}/previews/{filename}")
def preview_file(project_id: str, filename: str) -> FileResponse:
    require_project(project_id)
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="文件名无效")
    path = config.previews_dir(project_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="预览图片不存在")
    return FileResponse(str(path), headers={"Cache-Control": "no-store"})


@app.post("/api/projects/{project_id}/predict")
def predict(project_id: str, payload: PredictIn) -> Dict[str, Any]:
    require_project(project_id)
    model_meta = store.get_any_model(project_id, payload.model_id)
    if not model_meta:
        raise HTTPException(status_code=400, detail="请选择一个项目模型或已载入的自定义模型")
    if payload.scope not in ("unlabeled", "unconfirmed", "all", "stack"):
        raise HTTPException(status_code=400, detail="未知的预标范围")
    if payload.scope == "stack":
        selected = list(dict.fromkeys(str(key) for key in (payload.stack_classes or []) if key))
        model_keys = {str(key) for key in (model_meta.get("classes") or [])}
        project_keys = {c["key"] for c in store.list_classes(project_id)}
        if not selected:
            raise HTTPException(status_code=400, detail="叠加预标至少需要勾选一个模型类别")
        if not set(selected).issubset(model_keys):
            raise HTTPException(status_code=400, detail="勾选的叠加类别不属于当前模型")
        if not set(selected).issubset(project_keys):
            raise HTTPException(status_code=400, detail="勾选的叠加类别不在当前项目中，请先在标注工作台补齐类别")
    if not 0.01 <= payload.conf <= 0.95:
        raise HTTPException(status_code=400, detail="预标置信度需在 0.01 到 0.95 之间")
    if not 0.01 <= payload.review_threshold <= 0.95:
        raise HTTPException(status_code=400, detail="复查阈值需在 0.01 到 0.95 之间")
    if payload.limit < 0 or payload.limit > 100000:
        raise HTTPException(status_code=400, detail="预标张数无效")
    job_id = jobs.job_manager.enqueue(project_id, "predict", payload.model_dump())
    return {"job_id": job_id}


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/jobs")
def list_jobs(project_id: str, limit: int = Query(8)) -> Dict[str, Any]:
    require_project(project_id)
    return store.list_jobs(project_id, max(1, min(30, limit)))


@app.get("/api/projects/{project_id}/jobs/{job_id}")
def get_job(project_id: str, job_id: str) -> Dict[str, Any]:
    require_project(project_id)
    job = store.get_job(job_id)
    if not job or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@app.post("/api/projects/{project_id}/jobs/{job_id}/cancel")
def cancel_job(project_id: str, job_id: str) -> Dict[str, Any]:
    require_project(project_id)
    job = store.get_job(job_id)
    if not job or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] in ("queued", "running"):
        jobs.job_manager.cancel(job_id)
    return {"job": store.get_job(job_id)}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/export")
def export_dataset(
    project_id: str,
    fmt: str = Query("txt", alias="format"),
    include_drafts: bool = Query(False),
) -> FileResponse:
    project = require_project(project_id)
    classes = store.list_classes(project_id)
    if not classes:
        raise HTTPException(status_code=400, detail="项目还没有类别，无法导出")
    try:
        tmp_name, manifest = exporter.create_export_zip(project, classes, fmt, include_drafts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=500, detail="生成导出包失败：%s" % exc)
    fmt = (fmt or "txt").lower()
    scope = "with_drafts" if include_drafts else "confirmed"
    safe = exporter._safe_name(project["name"])
    return FileResponse(
        tmp_name,
        media_type="application/zip",
        filename="%s_%s_%s.zip" % (safe, scope, fmt),
        background=BackgroundTask(lambda: _safe_unlink(tmp_name)),
    )


@app.post("/api/projects/{project_id}/export-folder")
def export_dataset_folder(project_id: str, payload: ExportFolderIn) -> Dict[str, Any]:
    project = require_project(project_id)
    classes = store.list_classes(project_id)
    if not classes:
        raise HTTPException(status_code=400, detail="项目还没有类别，无法导出")
    try:
        result = exporter.export_to_folder(
            project,
            classes,
            payload.path,
            payload.format,
            payload.include_drafts,
            mode=payload.mode,
            overwrite=payload.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail="无法写入导出文件夹：%s" % exc)
    manifest = result["manifest"]
    return {
        "ok": True,
        "path": result["path"],
        "format": manifest["format"],
        "format_label": manifest["format_label"],
        "include_drafts": payload.include_drafts,
        "counts": manifest["counts"],
        "files": len(manifest["files"]),
        "mode": result.get("mode", "subfolder"),
        "mode_label": result.get("mode_label", ""),
        "overwritten": result.get("overwritten", 0),
    }


def _safe_unlink(path: str) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


@app.exception_handler(404)
async def not_found(_: Any, __: Any) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": "接口或页面不存在"})
