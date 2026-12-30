from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


OFFLINE_SCHEMA_VERSION = 3
DEFAULT_SEED = 20261230
MAX_COPIES = 10
PROBABILITY_KEYS = ("fliplr", "flipud", "rotate90", "scale", "adjust", "crop", "mosaic", "erasing")
LEGACY_PROBABILITY_KEYS = ("fliplr", "flipud", "rotate90", "mosaic", "erasing")
PROBABILITY_LABELS = {
    "fliplr": "水平翻转",
    "flipud": "垂直翻转",
    "rotate90": "旋转",
    "scale": "缩放",
    "adjust": "调节",
    "crop": "裁剪",
    "mosaic": "Mosaic",
    "erasing": "随机擦除",
}


# Ordered so the API and UI render controls in a predictable, grouped order.
OFFLINE_PARAM_SPECS: Dict[str, Dict[str, Any]] = {
    "fliplr": {
        "type": "float",
        "label": "水平翻转概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "geometry",
        "help": "0 关闭，1 每张都翻转；左右方向有含义的目标请设为 0。",
    },
    "flipud": {
        "type": "float",
        "label": "垂直翻转概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "geometry",
        "help": "0 关闭，1 每张都翻；多数地面俯拍任务建议保持 0。",
    },
    "rotate90": {
        "type": "float",
        "label": "旋转概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "geometry",
        "help": "按概率随机选择 90°、180° 或 270° 整倍数旋转，图像无损、框精确。",
    },
    "rotate_any": {
        "type": "bool",
        "label": "任意角度旋转（全局开关）",
        "default": False,
        "group": "geometry",
        "help": "全局开关，独立于占比条：开启后每一份增强副本都会按下方角度范围做任意角度旋转；关闭则不做。",
    },
    "angle_min": {
        "type": "float",
        "label": "最小旋转角",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "default": 0.0,
        "group": "geometry",
        "suffix": "°",
        "help": "旋转范围下界；负数为逆时针，正数为顺时针（相对框坐标计算）。",
    },
    "angle_max": {
        "type": "float",
        "label": "最大旋转角",
        "min": -180.0,
        "max": 180.0,
        "step": 1.0,
        "default": 0.0,
        "group": "geometry",
        "suffix": "°",
        "help": "旋转范围上界，必须不小于最小旋转角。",
    },
    "angle_mode": {
        "type": "choice",
        "label": "角度分布",
        "options": [
            {"value": "random", "label": "随机分布"},
            {"value": "even", "label": "平均分布"},
        ],
        "default": "random",
        "group": "geometry",
        "help": "平均分布会把角度范围均匀分摊到本次生成的所有增强图中。",
    },
    "border_mode": {
        "type": "choice",
        "label": "旋转填充",
        "options": [
            {"value": "constant", "label": "纯色填充"},
            {"value": "reflect", "label": "边缘反射"},
        ],
        "default": "constant",
        "group": "geometry",
        "help": "任意角度旋转后留下的边缘区域如何处理。",
    },
    "border_value": {
        "type": "int",
        "label": "填充灰度",
        "min": 0,
        "max": 255,
        "step": 1,
        "default": 0,
        "group": "geometry",
        "help": "纯色填充时的灰度：0 黑色，255 白色，114 常用中性灰。",
    },
    "scale": {
        "type": "float",
        "label": "缩放概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "geometry",
        "help": "占比条中的“缩放”。触发后按缩放范围随机放大/缩小，并裁剪或填充回原尺寸。",
    },
    "scale_min": {
        "type": "float",
        "label": "最小缩放倍数",
        "min": 0.2,
        "max": 3.0,
        "step": 0.05,
        "default": 1.0,
        "group": "geometry",
        "suffix": "×",
        "help": "1 以下缩小（填充），1 以上放大（裁剪）。",
    },
    "scale_max": {
        "type": "float",
        "label": "最大缩放倍数",
        "min": 0.2,
        "max": 3.0,
        "step": 0.05,
        "default": 1.0,
        "group": "geometry",
        "suffix": "×",
        "help": "必须不小于最小缩放倍数。",
    },
    "crop": {
        "type": "float",
        "label": "裁剪概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "geometry",
        "help": "占比条中的“裁剪”。触发后裁出随机区域再缩放回原尺寸；落在区域外的框丢弃，相交的框被裁剪。",
    },
    "crop_min": {
        "type": "float",
        "label": "最小裁剪比例",
        "min": 0.1,
        "max": 1.0,
        "step": 0.05,
        "default": 0.6,
        "group": "geometry",
        "help": "裁剪区域占原图宽高的最小比例。",
    },
    "crop_max": {
        "type": "float",
        "label": "最大裁剪比例",
        "min": 0.1,
        "max": 1.0,
        "step": 0.05,
        "default": 1.0,
        "group": "geometry",
        "help": "裁剪区域占原图宽高的最大比例，必须不小于最小比例。",
    },
    "mosaic": {
        "type": "float",
        "label": "Mosaic 拼图概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "pixel",
        "help": "我们原有能力：按概率把当前图与最多 3 张随机源图拼成四宫格。",
    },
    "hsv_h": {
        "type": "float",
        "label": "色相变化",
        "min": 0.0,
        "max": 0.1,
        "step": 0.005,
        "default": 0.0,
        "group": "pixel",
        "help": "在 ±值 范围内随机平移色相；颜色是判别依据时设为 0。",
    },
    "adjust": {
        "type": "float",
        "label": "调节概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "pixel",
        "help": "占比条中的“调节”。触发时把色相、饱和度、亮度三项按各自幅度一起随机调整。",
    },
    "hsv_s": {
        "type": "float",
        "label": "饱和度变化",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "pixel",
        "help": "在 ±值 范围内随机调整饱和度。",
    },
    "hsv_v": {
        "type": "float",
        "label": "亮度变化",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "pixel",
        "help": "在 ±值 范围内随机调整亮度。",
    },
    "erasing": {
        "type": "float",
        "label": "随机擦除概率",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "group": "pixel",
        "help": "按概率在图上画灰色遮挡块，模拟目标被遮挡；不改动标注框。",
    },
    "erasing_blocks": {
        "type": "int",
        "label": "擦除块数",
        "min": 1,
        "max": 8,
        "step": 1,
        "default": 2,
        "group": "pixel",
        "help": "每次触发随机擦除时绘制多少个灰色块。",
    },
    "erasing_area_min": {
        "type": "float",
        "label": "单块最小擦除面积",
        "min": 0.1,
        "max": 30.0,
        "step": 0.1,
        "default": 0.2,
        "group": "pixel",
        "suffix": "%",
        "help": "每块擦除面积占整张图片面积的百分比下限。",
    },
    "erasing_area_max": {
        "type": "float",
        "label": "单块最大擦除面积",
        "min": 0.1,
        "max": 30.0,
        "step": 0.1,
        "default": 2.0,
        "group": "pixel",
        "suffix": "%",
        "help": "每块擦除面积占整张图片面积的百分比上限；必须不小于下限。",
    },
}


OFFLINE_AUGMENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "label": "标准增强",
        "tagline": "推荐 · 8 项占比合计 100%",
        "description": "8 项占比合计 100%：水平翻转 25%、旋转 5%、缩放 15%、调节 15%、裁剪 5%、Mosaic 25%、随机擦除 10%；任意角度旋转 ±5° 作为独立全局开关。",
        "params": {
            "fliplr": 0.25,
            "flipud": 0.0,
            "rotate90": 0.05,
            "rotate_any": True,
            "angle_min": -5.0,
            "angle_max": 5.0,
            "angle_mode": "random",
            "border_mode": "constant",
            "border_value": 114,
            "scale": 0.15,
            "scale_min": 0.8,
            "scale_max": 1.2,
            "crop": 0.05,
            "crop_min": 0.6,
            "crop_max": 1.0,
            "mosaic": 0.25,
            "adjust": 0.15,
            "hsv_h": 0.015,
            "hsv_s": 0.5,
            "hsv_v": 0.35,
            "erasing": 0.10,
        },
    },
    "light": {
        "label": "轻量增强",
        "tagline": "保守",
        "description": "8 项占比：水平翻转 40%、缩放 25%、调节 35%（其余 0%）；加上 ±2° 全局任意角度旋转，适合文字或方向固定的目标。",
        "params": {
            "fliplr": 0.40,
            "flipud": 0.0,
            "rotate90": 0.0,
            "rotate_any": True,
            "angle_min": -2.0,
            "angle_max": 2.0,
            "angle_mode": "random",
            "border_mode": "constant",
            "border_value": 114,
            "scale": 0.25,
            "scale_min": 0.95,
            "scale_max": 1.05,
            "crop": 0.0,
            "crop_min": 0.8,
            "crop_max": 1.0,
            "mosaic": 0.0,
            "adjust": 0.35,
            "hsv_h": 0.005,
            "hsv_s": 0.2,
            "hsv_v": 0.15,
            "erasing": 0.0,
        },
    },
    "geometry": {
        "label": "几何增强（参考工具）",
        "tagline": "角度 · 旋转 · 裁剪",
        "description": "8 项占比：水平翻转 30%、旋转 15%、缩放 30%、裁剪 25%；并开启 -30°~30° 全局任意角度旋转；不做 HSV 与 Mosaic。",
        "params": {
            "fliplr": 0.30,
            "flipud": 0.0,
            "rotate90": 0.15,
            "rotate_any": True,
            "angle_min": -30.0,
            "angle_max": 30.0,
            "angle_mode": "random",
            "border_mode": "constant",
            "border_value": 0,
            "scale": 0.30,
            "scale_min": 0.8,
            "scale_max": 1.2,
            "crop": 0.25,
            "crop_min": 0.6,
            "crop_max": 0.9,
            "mosaic": 0.0,
            "adjust": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "erasing": 0.0,
        },
    },
    "off": {
        "label": "关闭增强",
        "tagline": "原样输出",
        "description": "生成关闭全部变换的增强副本，适合做对照组或只导出原图。",
        "params": {key: spec["default"] for key, spec in OFFLINE_PARAM_SPECS.items()},
    },
}


def get_preset(preset_name: str) -> Dict[str, Any]:
    preset = OFFLINE_AUGMENT_PRESETS.get(str(preset_name or ""))
    if not preset:
        raise ValueError("未知的离线增强方案：%s" % preset_name)
    return preset


def default_params(preset_name: str = "standard") -> Dict[str, Any]:
    return validate_params({}, base=get_preset(preset_name)["params"], strict=False)


def _coerce(spec: Dict[str, Any], raw: Any, key: str) -> Any:
    kind = spec["type"]
    label = spec["label"]
    if kind == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)) and raw in (0, 1):
            return bool(raw)
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                return True
            if lowered in ("false", "0", "no", "off"):
                return False
        raise ValueError("%s 需为 true 或 false" % label)
    if kind == "choice":
        value = str(raw).strip()
        allowed = [item["value"] for item in spec["options"]]
        if value not in allowed:
            raise ValueError("%s 需为 %s 之一" % (label, "、".join(allowed)))
        return value
    if isinstance(raw, bool):
        raise ValueError("%s 不是有效数字" % label)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("%s 不是有效数字" % label)
    if value != value:
        raise ValueError("%s 不能为 NaN" % label)
    if kind == "int":
        if not value.is_integer():
            raise ValueError("%s 需为整数" % label)
        value = int(value)
    low, high = float(spec["min"]), float(spec["max"])
    if value < low or value > high:
        raise ValueError(
            "%s 需在 %s 到 %s 之间" % (label, _fmt_num(low), _fmt_num(high))
        )
    return int(value) if kind == "int" else round(float(value), 6)


def _fmt_num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def validate_params(
    overrides: Optional[Dict[str, Any]] = None,
    base: Optional[Dict[str, Any]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Validate custom offline augmentation parameters.

    ``base`` supplies defaults for omitted keys. Unknown keys are rejected in strict
    mode (API/CLI) and ignored when reading older stored configs.
    """
    if base and is_legacy_params(base):
        base = migrate_legacy_params(base)
    supplied = base or {}
    result = {
        key: supplied.get(key, spec.get("default", 0))
        for key, spec in OFFLINE_PARAM_SPECS.items()
    }
    for key in list(result):
        result[key] = _coerce(OFFLINE_PARAM_SPECS[key], result[key], key)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("params 需为 JSON 对象（键值对）")
        for key, raw in overrides.items():
            if key not in OFFLINE_PARAM_SPECS:
                if strict:
                    raise ValueError("未知的离线增强参数：%s" % key)
                continue
            result[key] = _coerce(OFFLINE_PARAM_SPECS[key], raw, key)
    if result["angle_min"] > result["angle_max"]:
        raise ValueError("最小旋转角不能大于最大旋转角")
    if result["scale_min"] > result["scale_max"]:
        raise ValueError("最小缩放倍数不能大于最大缩放倍数")
    if result["crop_min"] > result["crop_max"]:
        raise ValueError("最小裁剪比例不能大于最大裁剪比例")
    if result["erasing_area_min"] > result["erasing_area_max"]:
        raise ValueError("单块最小擦除面积不能大于最大擦除面积")
    probability_sum = sum(float(result[key]) for key in PROBABILITY_KEYS)
    if not (probability_sum <= 1e-9 or abs(probability_sum - 1.0) <= 1e-5):
        raise ValueError(
            "8 项增强占比合计必须为 100%%（或全部为 0 关闭概率增强），当前为 %.1f%%"
            % (probability_sum * 100.0)
        )
    return result


def is_legacy_params(params: Any) -> bool:
    if not isinstance(params, dict):
        return False
    if isinstance(params.get("scale"), bool) or isinstance(params.get("crop"), bool):
        return True
    return "adjust" not in params and all(
        key in params for key in ("fliplr", "flipud", "rotate90", "scale", "crop", "mosaic", "erasing")
    )


def migrate_legacy_params(old: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the pre-v0.12 5-share schema to the 8-share schema.

    Existing five shares are kept first.  If they sum to less than 100% and the
    old config had scale/crop/HSV enabled, the remaining budget is split among
    those newly-created categories.  If the old five already sum to 100%, the
    new scale/adjust/crop shares start at 0 so the user's original five shares
    are not silently rewritten.
    """
    if not isinstance(old, dict):
        return {key: spec.get("default", 0) for key, spec in OFFLINE_PARAM_SPECS.items()}
    result: Dict[str, Any] = {
        key: spec.get("default", 0) for key, spec in OFFLINE_PARAM_SPECS.items()
    }
    for key in OFFLINE_PARAM_SPECS:
        if key in PROBABILITY_KEYS:
            continue
        if key in old:
            result[key] = old[key]
    p5 = {
        key: float(old.get(key, 0) or 0)
        for key in LEGACY_PROBABILITY_KEYS
    }
    total5 = sum(p5.values())
    for key, value in p5.items():
        result[key] = value
    scale_on = bool(old.get("scale")) if isinstance(old.get("scale"), bool) else float(old.get("scale", 0) or 0) > 0
    crop_on = bool(old.get("crop")) if isinstance(old.get("crop"), bool) else float(old.get("crop", 0) or 0) > 0
    adjust_on = any(float(old.get(key, 0) or 0) > 0 for key in ("hsv_h", "hsv_s", "hsv_v"))
    extra = {"scale": 0.0, "adjust": 0.0, "crop": 0.0}
    remaining = max(0.0, 1.0 - total5)
    if remaining > 1e-9:
        enabled = [
            key
            for key, on in (("scale", scale_on), ("adjust", adjust_on), ("crop", crop_on))
            if on
        ]
        if enabled:
            for key in enabled:
                extra[key] = remaining / len(enabled)
        elif total5 > 1e-9:
            factor = 1.0 / total5
            for key in p5:
                result[key] = round(p5[key] * factor, 6)
    result.update(extra)
    shares_total = sum(float(result[key]) for key in PROBABILITY_KEYS)
    if shares_total > 1e-9:
        target = max(PROBABILITY_KEYS, key=lambda key: float(result[key]))
        result[target] = max(0.0, float(result[target]) + (1.0 - shares_total))
    return validate_params({}, base=result, strict=False)


def active_categories(params: Dict[str, Any]) -> List[str]:
    checked = validate_params(params or {}, strict=True)
    return [key for key in PROBABILITY_KEYS if float(checked[key]) > 1e-9]


def validate_copies_mode(value: Any) -> str:
    mode = str(value or "fixed").strip()
    if mode not in ("fixed", "active_categories"):
        raise ValueError("增强份数模式需为 fixed 或 active_categories")
    return mode


def probability_allocations(params: Dict[str, Any]) -> Dict[str, float]:
    """Return the eight classification shares (0..1 each)."""

    checked = validate_params(params or {}, strict=True)
    return {key: float(checked[key]) for key in PROBABILITY_KEYS}


def validate_copies(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("增强份数必须是 1 到 %d 的整数" % MAX_COPIES)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("增强份数必须是 1 到 %d 的整数" % MAX_COPIES)
    if not number.is_integer() or int(number) < 1 or int(number) > MAX_COPIES:
        raise ValueError("增强份数必须是 1 到 %d 的整数" % MAX_COPIES)
    return int(number)


def validate_seed(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("随机种子必须是 0 到 2147483647 的整数")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("随机种子必须是 0 到 2147483647 的整数")
    if not number.is_integer() or int(number) < 0 or int(number) > 2147483647:
        raise ValueError("随机种子必须是 0 到 2147483647 的整数")
    return int(number)


def resolve_config(
    preset: str = "standard",
    params: Optional[Dict[str, Any]] = None,
    copies: Any = 1,
    seed: Any = DEFAULT_SEED,
    strict: bool = True,
) -> Dict[str, Any]:
    preset_info = get_preset(preset)
    base = validate_params({}, base=preset_info["params"], strict=False)
    merged = validate_params(params or {}, base=base, strict=strict)
    changed = False
    for key, spec in OFFLINE_PARAM_SPECS.items():
        default = base[key]
        value = merged[key]
        if spec["type"] == "float":
            changed = changed or abs(float(default) - float(value)) > 1e-9
        else:
            changed = changed or default != value
    label = ("自定义 · " + preset_info["label"]) if changed else preset_info["label"]
    return {
        "preset": preset,
        "preset_label": preset_info["label"],
        "label": label,
        "customized": changed,
        "params": merged,
        "copies": validate_copies(copies),
        "seed": validate_seed(seed),
        "schema_version": OFFLINE_SCHEMA_VERSION,
    }


def read_custom_params_file(
    path: Path,
    preset: str = "standard",
    copies: Any = 1,
    seed: Any = DEFAULT_SEED,
    copies_mode: Any = "fixed",
) -> Dict[str, Any]:
    """Read the JSON that the UI copies into the clipboard.

    Accepted envelopes:
      {"preset": "standard", "copies": 1, "seed": 20261230, "params": {...}}
      {"params": {...}}
      {...transform parameters only...}
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("自定义参数文件必须是 JSON 对象")
    if any(key in raw for key in ("params", "preset", "copies", "copies_mode", "seed")):
        chosen_preset = raw.get("preset", preset)
        chosen_copies = raw.get("copies", copies)
        chosen_seed = raw.get("seed", seed)
        chosen_mode = raw.get("copies_mode", copies_mode)
        params = raw.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("params 需为 JSON 对象")
        resolved = resolve_config(chosen_preset, params, chosen_copies, chosen_seed)
        resolved["copies_mode"] = validate_copies_mode(chosen_mode)
        scheme_name = " ".join(str(raw.get("name") or "").split()).strip()[:60]
        if scheme_name:
            resolved["label_override"] = scheme_name
        return resolved
    resolved = resolve_config(preset, raw, copies, seed)
    resolved["copies_mode"] = validate_copies_mode(copies_mode)
    return resolved


def specs_for_ui() -> List[Dict[str, Any]]:
    result = []
    for key, spec in OFFLINE_PARAM_SPECS.items():
        item = {"key": key}
        item.update(spec)
        result.append(item)
    return result


def presets_for_ui() -> List[Dict[str, Any]]:
    result = []
    for key, preset in OFFLINE_AUGMENT_PRESETS.items():
        result.append(
            {
                "id": key,
                "label": preset["label"],
                "tagline": preset["tagline"],
                "description": preset["description"],
                "params": validate_params({}, base=preset["params"], strict=False),
            }
        )
    return result
