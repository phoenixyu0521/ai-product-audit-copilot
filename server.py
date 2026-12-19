"""Step 4a：FastAPI 本机预审 API（上传安全校验 + 服务端规则白名单 + SQLite 审计留痕）。

安全与边界设计：
1. 默认仅绑定本机 `127.0.0.1:8000`，不对外网暴露。
2. 上传图片强制校验：仅允许 PNG/JPEG/WEBP（通过 Pillow 读取并 verify 真实格式，不信扩展名/Content-Type），
   单文件上限 10MB，以随机 UUID 文件名落盘至 `data/uploads/`（gitignored），默认保留 7 天。
3. 规则版本白名单由服务端依据 `rules.json` 校验并固化记录 `rule_version` 与 `rules_sha256`，
   杜绝客户端任意传版本号导致结果不可复现。
4. 人工改判接口仅向 `human_overrides` 表追加写入审计日志，绝不覆盖原始机器判定结果。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from pydantic import BaseModel, Field

from audit_engine import (
    DEFAULT_RULES_PATH,
    MaterialScan,
    audit_b001,
    diff_rule_versions,
    load_rules_config,
    parse_iso_date,
    scan_material_image,
)
from db import AuditDB, resolve_default_db_path

DEFAULT_UPLOAD_DIR = Path("data/uploads")
DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_O2_DEV_DIR = Path("data/o2_public/03_公开开发集")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_FORMATS: dict[str, str] = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
DEFAULT_RETENTION_DAYS = 7
SAFE_UPLOAD_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|webp)$")
METRICS_ISOLATION_NOTE = "人工改判仅记入独立审计表，不覆盖机器原始结论，不计入机器评测指标"

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "pass_standard": {
        "preset_id": "pass_standard",
        "title": "标准通过示例（150mm 完整单标签 · 预期 pass）",
        "description": "外包装完整单标签 + 关联证明（B001@3.0，预期通过）",
        "o2_unit_id": "ua9df5148546838d9e1ba5e1f51fd00de",
        "form": {
            "rule_id": "B001",
            "rule_version": "3.0",
            "market": "Q",
            "category": "桌面灯",
            "power_mode": "可充电",
            "declared_model": "EDU-753",
            "package_longest_edge_mm": 150,
            "review_date": "2029-07-12",
        },
    },
    "hangtag_90mm_v30_pass": {
        "preset_id": "hangtag_90mm_v30_pass",
        "title": "90mm 附签灰度示例（v3.0 通过 / 切 v3.1 驳回）",
        "description": "90mm 固定附签商品：v3.0 (<100mm) 通过，切换 v3.1 (<80mm) 即驳回",
        "o2_unit_id": "u463143f504a9b3bb8fb5fb712fd216b5",
        "form": {
            "rule_id": "B001",
            "rule_version": "3.0",
            "market": "Q",
            "category": "桌面灯",
            "power_mode": "可充电",
            "declared_model": "EDU-753",
            "package_longest_edge_mm": 90,
            "review_date": "2029-07-12",
        },
    },
}
DEMO_ROLE_MAP = {"package": ("package_photos", "tag_photos"), "certificate": ("certificate_pages",)}


_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
)


def _find_cjk_font_path() -> str | None:
    for candidate in _CJK_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def _load_demo_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    font_path = _find_cjk_font_path()
    if font_path is not None:
        return ImageFont.truetype(font_path, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_fallback_demo_png(preset_id: str, role: str) -> bytes:
    """当本地未放置 O2 数据集时，生成高对比大字号占位 PNG（供无数据集环境直接跑通 OCR + 规则引擎）。"""
    img = Image.new("RGB", (960, 640), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)
    font_title = _load_demo_font(26)
    font_body = _load_demo_font(28)
    font_sub = _load_demo_font(22)

    draw.rectangle([28, 28, 932, 612], outline=(140, 155, 180), width=3)
    if role == "package":
        if preset_id == "hangtag_90mm_v30_pass":
            # 保持底色为 (244, 246, 250)，使右侧白色附签框成为独立标签并可检测间隙连接线
            draw.rectangle([64, 130, 310, 500], fill=(235, 240, 248), outline=(71, 85, 105), width=3)
            draw.text((132, 275), "外包装", fill=(15, 23, 42), font=font_body)
            draw.text((140, 330), "90mm", fill=(71, 85, 105), font=font_sub)

            draw.line([310, 315, 420, 315], fill=(30, 64, 175), width=6)

            draw.rectangle([420, 150, 900, 480], fill=(255, 255, 255), outline=(30, 64, 175), width=3)
            draw.text((456, 200), "固定附签示例", fill=(30, 64, 175), font=font_title)
            draw.text((456, 275), "型号：EDU-753", fill=(15, 23, 42), font=font_body)
            draw.text((456, 345), "材料编号：QLAB-753826", fill=(15, 23, 42), font=font_body)
        else:
            draw.rectangle([64, 110, 896, 530], fill=(255, 255, 255), outline=(140, 155, 180), width=3)
            draw.text((120, 185), "包装标签示例（150mm）", fill=(30, 64, 175), font=font_title)
            draw.text((120, 285), "型号：EDU-753", fill=(15, 23, 42), font=font_body)
            draw.text((120, 365), "材料编号：QLAB-753826", fill=(15, 23, 42), font=font_body)
    else:
        draw.rectangle([64, 100, 896, 540], fill=(255, 255, 255), outline=(140, 155, 180), width=3)
        draw.text((120, 150), "证明文件示例", fill=(30, 64, 175), font=font_title)
        draw.text((120, 230), "材料编号：QLAB-753826", fill=(15, 23, 42), font=font_body)
        draw.text((120, 300), "覆盖型号：EDU-753", fill=(15, 23, 42), font=font_body)
        draw.text((120, 370), "有效起始日：2029-01-01", fill=(15, 23, 42), font=font_body)
        draw.text((120, 440), "有效截止日：2029-07-12", fill=(15, 23, 42), font=font_body)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _resolve_o2_demo_path(o2_dev_dir: Path, unit_id: str, role: str) -> Path | None:
    inputs_jsonl = o2_dev_dir / "inputs" / "audit_inputs.jsonl"
    if not inputs_jsonl.is_file():
        return None
    allowed_roles = DEMO_ROLE_MAP[role]
    for raw in inputs_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("audit_unit_id") != unit_id:
            continue
        for mat in row.get("materials", []):
            if mat.get("role") in allowed_roles:
                target = o2_dev_dir / "inputs" / mat["relative_path"]
                if target.is_file():
                    return target
    return None


def resolve_default_upload_dir() -> Path:
    env_val = os.environ.get("AUDIT_UPLOAD_DIR", "").strip()
    return Path(env_val) if env_val else DEFAULT_UPLOAD_DIR


def resolve_default_o2_dev_dir() -> Path:
    env_val = os.environ.get("AUDIT_DATASET_ROOT", "").strip()
    if env_val:
        return Path(env_val) / "03_公开开发集"
    return DEFAULT_O2_DEV_DIR


def compute_rules_sha256(rules_path: Path) -> str:
    return hashlib.sha256(rules_path.read_bytes()).hexdigest()


def validate_upload_bytes(data: bytes, role: str) -> str:
    """校验上传字节流的真实图片格式与大小上限，返回标准化格式名（如 PNG/JPEG/WEBP）。"""
    if not data:
        raise HTTPException(status_code=400, detail=f"{role} 文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{role} 文件超过大小上限（最大 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail=f"{role} 仅支持 PNG/JPEG/WEBP 格式（检测到: {img_format or 'unknown'}）",
                )
            img.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{role} 不是有效的图片文件") from exc
    return img_format


def save_validated_upload(
    data: bytes,
    img_format: str,
    upload_dir: Path,
    role: str,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> tuple[dict[str, Any], Path]:
    """将已验真的图片字节流以随机 UUID 文件名落盘。"""
    upload_dir.mkdir(parents=True, exist_ok=True)
    ext = ALLOWED_IMAGE_FORMATS[img_format]
    file_uuid = uuid.uuid4().hex
    filename = f"{file_uuid}{ext}"
    abs_path = upload_dir / filename
    abs_path.write_bytes(data)

    expires_at = (
        dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=retention_days)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")
    sha256_hex = hashlib.sha256(data).hexdigest()

    meta = {
        "material_id": f"m_{file_uuid[:12]}",
        "role": role,
        "filename": filename,
        "url": f"/api/uploads/{filename}",
        "sha256": sha256_hex,
        "size_bytes": len(data),
        "format": img_format,
        "retention_expires_at": expires_at,
    }
    return meta, abs_path


def validate_and_save_upload(
    data: bytes,
    upload_dir: Path,
    role: str,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> tuple[dict[str, Any], Path]:
    """校验上传字节流的真实图片格式与大小上限，以 UUID 安全落盘。"""
    img_format = validate_upload_bytes(data, role=role)
    return save_validated_upload(data, img_format, upload_dir, role=role, retention_days=retention_days)


def cleanup_expired_uploads(
    upload_dir: Path,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    now_ts: float | None = None,
) -> int:
    """清理超过保留期限的 UUID 上传图片，返回删除文件数。"""
    if not upload_dir.exists():
        return 0
    cutoff = (time.time() if now_ts is None else now_ts) - (retention_days * 86400.0)
    removed = 0
    for entry in upload_dir.iterdir():
        if not entry.is_file() or not SAFE_UPLOAD_FILENAME_RE.match(entry.name):
            continue
        if entry.stat().st_mtime < cutoff:
            entry.unlink()
            removed += 1
    return removed


class OverrideRequest(BaseModel):
    override_label: Literal["pass", "reject", "ambiguous"]
    operator: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(..., min_length=1, max_length=500)


ScanFn = Callable[[Path, str, str, int], MaterialScan]


def create_app(
    db_path: Path | None = None,
    upload_dir: Path | None = None,
    rules_path: Path = DEFAULT_RULES_PATH,
    scan_fn: ScanFn | None = None,
    web_dir: Path | None = None,
    o2_dev_dir: Path | None = None,
) -> FastAPI:
    """构建 FastAPI 应用（支持测试注入临时 SQLite、上传目录、前端目录与轻量 mock OCR 扫描器）。"""
    effective_db_path = db_path if db_path is not None else resolve_default_db_path()
    effective_upload_dir = Path(upload_dir) if upload_dir is not None else resolve_default_upload_dir()
    effective_rules_path = Path(rules_path)
    effective_scan_fn: ScanFn = scan_fn or scan_material_image
    effective_web_dir = Path(web_dir) if web_dir is not None else DEFAULT_WEB_DIR
    effective_o2_dev_dir = Path(o2_dev_dir) if o2_dev_dir is not None else resolve_default_o2_dev_dir()

    audit_db = AuditDB(effective_db_path)
    effective_upload_dir.mkdir(parents=True, exist_ok=True)
    cleanup_expired_uploads(effective_upload_dir, DEFAULT_RETENTION_DAYS)

    app = FastAPI(
        title="包装标签一致性预审助手 API",
        version="1.0.0",
        description="辅助人工预审（不构成合规判定）；默认仅绑定 127.0.0.1 本机使用。",
    )

    if effective_web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(effective_web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = effective_web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="前端页面尚未构建")
        return FileResponse(index_path)

    @app.get("/api/demo-samples")
    def list_demo_samples() -> dict[str, Any]:
        has_local = all(
            _resolve_o2_demo_path(effective_o2_dev_dir, p["o2_unit_id"], r) is not None
            for p in DEMO_PRESETS.values()
            for r in DEMO_ROLE_MAP
        )
        presets = [
            {
                "preset_id": pid,
                "title": p["title"],
                "description": p["description"],
                "form": p["form"],
                "package_image_url": f"/api/demo-samples/{pid}/image/package",
                "certificate_image_url": f"/api/demo-samples/{pid}/image/certificate",
            }
            for pid, p in DEMO_PRESETS.items()
        ]
        return {
            "source": "local_o2_public" if has_local else "synthetic_fallback",
            "presets": presets,
        }

    @app.get("/api/demo-samples/{preset_id}/image/{role}")
    def get_demo_sample_image(preset_id: str, role: str) -> Response:
        if preset_id not in DEMO_PRESETS or role not in DEMO_ROLE_MAP:
            raise HTTPException(status_code=404, detail="示例或图片角色不存在")
        local_path = _resolve_o2_demo_path(
            effective_o2_dev_dir, DEMO_PRESETS[preset_id]["o2_unit_id"], role
        )
        if local_path is not None:
            return Response(content=local_path.read_bytes(), media_type="image/png")
        return Response(content=_render_fallback_demo_png(preset_id, role), media_type="image/png")

    def _load_rules_snapshot() -> tuple[dict[str, Any], str]:
        cfg = load_rules_config(effective_rules_path)
        sha = compute_rules_sha256(effective_rules_path)
        return cfg, sha

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cfg, rules_sha = _load_rules_snapshot()
        return {
            "status": "ok",
            "bind_policy": "localhost_only_127.0.0.1",
            "allowed_rule_keys": sorted(cfg["rules"].keys()),
            "rules_sha256": rules_sha,
            "upload_limits": {
                "max_bytes": MAX_UPLOAD_BYTES,
                "max_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                "allowed_formats": sorted(ALLOWED_IMAGE_FORMATS.keys()),
                "retention_days": DEFAULT_RETENTION_DAYS,
            },
        }

    @app.get("/api/rules")
    def get_rules() -> dict[str, Any]:
        cfg, rules_sha = _load_rules_snapshot()
        b001_diff = None
        if "B001@3.0" in cfg["rules"] and "B001@3.1" in cfg["rules"]:
            b001_diff = diff_rule_versions(cfg, "B001@3.0", "B001@3.1")
        return {
            "rules_sha256": rules_sha,
            "rules": cfg["rules"],
            "input_contract": cfg.get("input_contract", {}),
            "b001_diff": b001_diff,
        }

    @app.post("/api/audit")
    async def run_audit(
        package_image: UploadFile = File(...),
        certificate_image: UploadFile | None = File(None),
        rule_id: str = Form("B001"),
        rule_version: str = Form("3.0"),
        market: str = Form("Q"),
        category: str = Form("桌面灯"),
        power_mode: str = Form("可充电"),
        declared_model: str = Form(...),
        package_longest_edge_mm: float = Form(...),
        review_date: str = Form(...),
    ) -> dict[str, Any]:
        cfg, rules_sha = _load_rules_snapshot()
        clean_rule_id = rule_id.strip()
        clean_version = rule_version.strip()
        rule_key = f"{clean_rule_id}@{clean_version}"

        # 服务端白名单校验：拒绝未知规则版本
        if rule_key not in cfg["rules"]:
            allowed = sorted(cfg["rules"].keys())
            raise HTTPException(
                status_code=422,
                detail=f"不支持的规则或版本 {rule_key}；服务端白名单仅允许：{allowed}",
            )

        clean_model = declared_model.strip()
        if not clean_model:
            raise HTTPException(status_code=422, detail="declared_model 不能为空白")

        if parse_iso_date(review_date) is None:
            raise HTTPException(status_code=422, detail="review_date 必须为合法 YYYY-MM-DD 公历日期")

        if not math.isfinite(package_longest_edge_mm) or package_longest_edge_mm <= 0:
            raise HTTPException(status_code=422, detail="package_longest_edge_mm 必须为大于 0 的有限数值")

        # 先验真全部上传文件，再统一落盘，避免任一文件失败留下孤儿文件
        pkg_bytes = await package_image.read()
        pkg_fmt = validate_upload_bytes(pkg_bytes, role="package_photos")

        cert_bytes: bytes | None = None
        cert_fmt: str | None = None
        if certificate_image is not None and (certificate_image.filename or ""):
            cert_bytes = await certificate_image.read()
            cert_fmt = validate_upload_bytes(cert_bytes, role="certificate_pages")

        uploaded_files: list[dict[str, Any]] = []
        saved_targets: list[tuple[dict[str, Any], Path]] = []
        try:
            pkg_meta, pkg_path = save_validated_upload(
                pkg_bytes, pkg_fmt, effective_upload_dir, role="package_photos"
            )
            uploaded_files.append(pkg_meta)
            saved_targets.append((pkg_meta, pkg_path))

            if cert_bytes is not None and cert_fmt is not None:
                cert_meta, cert_path = save_validated_upload(
                    cert_bytes, cert_fmt, effective_upload_dir, role="certificate_pages"
                )
                uploaded_files.append(cert_meta)
                saved_targets.append((cert_meta, cert_path))
        except Exception:
            for _, p in saved_targets:
                p.unlink(missing_ok=True)
            raise

        t0 = time.perf_counter()
        scans: list[MaterialScan] = [
            effective_scan_fn(path, meta["material_id"], meta["role"], 1)
            for meta, path in saved_targets
        ]
        form_meta = {
            "market": market.strip(),
            "category": category.strip(),
            "power_mode": power_mode.strip(),
            "declared_model": clean_model,
            "package_longest_edge_mm": float(package_longest_edge_mm),
            "review_date": review_date.strip(),
            "rule_version": clean_version,
        }
        verdict = audit_b001(form_meta, scans, cfg["rules"][rule_key])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pkg_scan = scans[0]
        saved = audit_db.save_audit_run(
            rule_id=clean_rule_id,
            rule_version=clean_version,
            rules_sha256=rules_sha,
            form_meta=form_meta,
            uploaded_files=uploaded_files,
            is_hang_tag=pkg_scan.is_hang_tag_layout,
            has_tag_connector=pkg_scan.has_tag_connector,
            verdict=verdict,
            latency_ms=latency_ms,
        )
        return saved

    @app.get("/api/uploads/{filename}")
    def get_uploaded_image(filename: str) -> FileResponse:
        if not SAFE_UPLOAD_FILENAME_RE.match(filename):
            raise HTTPException(status_code=400, detail="非法文件名")
        target = effective_upload_dir / filename
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在或已过期清理")
        return FileResponse(target)

    @app.get("/api/audits")
    def list_audits(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        items = audit_db.list_audit_runs(limit=limit, offset=offset)
        return {"items": items, "count": len(items)}

    @app.get("/api/audits/{run_id}")
    def get_audit(run_id: str) -> dict[str, Any]:
        record = audit_db.get_audit_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"未找到审核记录 {run_id}")
        return record

    @app.post("/api/audits/{run_id}/override", status_code=201)
    def create_override(run_id: str, payload: OverrideRequest) -> dict[str, Any]:
        operator = payload.operator.strip()
        reason = payload.reason.strip()
        if not operator or not reason:
            raise HTTPException(status_code=422, detail="operator 与 reason 不能为空白")
        try:
            ov = audit_db.append_override(
                run_id=run_id,
                override_label=payload.override_label,
                operator=operator,
                reason=reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"未找到审核记录 {run_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {**ov, "metrics_isolation_note": METRICS_ISOLATION_NOTE}

    @app.get("/api/preview/threshold")
    def preview_threshold(
        threshold_mm: float = Query(80.0, ge=40.0, le=200.0),
        baseline_threshold_mm: float = Query(100.0, ge=40.0, le=200.0),
    ) -> dict[str, Any]:
        return audit_db.preview_threshold_impact(
            threshold_mm=threshold_mm,
            baseline_threshold_mm=baseline_threshold_mm,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
