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
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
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
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_FORMATS: dict[str, str] = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
DEFAULT_RETENTION_DAYS = 7
SAFE_UPLOAD_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|webp)$")
METRICS_ISOLATION_NOTE = "人工改判仅记入独立审计表，不覆盖机器原始结论，不计入机器评测指标"


def resolve_default_upload_dir() -> Path:
    env_val = os.environ.get("AUDIT_UPLOAD_DIR", "").strip()
    return Path(env_val) if env_val else DEFAULT_UPLOAD_DIR


def compute_rules_sha256(rules_path: Path) -> str:
    return hashlib.sha256(rules_path.read_bytes()).hexdigest()


def validate_and_save_upload(
    data: bytes,
    upload_dir: Path,
    role: str,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> tuple[dict[str, Any], Path]:
    """校验上传字节流的真实图片格式与大小上限，以 UUID 安全落盘。"""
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
) -> FastAPI:
    """构建 FastAPI 应用（支持测试注入临时 SQLite、上传目录与轻量 mock OCR 扫描器）。"""
    effective_db_path = db_path if db_path is not None else resolve_default_db_path()
    effective_upload_dir = Path(upload_dir) if upload_dir is not None else resolve_default_upload_dir()
    effective_rules_path = Path(rules_path)
    effective_scan_fn: ScanFn = scan_fn or scan_material_image

    audit_db = AuditDB(effective_db_path)
    effective_upload_dir.mkdir(parents=True, exist_ok=True)
    cleanup_expired_uploads(effective_upload_dir, DEFAULT_RETENTION_DAYS)

    app = FastAPI(
        title="包装标签一致性预审助手 API",
        version="0.4.0",
        description="辅助人工预审（不构成合规判定）；默认仅绑定 127.0.0.1 本机使用。",
    )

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

        if parse_iso_date(review_date) is None:
            raise HTTPException(status_code=422, detail="review_date 必须为合法 YYYY-MM-DD 公历日期")

        if package_longest_edge_mm <= 0:
            raise HTTPException(status_code=422, detail="package_longest_edge_mm 必须大于 0")

        pkg_bytes = await package_image.read()
        pkg_meta, pkg_path = validate_and_save_upload(
            pkg_bytes, effective_upload_dir, role="package_photos"
        )
        uploaded_files = [pkg_meta]
        saved_targets: list[tuple[dict[str, Any], Path]] = [(pkg_meta, pkg_path)]

        if certificate_image is not None and (certificate_image.filename or ""):
            cert_bytes = await certificate_image.read()
            if cert_bytes:
                cert_meta, cert_path = validate_and_save_upload(
                    cert_bytes, effective_upload_dir, role="certificate_pages"
                )
                uploaded_files.append(cert_meta)
                saved_targets.append((cert_meta, cert_path))

        t0 = time.perf_counter()
        scans: list[MaterialScan] = [
            effective_scan_fn(path, meta["material_id"], meta["role"], 1)
            for meta, path in saved_targets
        ]
        form_meta = {
            "market": market.strip(),
            "category": category.strip(),
            "power_mode": power_mode.strip(),
            "declared_model": declared_model.strip(),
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
