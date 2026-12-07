"""OpenAI / DashScope 兼容多模态大模型适配器（可选开启，离线默认零费用优雅降级）。"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx


class VLMClient:
    def __init__(self, model: str = "qwen-vl-max", timeout: float = 60.0):
        self.base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.model = model
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def review_unit(
        self,
        rule_text: str,
        task: dict[str, Any],
        image_paths: list[tuple[str, int, Path]],
    ) -> dict[str, Any]:
        """调用兼容 OpenAI Chat Completions 的 VLM 接口做端到端审核或低置信度兜底复核。"""
        if not self.is_configured:
            return {
                "ok": False,
                "error": "vlm_not_configured",
                "detail": "未配置 OPENAI_BASE_URL 或 OPENAI_API_KEY，当前处于本地离线模式",
            }

        prompt = (
            "你是商品合规审核助手。仅依据下面规则原文、商品申报元数据和图片做判断，严禁猜测被遮挡的内容。\n"
            "只输出合法 JSON 对象，字段：label (pass/reject/ambiguous), applicability (applicable/not_applicable/unknown), reason (中文简洁依据)。\n\n"
            f"【规则原文】\n{rule_text}\n\n"
            f"【申报元数据】\n{json.dumps({'rule_id': task['rule_id'], 'rule_version': task['rule_version'], 'review_date': task['review_date'], 'metadata': task['metadata']}, ensure_ascii=False)}"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for mid, page_idx, path in image_paths:
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "text", "text": f"材料 material_id={mid} page_index={page_idx}"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 512,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            raw_text = body["choices"][0]["message"]["content"].strip()
            # 提取 JSON 块
            start, end = raw_text.find("{"), raw_text.rfind("}")
            parsed = json.loads(raw_text[start : end + 1]) if start != -1 and end > start else {}
            usage = body.get("usage", {})
            return {
                "ok": True,
                "label": parsed.get("label"),
                "applicability": parsed.get("applicability"),
                "reason": parsed.get("reason", raw_text[:200]),
                "usage": usage,
                "raw": raw_text,
            }
        except Exception as exc:
            return {"ok": False, "error": "vlm_call_failed", "detail": str(exc)[:300]}
