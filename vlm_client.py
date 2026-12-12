"""可选多模态 VLM 适配层（OpenAI 兼容接口，默认零费用离线降级）。

使用方式：
- 未在 .env 配置 OPENAI_API_KEY 时，`is_configured()` 返回 False，调用 `audit_with_vlm()` 返回结构化跳过结果，
  不发任何网络请求、零费用。
- 后续在 .env 填入 OPENAI_BASE_URL / OPENAI_API_KEY / VLM_MODEL 后，即可一键补跑真实在线 VLM 基线对比。
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_sec: float = 45.0

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "VLMConfig":
        file_env: dict[str, str] = {}
        if env_path and env_path.exists():
            for raw in env_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                file_env[k.strip()] = v.strip().strip('"').strip("'")

        def _get(key: str, default: str = "") -> str:
            return os.environ.get(key) or file_env.get(key, default)

        return cls(
            base_url=_get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            api_key=_get("OPENAI_API_KEY", ""),
            model=_get("VLM_MODEL", "gpt-4o-mini"),
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your_"))


class VLMClient:
    """OpenAI Chat Completions 兼容多模态客户端。"""

    def __init__(self, config: VLMConfig | None = None) -> None:
        self.config = config or VLMConfig.from_env(Path(".env"))

    def status(self) -> dict[str, Any]:
        return {
            "configured": self.config.is_configured(),
            "base_url": self.config.base_url,
            "model": self.config.model,
            "mode": "online_vlm" if self.config.is_configured() else "offline_stub_no_api_key",
        }

    def audit_unit(
        self,
        rule_text: str,
        form_meta: dict[str, Any],
        image_paths: list[Path],
    ) -> dict[str, Any]:
        if not self.config.is_configured():
            return {
                "skipped": True,
                "reason": "OPENAI_API_KEY 未配置，当前处于零费用离线模式；填入 .env Key 后即可补跑在线 VLM 对比。",
                "label": None,
                "applicability": None,
            }

        import httpx

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "你是商品包装标签预审助手。请严格依据下方规则与申报表单，结合图片输出 JSON："
                    '{"applicability":"applicable|not_applicable|unknown","label":"pass|reject|ambiguous","reason":"..."}。\n'
                    f"规则：{rule_text}\n申报表单：{json.dumps(form_meta, ensure_ascii=False)}"
                ),
            }
        ]
        for img_path in image_paths:
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.config.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        with httpx.Client(timeout=self.config.timeout_sec) as client:
            resp = client.post(f"{self.config.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        parsed = json.loads(raw_text)
        return {
            "skipped": False,
            "label": parsed.get("label"),
            "applicability": parsed.get("applicability"),
            "reason": parsed.get("reason", ""),
            "usage": data.get("usage", {}),
        }
