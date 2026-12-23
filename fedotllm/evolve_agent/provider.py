"""Flexible OpenRouter client with tool calling, reasoning preservation, and retries."""
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

from .dev_suite import TABARENA_DENYLIST

_FORBIDDEN_SUBSTRINGS = (
    "sealed_mvp_1h",
    "runs/tabarena",
    "tabarena-lite",
    "tabarena_lite",
    "20261217-tabarena",
    "beyondarena",
)

_TABARENA_WORD_RE = re.compile(r"\btabarena\b", re.IGNORECASE)
_SPECIFIC_DENY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", re.IGNORECASE))
    for name in sorted(TABARENA_DENYLIST)
    if len(name) >= 12 or (("_" in name or "-" in name) and len(name) >= 10)
)


def scan_messages_for_leakage(messages: list[dict[str, Any]]) -> None:
    """Block outgoing LLM requests that reference held-out benchmark names or paths."""
    chunks: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        for call in msg.get("tool_calls") or []:
            if isinstance(call, dict):
                fn = call.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    chunks.append(args)
    if not chunks:
        return
    blob = "\n".join(chunks)
    low = blob.lower()
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in low:
            raise ValueError(
                f"Prompt leakage guard blocked outgoing LLM request: matched {token!r}"
            )
    if _TABARENA_WORD_RE.search(blob):
        raise ValueError(
            "Prompt leakage guard blocked outgoing LLM request: matched 'tabarena'"
        )
    for name, pattern in _SPECIFIC_DENY_PATTERNS:
        if pattern.search(blob):
            raise ValueError(
                f"Prompt leakage guard blocked outgoing LLM request: matched dataset {name!r}"
            )


class OpenRouterClient:
    """OpenAI-compatible chat completions client over OpenRouter."""

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "z-ai/glm-5.3-flash",
        provider: str | None = None,
        reasoning_effort: str = "medium",
        max_tokens: int = 16000,
        temperature: float | None = None,
        timeout: int = 180,
        trace_dir: Path | None = None,
        leakage_guard: bool = True,
    ):
        if not api_key:
            raise ValueError("OpenRouter API key is required")
        if reasoning_effort not in ("low", "medium", "high"):
            raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort!r}")
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        self.max_tokens = int(max_tokens)
        self.temperature = temperature
        self.timeout = int(timeout)
        self.leakage_guard = bool(leakage_guard)
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._step = 0
        self.total_cost = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._ignored_providers: list[str] = []

    @staticmethod
    def _extract_upstream_block_provider(details: str) -> str | None:
        """Return upstream provider name if HTTP 403 is a provider content-filter block."""
        low = (details or "").lower()
        is_upstream_block = (
            "data_inspection_failed" in low
            or "upstream error from" in low
            or "inappropriate content" in low
            or "content_filter" in low
        )
        if not is_upstream_block:
            return None
        try:
            parsed = json.loads(details)
            err_obj = parsed.get("error") if isinstance(parsed, dict) else None
            meta = err_obj.get("metadata") if isinstance(err_obj, dict) else None
            if isinstance(meta, dict) and isinstance(meta.get("provider_name"), str) and meta["provider_name"].strip():
                return meta["provider_name"].strip()
        except Exception:
            pass
        match = re.search(r"Upstream error from ([A-Za-z0-9 _.-]+?):", details)
        if match:
            return match.group(1).strip()
        return None

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ITMO-NSS-team/FEDOT",
            "X-Title": "FEDOT EvolveAgent",
        }
        transient_codes = {429, 500, 502, 503, 504}
        delays = (2.0, 5.0)
        max_upstream_failovers = 2
        failovers_used = 0
        transient_attempt = 0
        last_exc: Exception | None = None

        while True:
            req_body = dict(body)
            if not self.provider and self._ignored_providers:
                prov_cfg = dict(req_body.get("provider") or {})
                existing_ignore = list(prov_cfg.get("ignore") or [])
                for name in self._ignored_providers:
                    if name not in existing_ignore:
                        existing_ignore.append(name)
                prov_cfg["ignore"] = existing_ignore
                req_body["provider"] = prov_cfg
            payload = json.dumps(req_body).encode("utf-8")
            req = urllib.request.Request(self.URL, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as err:
                details = err.read(8000).decode("utf-8", errors="replace").replace(
                    self.api_key, "[redacted]"
                )
                last_exc = RuntimeError(f"OpenRouter HTTP {err.code}: {details}")
                if err.code == 403 and not self.provider and failovers_used < max_upstream_failovers:
                    blocked_provider = self._extract_upstream_block_provider(details)
                    if blocked_provider and blocked_provider not in self._ignored_providers:
                        self._ignored_providers.append(blocked_provider)
                        failovers_used += 1
                        time.sleep(1.0)
                        continue
                if err.code in transient_codes and transient_attempt < len(delays):
                    time.sleep(delays[transient_attempt])
                    transient_attempt += 1
                    continue
                raise last_exc from err
            except (urllib.error.URLError, TimeoutError) as err:
                last_exc = RuntimeError(f"OpenRouter network error: {err}")
                if transient_attempt < len(delays):
                    time.sleep(delays[transient_attempt])
                    transient_attempt += 1
                    continue
                raise last_exc from err

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> dict[str, Any]:
        self._step += 1
        effort = reasoning_effort or self.reasoning_effort
        if effort not in ("low", "medium", "high"):
            raise ValueError(f"Unsupported reasoning_effort: {effort!r}")

        provider_cfg: dict[str, Any] = {"data_collection": "deny"}
        if self.provider:
            provider_cfg["only"] = [self.provider]
            provider_cfg["allow_fallbacks"] = False

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "reasoning": {"effort": effort},
            "provider": provider_cfg,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice

        if self.leakage_guard:
            scan_messages_for_leakage(messages)

        started = time.monotonic()
        raw = self._post(body)
        elapsed = time.monotonic() - started

        choices = raw.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}

        cost = float(usage.get("cost") or 0.0)
        self.total_cost += cost
        self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.total_completion_tokens += int(usage.get("completion_tokens") or 0)

        if self.trace_dir is not None:
            receipt = {
                "step": self._step,
                "model": raw.get("model", self.model),
                "provider": raw.get("provider"),
                "reasoning_effort": effort,
                "seconds": round(elapsed, 3),
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "message": message,
            }
            (self.trace_dir / f"step-{self._step:04d}.json").write_text(
                json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
        }
        if message.get("tool_calls"):
            assistant_msg["tool_calls"] = message["tool_calls"]
        if message.get("reasoning_details") is not None:
            assistant_msg["reasoning_details"] = message["reasoning_details"]

        return {
            "finish_reason": choice.get("finish_reason"),
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or [],
            "message": assistant_msg,
            "usage": usage,
            "cost": cost,
            "seconds": round(elapsed, 3),
        }
