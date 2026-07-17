"""Provider-agnostic LLM client with prompt/response logging."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field, field_validator

from bilevel_sci_agent.core.schema import _utc_now


class LLMMessage(BaseModel):
    """One chat message."""

    role: str
    content: str


class LLMCallRecord(BaseModel):
    """Persisted request/response pair for one generate() call."""

    call_id: str
    provider: str
    model: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    messages: list[LLMMessage]
    temperature: float
    max_tokens: int
    response: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMProfileConfig(BaseModel):
    """Configuration for a single LLM backend profile."""

    provider: str = Field(description="openai_compatible | mock")
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable name holding the API key.",
    )
    timeout_seconds: float = Field(default=120.0, gt=0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)
    log_dir: Path | None = None
    responses: list[str] = Field(
        default_factory=list,
        description="Canned responses for mock provider.",
    )
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("log_dir", mode="before")
    @classmethod
    def _resolve_log_dir(cls, value: Path | str | None) -> Path | None:
        if value is None:
            return None
        return Path(value).resolve()

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


class LLMConfig(BaseModel):
    """Top-level LLM configuration loaded from YAML."""

    active: str = "default"
    log_dir: Path | None = None
    profiles: dict[str, LLMProfileConfig]

    @field_validator("log_dir", mode="before")
    @classmethod
    def _resolve_log_dir(cls, value: Path | str | None) -> Path | None:
        if value is None:
            return None
        return Path(value).resolve()

    def active_profile(self) -> LLMProfileConfig:
        if self.active not in self.profiles:
            raise KeyError(f"Unknown LLM profile: {self.active}")
        profile = self.profiles[self.active].model_copy(deep=True)
        if profile.log_dir is None:
            profile.log_dir = self.log_dir
        return profile

    @classmethod
    def from_yaml(cls, path: Path | str) -> LLMConfig:
        config_path = Path(path).resolve()
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid LLM config: {config_path}")
        return cls.model_validate(raw)


class LLMClient(ABC):
    """Abstract LLM client; subclasses implement provider-specific calls."""

    provider_name: str = "base"

    def __init__(
        self,
        *,
        model: str | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        self.model = model
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None

    def generate(
        self,
        messages: list[LLMMessage | dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> str:
        """Generate a completion and persist prompt/response to disk."""
        normalized = self._normalize_messages(messages)
        call_id = kwargs.pop("call_id", None) or _new_call_id()
        record = LLMCallRecord(
            call_id=call_id,
            provider=self.provider_name,
            model=self.model,
            messages=normalized,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=dict(kwargs),
        )
        self._write_request_snapshot(record)
        try:
            response = self._generate_impl(
                normalized,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            record.response = response
            self._persist_record(record)
            return response
        except Exception as exc:
            record.error = str(exc)
            self._persist_record(record)
            raise

    @abstractmethod
    def _generate_impl(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Provider-specific generation logic."""

    @staticmethod
    def _normalize_messages(
        messages: list[LLMMessage | dict[str, str]],
    ) -> list[LLMMessage]:
        normalized: list[LLMMessage] = []
        for message in messages:
            if isinstance(message, LLMMessage):
                normalized.append(message)
            else:
                normalized.append(LLMMessage.model_validate(message))
        return normalized

    def _write_request_snapshot(self, record: LLMCallRecord) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        request_path = self.log_dir / f"{record.call_id}_request.json"
        request_path.write_text(
            json.dumps(
                {
                    "call_id": record.call_id,
                    "provider": record.provider,
                    "model": record.model,
                    "timestamp": record.timestamp.isoformat(),
                    "messages": [m.model_dump() for m in record.messages],
                    "temperature": record.temperature,
                    "max_tokens": record.max_tokens,
                    "metadata": record.metadata,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _persist_record(self, record: LLMCallRecord) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        response_path = self.log_dir / f"{record.call_id}_response.json"
        response_path.write_text(
            json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        jsonl_path = self.log_dir / "calls.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )


class OpenAICompatibleClient(LLMClient):
    """Client for any OpenAI-compatible chat completions endpoint."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        extra_headers: dict[str, str] | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        super().__init__(model=model, log_dir=log_dir)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extra_headers = extra_headers or {}

    def _generate_impl(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "OpenAICompatibleClient requires httpx. "
                'Install with: pip install "bilevel-sci-agent[llm]"'
            ) from exc

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected chat completions response: {data}") from exc


class MockLLMClient(LLMClient):
    """Deterministic client for unit tests and offline development."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        responses: list[str] | None = None,
        model: str = "mock-model",
        log_dir: Path | str | None = None,
    ) -> None:
        super().__init__(model=model, log_dir=log_dir)
        self._responses = list(responses or ["mock-response"])
        self._call_index = 0

    def _generate_impl(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        del messages, temperature, max_tokens, kwargs
        response = self._responses[min(self._call_index, len(self._responses) - 1)]
        self._call_index += 1
        return response


def create_llm_client(
    config: LLMConfig | LLMProfileConfig | Path | str,
    *,
    log_dir: Path | str | None = None,
) -> LLMClient:
    """Build an LLM client from config object or YAML path."""
    if isinstance(config, (Path, str)):
        config = LLMConfig.from_yaml(config)
    if isinstance(config, LLMConfig):
        profile = config.active_profile()
    else:
        profile = config

    effective_log_dir = log_dir or profile.log_dir

    if profile.provider == "mock":
        return MockLLMClient(
            responses=profile.responses,
            model=profile.model or "mock-model",
            log_dir=effective_log_dir,
        )
    if profile.provider == "openai_compatible":
        if not profile.base_url:
            raise ValueError("openai_compatible profile requires base_url")
        if not profile.model:
            raise ValueError("openai_compatible profile requires model")
        return OpenAICompatibleClient(
            base_url=profile.base_url,
            model=profile.model,
            api_key=profile.resolve_api_key(),
            timeout_seconds=profile.timeout_seconds,
            extra_headers=profile.extra_headers,
            log_dir=effective_log_dir,
        )
    raise ValueError(f"Unsupported LLM provider: {profile.provider}")


def _new_call_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"llm_{ts}_{uuid4().hex[:8]}"
