"""Tests for LLM client abstraction."""

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.llm_client import (
    LLMConfig,
    LLMMessage,
    MockLLMClient,
    OpenAICompatibleClient,
    create_llm_client,
)


def test_mock_client_generate_and_log(tmp_path: Path) -> None:
    client = MockLLMClient(
        responses=["answer-1", "answer-2"],
        log_dir=tmp_path / "llm",
    )
    out = client.generate(
        [{"role": "user", "content": "hello"}],
        temperature=0.1,
        max_tokens=128,
        call_id="call-test-001",
    )
    assert out == "answer-1"

    request_file = tmp_path / "llm" / "call-test-001_request.json"
    response_file = tmp_path / "llm" / "call-test-001_response.json"
    jsonl_file = tmp_path / "llm" / "calls.jsonl"

    assert request_file.is_file()
    assert response_file.is_file()
    assert jsonl_file.is_file()

    request_data = json.loads(request_file.read_text(encoding="utf-8"))
    assert request_data["messages"][0]["content"] == "hello"

    response_data = json.loads(response_file.read_text(encoding="utf-8"))
    assert response_data["response"] == "answer-1"
    assert response_data["error"] is None


def test_mock_client_cycles_responses(tmp_path: Path) -> None:
    client = MockLLMClient(responses=["a", "b"], log_dir=tmp_path)
    assert client.generate([LLMMessage(role="user", content="1")]) == "a"
    assert client.generate([LLMMessage(role="user", content="2")]) == "b"
    assert client.generate([LLMMessage(role="user", content="3")]) == "b"


def test_create_llm_client_from_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(
        """
active: mock
log_dir: {log_dir}
profiles:
  mock:
    provider: mock
    model: test-mock
    responses:
      - yaml-mock-response
""".format(log_dir=tmp_path / "llm"),
        encoding="utf-8",
    )
    client = create_llm_client(config_path)
    assert isinstance(client, MockLLMClient)
    assert client.generate([{"role": "user", "content": "ping"}]) == "yaml-mock-response"


def test_llm_config_active_profile() -> None:
    config = LLMConfig.model_validate(
        {
            "active": "vllm_local",
            "profiles": {
                "default": {"provider": "mock", "responses": ["x"]},
                "vllm_local": {
                    "provider": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "model": "llama",
                },
            },
        }
    )
    profile = config.active_profile()
    assert profile.provider == "openai_compatible"
    assert profile.base_url == "http://localhost:8000/v1"


def test_openai_compatible_client_with_httpx(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("httpx")
    import httpx

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "remote-answer"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args) -> None:
            del args

        def post(self, url: str, headers: dict, json: dict) -> FakeResponse:
            assert url.endswith("/chat/completions")
            assert json["model"] == "test-model"
            assert headers["Authorization"] == "Bearer test-key"
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)

    client = OpenAICompatibleClient(
        base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        api_key="test-key",
        log_dir=tmp_path,
    )
    out = client.generate([{"role": "user", "content": "hi"}], call_id="remote-1")
    assert out == "remote-answer"
    assert (tmp_path / "remote-1_response.json").is_file()


def test_openai_compatible_requires_httpx(monkeypatch, tmp_path: Path) -> None:
    client = OpenAICompatibleClient(
        base_url="http://127.0.0.1:8000/v1",
        model="test-model",
        log_dir=tmp_path,
    )
    monkeypatch.setitem(__import__("sys").modules, "httpx", None)
    with pytest.raises(ImportError, match="httpx"):
        client.generate([{"role": "user", "content": "hi"}])


def test_project_llm_yaml_loads() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "llm.yaml"
    config = LLMConfig.from_yaml(config_path)
    assert config.active == "default"
    assert "mock" in config.profiles
    assert config.profiles["vllm_local"].base_url == "http://localhost:8000/v1"
