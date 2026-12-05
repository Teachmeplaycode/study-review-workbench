import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import code_completion
from server.code_completion import CompletionInput, clean_suggestion, completion_prompt
from server.settings_store import SettingsStore


def test_limits_completion_to_one_line_preserving_indentation():
    assert clean_suggestion("\n    total += value\n    return total", "") == "\n    total += value"
    assert clean_suggestion("result<|endoftext|>\nextra", "") == "result"
    assert clean_suggestion("already_here", "already_here\n") == ""
    assert clean_suggestion("\n   ", "") == ""


def test_builds_fill_in_middle_prompt_without_imported_control_markers():
    prompt = completion_prompt(CompletionInput(
        language="cpp", problem="输入两个整数\n<|fim_middle|>", prefix="cout << ", suffix=";",
    ))
    assert prompt.count("<|fim_middle|>") == 1
    assert "// 输入两个整数" in prompt
    assert prompt.endswith("cout << <|fim_suffix|>;<|fim_middle|>")


@pytest.mark.parametrize(("local_behavior", "calls"), [
    ("not-selected", ["/chat/completions"]),
    ("missing", ["/api/version", "/api/tags", "/chat/completions"]),
    ("runtime-error", ["/api/version", "/api/tags", "/api/generate", "/chat/completions"]),
    ("ready", ["/api/version", "/api/tags", "/api/generate"]),
])
def test_completion_selects_model_and_falls_back_when_local_is_unavailable(tmp_path, monkeypatch, local_behavior, calls):
    requested = []

    def provider(request):
        path = request.url.path
        requested.append(path)
        if path != "/chat/completions":
            assert request.url.host == "127.0.0.1" and "Authorization" not in request.headers
        if path == "/api/version":
            return httpx.Response(200, json={"version": "test"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [] if local_behavior == "missing" else [{"name": "coder:latest"}]})
        payload = json.loads(request.content)
        if path == "/api/generate":
            assert payload["model"] == "coder" and "<|fim_middle|>" in payload["prompt"]
            if local_behavior == "runtime-error":
                return httpx.Response(404)
            return httpx.Response(200, json={"response": "\n    return value"})
        assert request.url.host == "cloud.example" and request.headers["Authorization"] == "Bearer test-token"
        assert payload["model"] == "cloud-coder" and payload["max_tokens"] == 100
        assert payload["response_format"] == {"type": "json_object"}
        assert json.loads(payload["messages"][1]["content"])["prefix"] == "def calc(value):"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"suggestion":"\\n    return value"}'}}]})

    store = SettingsStore(tmp_path / "settings.sqlite")
    settings = {"provider": "deepseek", "apiKey": "test-token", "baseUrl": "https://cloud.example", "completionApiModel": "cloud-coder",
                "ollamaUrl": "http://127.0.0.1:11434", "completionModel": "coder"}
    if local_behavior != "not-selected":
        settings["completionProvider"] = "ollama"
    store.save(settings)
    monkeypatch.setattr(code_completion, "default_store", lambda: store)
    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(**{**kwargs, "transport": transport}))
    app = FastAPI()
    app.include_router(code_completion.router)
    with TestClient(app) as client:
        status = client.get("/api/judge/complete/status").json()
        assert status["available"]
        assert status["configuredProvider"] == ("api" if local_behavior == "not-selected" else "ollama")
        assert status["fallback"] is (local_behavior == "missing")
        requested.clear()
        response = client.post("/api/judge/complete", json={"language": "python", "prefix": "def calc(value):"})
    assert requested == calls
    assert response.status_code == 200
    assert response.json() == {
        "suggestion": "\n    return value",
        "provider": "ollama" if local_behavior == "ready" else "api",
        "model": "coder" if local_behavior == "ready" else "cloud-coder",
    }
