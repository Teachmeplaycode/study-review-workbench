import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import answer_assist
from server.answer_assist import AssistInput, build_messages, clean_output, router
from server.settings_store import SettingsStore


@pytest.mark.parametrize(("kind", "focus"), [
    ("translation", "时态"),
    ("writing", "提纲"),
    ("reading", "相关段落"),
])
def test_open_language_hints_use_the_right_context_without_sending_the_answer(kind, focus):
    passage = "The train had already left by the time she arrived."
    data = AssistInput(mode="hint", type=kind, stem="题面", passage=passage, reference="Private example answer.",
                       userAnswer="草稿", level=2)
    messages, _ = build_messages(data)
    assert focus in messages[0]["content"] and "不要输出完整答案" in messages[0]["content"]
    expected = {"题目": "题面", "学生当前作答": "草稿", "提示等级": 2}
    if kind == "reading":
        expected["阅读原文"] = passage
    assert json.loads(messages[1]["content"]) == expected


def test_language_hints_suppress_known_answers_and_explicit_solutions():
    translation = AssistInput(mode="hint", type="translation", stem="翻译：会议结束了。", reference="The meeting ended.")
    assert clean_output("参考译文：The meeting came to an end.", translation) == ""
    assert "The meeting ended" not in clean_output("先检查 The meeting ended 里的动词时态。", translation)
    assert clean_output("先判断动作发生的时间。", translation) == "先判断动作发生的时间。"


def test_writing_completion_is_a_bounded_fragment_and_suppresses_reference():
    writing = AssistInput(mode="complete", type="writing", stem="Write about cooperation.",
                          userAnswer="We can work together", reference="Sharing resources makes teams stronger.")
    assert clean_output("We can work together in the following situation even when problems arise", writing) == "in the following situation even"
    assert clean_output("Sharing resources makes teams stronger.", writing) == ""


def test_reading_hint_uses_the_configured_local_model(tmp_path, monkeypatch):
    passage = "The train had already left by the time she arrived."
    def ollama(request):
        payload = json.loads(request.content)
        assert request.url.path == "/api/chat" and payload["model"] == "qwen-test"
        assert "Authorization" not in request.headers
        assert json.loads(payload["messages"][1]["content"])["阅读原文"] == passage
        assert "The train left first." not in payload["messages"][1]["content"]
        return httpx.Response(200, json={"message": {"content": "留意第二个动作前面的时间表达。"}})

    make_client = httpx.AsyncClient
    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"assistProvider": "ollama", "assistModel": "qwen-test", "apiKey": ""})
    monkeypatch.setattr(answer_assist, "default_store", lambda: store)
    monkeypatch.setattr(answer_assist.httpx, "AsyncClient", lambda **kwargs: make_client(transport=httpx.MockTransport(ollama), **kwargs))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/assist/hint", json={
            "mode": "hint", "type": "reading", "stem": "Which action happened first?", "passage": passage,
            "reference": "The train left first.", "level": 2,
        })
    assert response.status_code == 200
    assert response.json() == {"mode": "hint", "level": 2, "text": "留意第二个动作前面的时间表达。",
                               "provider": "ollama", "model": "qwen-test"}


def test_default_assist_uses_configured_cloud_model_without_ollama(tmp_path, monkeypatch):
    calls = []

    def provider(request):
        calls.append(request.url.path)
        assert request.url == "https://cloud.example/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-token"
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-flash" and payload["max_tokens"] == 120
        assert payload["thinking"] == {"type": "disabled"}
        return httpx.Response(200, json={"choices": [{"message": {"content": "留意取值范围。"}}]})

    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"provider": "deepseek", "apiKey": "test-token", "baseUrl": "https://cloud.example/v1",
                "model": "deepseek-flash", "reasoningEffort": "high"})
    monkeypatch.setattr(answer_assist, "default_store", lambda: store)
    make_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=httpx.MockTransport(provider), **kwargs))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        status = client.get("/api/assist/status").json()
        assert status["provider"] == "api" and status["available"] and status["defaultModel"] == "deepseek-flash"
        assert calls == []
        assert "test-token" not in json.dumps(status)
        response = client.post("/api/assist/hint", json={"mode": "hint", "stem": "怎样归一化？"})
        assert response.status_code == 200 and response.json()["text"] == "留意取值范围。"
    assert calls == ["/v1/chat/completions"]


def test_assist_without_api_key_reports_required_configuration(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"apiKey": ""})
    monkeypatch.setattr(answer_assist, "default_store", lambda: store)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        status = client.get("/api/assist/status").json()
        assert status["provider"] == "api" and status["reason"] == "api-key-missing" and not status["available"]
        response = client.post("/api/assist/hint", json={"mode": "hint", "stem": "怎样归一化？"})
        assert response.status_code == 503 and "API Key" in response.json()["detail"]


def test_assist_does_not_echo_cloud_error_or_api_key(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"apiKey": "private-test-token", "baseUrl": "https://cloud.example/v1"})
    monkeypatch.setattr(answer_assist, "default_store", lambda: store)
    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(401, json={
        "error": {"message": f"Rejected {request.headers['Authorization']}"},
    }))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/assist/hint", json={"mode": "hint", "stem": "怎样归一化？"})
    assert response.status_code == 502 and "API Key 无效" in response.json()["detail"]
    assert "private-test-token" not in response.text


@pytest.mark.parametrize(("kind", "answer"), [("reading", "Draft"), ("translation", "Draft"), ("writing", " ")])
def test_language_continuation_requires_a_writing_draft(kind, answer):
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/assist/hint", json={"mode": "complete", "type": kind, "stem": "Prompt", "userAnswer": answer})
    assert response.status_code == 422
