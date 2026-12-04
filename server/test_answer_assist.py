import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import answer_assist
from server.answer_assist import AssistInput, build_messages, clean_output, router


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


def test_reading_hint_uses_the_configured_local_model(monkeypatch):
    passage = "The train had already left by the time she arrived."
    def ollama(request):
        payload = json.loads(request.content)
        assert request.url.path == "/api/chat" and payload["model"] == "qwen-test"
        assert json.loads(payload["messages"][1]["content"])["阅读原文"] == passage
        assert "The train left first." not in payload["messages"][1]["content"]
        return httpx.Response(200, json={"message": {"content": "留意第二个动作前面的时间表达。"}})

    make_client = httpx.AsyncClient
    monkeypatch.setattr(answer_assist, "ollama_settings", lambda: ("http://127.0.0.1:11434", "qwen-test"))
    monkeypatch.setattr(answer_assist.httpx, "AsyncClient", lambda **kwargs: make_client(transport=httpx.MockTransport(ollama), **kwargs))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/assist/hint", json={
            "mode": "hint", "type": "reading", "stem": "Which action happened first?", "passage": passage,
            "reference": "The train left first.", "level": 2,
        })
    assert response.status_code == 200
    assert response.json() == {"mode": "hint", "level": 2, "text": "留意第二个动作前面的时间表达。"}


@pytest.mark.parametrize(("kind", "answer"), [("reading", "Draft"), ("translation", "Draft"), ("writing", " ")])
def test_language_continuation_requires_a_writing_draft(kind, answer):
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/assist/hint", json={"mode": "complete", "type": kind, "stem": "Prompt", "userAnswer": answer})
    assert response.status_code == 422
