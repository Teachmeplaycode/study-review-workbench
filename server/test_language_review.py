import json

import pytest
from fastapi.testclient import TestClient

from server import ai_import, code_review, language_review
from server.main import app
from server.settings_store import SettingsStore


@pytest.fixture
def client(monkeypatch):
    async def local_settings():
        return {"generator": "ollama"}, "test-model"

    monkeypatch.setattr(language_review, "reviewer_settings", local_settings)
    with TestClient(app) as test_client:
        yield test_client


def test_translation_review_generates_reference_without_answer_key(client, monkeypatch):
    async def chat(client, settings, system, parts, instruction, parse):
        assert settings["generator"] == "ollama"
        assert "原意准确" in system and "信息完整" in system and "目标语言表达" in system
        assert json.loads(parts[0]["text"]) == {
            "type": "translation", "stem": "英译中：After the flood, they rebuilt the library together.",
            "answer": "洪水过后，他们修建了图书馆。", "passage": "", "reference": "",
        }
        return parse(json.dumps({
            "score": 72, "summary": "意思基本正确，漏了合作及重建的信息。",
            "referenceAnswer": "洪水过后，他们一起重建了图书馆。",
            "issues": [
                {"original": "修建了", "suggestion": "重建了", "reason": "rebuilt 表示重建。"},
                {"original": "", "suggestion": "一起", "reason": "漏译 together。"},
                {"original": "洪水来临时", "suggestion": "洪水过后", "reason": "学生没有写过这句话。"},
            ],
        }, ensure_ascii=False))

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": "translation", "stem": "英译中：After the flood, they rebuilt the library together.",
        "answer": "洪水过后，他们修建了图书馆。",
    })
    assert response.status_code == 200
    assert response.json() == {
        "score": 72, "summary": "意思基本正确，漏了合作及重建的信息。",
        "referenceAnswer": "洪水过后，他们一起重建了图书馆。", "issues": [
            {"original": "修建了", "suggestion": "重建了", "reason": "rebuilt 表示重建。"},
            {"original": "", "suggestion": "一起", "reason": "漏译 together。"},
        ],
        "model": "test-model",
    }


@pytest.mark.parametrize("kind,stem,passage,expected_rubric", [
    ("writing", "Write a note asking your neighbour for help.", "", "结构与衔接"),
    ("reading", "What happened to the library?", "After the flood, they rebuilt the library together.", "关键信息和依据"),
    ("reading", "After the flood, they rebuilt the library together.\nWhat happened?", "", "关键信息和依据"),
])
def test_open_ended_reviews_keep_full_question_material(client, monkeypatch, kind, stem, passage, expected_rubric):
    async def chat(client, settings, system, parts, instruction, parse):
        question = json.loads(parts[0]["text"])
        assert question["type"] == kind and question["stem"] == stem and question["passage"] == passage
        assert expected_rubric in system
        return parse('{"score":92,"summary":"主要内容完整","referenceAnswer":"They rebuilt it.","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": kind, "stem": stem, "passage": passage, "answer": "They rebuilt it.",
    })
    assert response.status_code == 200 and response.json()["score"] == 92


def test_missing_required_material_has_no_fabricated_score(client, monkeypatch):
    async def chat(client, settings, system, parts, instruction, parse):
        return parse('{"cannotGrade":true}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": "reading", "stem": "According to the text, what did she decide?", "answer": "She decided to go.",
    })
    assert response.status_code == 422 and "缺少判分所需的原文" in response.json()["detail"]


def test_short_answer_uses_explicit_local_grader_without_a_cloud_key(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"codeReviewer": "ollama", "codeReviewModel": "test-local-grader", "apiKey": ""})
    monkeypatch.setattr(code_review, "default_store", lambda: store)

    async def chat(client, settings, system, parts, instruction, parse):
        assert settings["generator"] == "ollama" and settings["ollamaModel"] == "test-local-grader"
        assert "得分点" in system and "接受意思一致的不同表述" in system
        assert json.loads(parts[0]["text"])["type"] == "short"
        return parse('{"score":50,"summary":"答对一个得分点","referenceAnswer":"精确率和召回率使用不同的分母。","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "short", "stem": "比较精确率与召回率。", "answer": "它们都考察真正例。",
        })
    assert response.status_code == 200
    assert response.json()["score"] == 50 and response.json()["model"] == "test-local-grader"


def test_grading_uses_cloud_model_override_and_reports_missing_keys(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path / "settings.sqlite")
    store.save({"reviewApiModel": "deepseek-v4-pro", "apiKey": ""})
    monkeypatch.setattr(code_review, "default_store", lambda: store)

    async def chat(client, settings, system, parts, instruction, parse):
        assert settings["generator"] == "api" and settings["model"] == "deepseek-v4-pro"
        return parse('{"score":90,"summary":"核心意思正确","referenceAnswer":"They worked together.","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    with TestClient(app) as client:
        answer = {"type": "translation", "stem": "他们携手合作。", "answer": "They worked together."}
        missing = client.post("/api/language/review", json=answer)
        assert missing.status_code == 400 and "API Key" in missing.json()["detail"]
        store.save({"apiKey": "mock-root-key"})
        reviewed = client.post("/api/language/review", json=answer)
    assert reviewed.status_code == 200 and reviewed.json()["model"] == "deepseek-v4-pro"


@pytest.mark.parametrize("score", [True, -5, 105, float("nan")])
def test_parser_rejects_invalid_scores(score):
    with pytest.raises(ValueError):
        language_review.parse_language_review(json.dumps({
            "score": score, "summary": "反馈", "referenceAnswer": "参考答复", "issues": [],
        }), "作答")
