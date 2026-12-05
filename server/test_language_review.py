import base64
import json
from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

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


def image_data_url(kind: str) -> str:
    with BytesIO() as stream:
        Image.new("RGB", (24, 24), "white").save(stream, format=kind)
        return f"data:image/{kind.lower()};base64," + base64.b64encode(stream.getvalue()).decode()


@pytest.fixture
def visual_provider(monkeypatch):
    settings = {"apiKey": "test-vision-key", "provider": "deepseek", "baseUrl": "https://api.example/v1",
                "model": "configured-text-model", "codeReviewer": "ollama"}

    class Store:
        def get(self, *, secret):
            assert secret
            return dict(settings)

    monkeypatch.setattr(language_review, "default_store", Store)
    return settings


def test_calculation_sends_question_and_answer_photos_directly_to_cloud(visual_provider, monkeypatch):
    original = image_data_url("PNG")
    student = image_data_url("JPEG")

    def provider(request):
        assert request.headers["Authorization"] == "Bearer test-vision-key"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        messages = body["messages"]
        assert "过程分" in messages[0]["content"]
        text, original_label, original_part, answer_label, student_part, _ = messages[1]["content"]
        assert json.loads(text["text"]) == {"type": "calculation", "stem": "求图形面积", "passage": "", "answer": "", "reference": ""}
        assert original_label["text"] == "题干原图" and answer_label["text"] == "学生作答图"
        assert original_part == {"type": "image_url", "image_url": {"url": original}}
        assert student_part == {"type": "image_url", "image_url": {"url": student}}
        content = json.dumps({"score": 65, "summary": "列式正确，最后一步计算有误。", "referenceAnswer": "3×5=15",
                              "issues": [{"original": "3×5=16", "suggestion": "将结果改为 15。", "reason": "笔迹第三行的乘积应为 15。"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "calculation", "stem": "求图形面积", "problemImage": original, "image": student,
        })
    assert response.status_code == 200
    assert response.json()["score"] == 65 and response.json()["model"] == "deepseek-flash"
    assert response.json()["issues"] == [{"original": "", "suggestion": "将结果改为 15。", "reason": "笔迹第三行的乘积应为 15。"}]


def test_typed_proof_uses_vision_model_override_and_rubric(visual_provider, monkeypatch):
    visual_provider["visionReviewApiModel"] = "cloud-vision"

    async def chat(client, settings, system, parts, instruction, parse):
        assert settings["generator"] == "api" and settings["model"] == "cloud-vision"
        assert "接受不同有效证法" in system and "推理链" in system
        text, = parts
        assert text["type"] == "text" and json.loads(text["text"])["rubric"] == "写清楚奇偶性如何推出"
        return parse('{"score":100,"summary":"论证完整","referenceAnswer":"用偶数的定义即可。","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "proof", "stem": "证明两个偶数的和为偶数", "answer": "2a+2b=2(a+b)，故为偶数。",
            "rubric": "写清楚奇偶性如何推出",
        })
    assert response.status_code == 200 and response.json()["model"] == "cloud-vision"


def test_unreadable_drawing_returns_error_without_a_score(visual_provider, monkeypatch):
    async def chat(client, settings, system, parts, instruction, parse):
        assert "结构或几何关系" in system
        assert parts[-1]["type"] == "image_url"
        return parse('{"cannotGrade":true}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "drawing", "stem": "画函数图像", "image": image_data_url("WEBP"),
        })
    assert response.status_code == 422 and "无法辨认" in response.json()["detail"]
    assert "score" not in response.json()


def test_local_visual_grading_sends_ordered_original_images_without_cloud_key(visual_provider, monkeypatch):
    visual_provider.update(apiKey="", visionReviewer="ollama", visionReviewModel="qwen3-vl:8b", ollamaUrl="http://127.0.0.1:11434")
    problem, answer = image_data_url("PNG"), image_data_url("JPEG")
    paths = []

    def provider(request):
        assert request.url.host == "127.0.0.1"
        assert "Authorization" not in request.headers
        body = json.loads(request.content)
        paths.append(request.url.path)
        assert body["model"] == "qwen3-vl:8b"
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
        message = body["messages"][1]
        assert "题干原图\n\n（随请求附图 1）" in message["content"]
        assert "学生作答图\n\n（随请求附图 2）" in message["content"]
        assert message["images"] == [problem.split(",", 1)[1], answer.split(",", 1)[1]]
        assert body["format"] == language_review.LOCAL_VISION_SCHEMA and body["stream"] is False
        return httpx.Response(200, json={"message": {"content": '{"score":60,"summary":"结果有误","referenceAnswer":"参考步骤","issues":[]}'}})

    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "calculation", "stem": "求图中几何图形的面积", "problemImage": problem, "image": answer,
        })
    assert paths == ["/api/show", "/api/chat"]
    assert response.status_code == 200 and response.json()["model"] == "qwen3-vl:8b"


@pytest.mark.parametrize("status_code,payload,expected", [
    (404, {"error": "not found"}, "尚未下载"),
    (200, {"capabilities": ["completion"]}, "不支持图像输入"),
])
def test_unsuitable_local_vision_model_keeps_photos_off_cloud(visual_provider, monkeypatch, status_code, payload, expected):
    visual_provider.update(visionReviewer="ollama", visionReviewModel="local-test", ollamaUrl="http://127.0.0.1:11434")

    def provider(request):
        assert request.url.host == "127.0.0.1" and request.url.path == "/api/show"
        assert "image" not in json.loads(request.content)
        return httpx.Response(status_code, json=payload)

    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "proof", "stem": "证明引理", "image": image_data_url("PNG"),
        })
    assert response.status_code == 422 and expected in response.json()["detail"]


def test_vision_review_without_cloud_key_never_uses_the_ollama_grader(visual_provider, monkeypatch):
    visual_provider["apiKey"] = ""

    async def unexpected(*args, **kwargs):
        raise AssertionError("vision review should stop before contacting a grader")

    monkeypatch.setattr(language_review, "reviewer_settings", unexpected)
    monkeypatch.setattr(ai_import, "chat_json", unexpected)
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={"type": "drawing", "stem": "画有向图", "image": image_data_url("PNG")})
    assert response.status_code == 400 and "API Key" in response.json()["detail"]


def test_vision_review_rejects_invalid_images_and_requires_student_work():
    jpeg = image_data_url("JPEG")
    jpeg_with_wrong_type = jpeg.replace("image/jpeg", "image/png", 1)
    header, encoded = jpeg.split(",", 1)
    truncated = header + "," + base64.b64encode(base64.b64decode(encoded)[:-10]).decode()
    with TestClient(app) as client:
        for upload in ("https://example.invalid/private-image", "data:image/png;base64,not-base64!", jpeg_with_wrong_type, truncated):
            response = client.post("/api/language/review", json={"type": "proof", "stem": "证明引理", "image": upload})
            assert response.status_code == 422 and upload not in response.text

        response = client.post("/api/language/review", json={
            "type": "drawing", "stem": "补全图形", "problemImage": image_data_url("PNG"), "answer": "添加一条边",
        })
        assert response.status_code == 422 and "作答" in response.json()["detail"]
