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
    async def chat(client, settings, system, parts, instruction, parse, **options):
        assert settings["generator"] == "ollama"
        assert options["local_review_schema"] == language_review.LOCAL_REVIEW_SCHEMA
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
    async def chat(client, settings, system, parts, instruction, parse, **options):
        question = json.loads(parts[0]["text"])
        assert question["type"] == kind and question["stem"] == stem and question["passage"] == passage
        assert expected_rubric in system
        return parse('{"score":92,"summary":"主要内容完整","referenceAnswer":"They rebuilt it.","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": kind, "stem": stem, "passage": passage, "answer": "They rebuilt it.",
    })
    assert response.status_code == 200 and response.json()["score"] == 92


@pytest.mark.parametrize("stem,configured,reference,language,required", [
    ("题目：______之美。提示：写出景物的静态美和动态美。", None, "The Beauty of Snow\nSnow settles quietly over the park.", "英语", False),
    ("写一篇短文，描述大学生活。", "en", "The first weeks on campus were busy and rewarding.", "英语", True),
    ("Please write an essay in Chinese about the beauty of snow.", "en", "雪花纷纷，给宁静的公园披上了白衣。", "中文", True),
    ("请用英文写一篇短文，描写你最喜欢的季节。", "zh", "I love winter because the snow is so quiet.", "英语", True),
    ("写一封不少于 80 词的英文邮件，请同学推荐冬季旅行目的地。", None, "Could you recommend a good place to visit this winter?", "英语", True),
    ("Write an English essay titled “The Beauty of …”. Describe the scene in motion.", "zh", "Snowflakes dance in the winter air.", "英语", True),
])
def test_writing_grades_the_correct_response_language(client, monkeypatch, stem, configured, reference, language, required):
    essay = "The beauty of snow. The snowflakes float through the sky and bring me peace."

    async def chat(client, settings, system, parts, instruction, parse, **options):
        question = json.loads(parts[0]["text"])
        assert question.get("answerLanguage") == configured
        assert question["reference"] == "静静的雪花落满了公园。"
        assert "中文题干和中文评语都不能证明要求用中文写" in system
        assert "不因中英文的选择扣分" in system
        expected = f"本题的作答语言为{language}" if required else f"本次按{language}范文和改写"
        assert expected in system
        return parse(json.dumps({"score": 81, "summary": "围绕题目描写了景物", "referenceAnswer": reference, "issues": []}))

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": "writing", "stem": stem, "answer": essay, "answerLanguage": configured,
        "reference": "静静的雪花落满了公园。",
    })
    assert response.status_code == 200 and response.json()["referenceAnswer"] == reference


def test_writing_uses_model_repair_for_a_wrong_language_reference(monkeypatch):
    async def settings():
        return {"generator": "api", "provider": "deepseek", "model": "text-model", "apiKey": "mock-key",
                "baseUrl": "https://api.example/v1"}, "text-model"

    monkeypatch.setattr(language_review, "reviewer_settings", settings)
    calls = []

    def provider(request):
        messages = json.loads(request.content)["messages"]
        calls.append(messages)
        if len(calls) == 2:
            assert "referenceAnswer 必须使用英语撰写" in json.dumps(messages[-1], ensure_ascii=False)
        reference = "伴着轻风，第一片雪花飘到了屋顶上。" if len(calls) == 1 else "The first snowflake landed on the roof."
        content = json.dumps({"score": 80, "summary": "描写完整", "referenceAnswer": reference, "issues": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "writing", "stem": "题目：______之美。描写一种自然现象。",
            "answer": "Snowflakes fall like tiny stars and cover the roofs in white.",
        })
    assert response.status_code == 200 and response.json()["referenceAnswer"] == "The first snowflake landed on the roof."
    assert len(calls) == 2


def test_fill_in_uses_explanation_when_key_is_missing_and_keeps_blank_positions(client, monkeypatch):
    stem = 'Fill in the blank with a phrase that means “主要原因”: ____ is that people lack awareness.'

    async def chat(client, settings, system, parts, instruction, parse, **options):
        assert options["local_review_schema"] == language_review.LOCAL_REVIEW_SCHEMA
        question = json.loads(parts[0]["text"])
        assert question["reference"] == ""
        assert question["rubric"] == 'The main reason 表示“主要原因”。'
        assert question["submittedBlanks"] == ["Important factors", ""]
        assert question["expectedBlanks"] == [[], ["for", "because of"]]
        assert "第 n 项对应第 n 空" in system and "没有参考答案时" in system
        return parse(json.dumps({
            "score": 0, "summary": "第一空词义不符，第二空未作答。",
            "referenceAnswer": "1. The main reason\n2. for",
            "issues": [{"original": "Important factors", "suggestion": "The main reason", "reason": "词义及主谓一致不符。"}],
        }))

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={
        "type": "blank", "stem": stem + "\nThis is ____ that reason.",
        "submittedBlanks": ["Important factors", ""], "expectedBlanks": [[], ["for", "because of"]],
        "rubric": 'The main reason 表示“主要原因”。',
    })
    assert response.status_code == 200
    body = response.json()
    assert body["score"] == 0 and body["referenceAnswer"].startswith("1. The main reason")
    assert body["issues"][0]["original"] == "Important factors"


@pytest.mark.parametrize("kind,expected_rubric,extra", [
    ("choice", "核对单选或多选", {"options": [{"label": "A", "text": "选项 A"}, {"label": "B", "text": "选项 B"}]}),
    ("true_false", "判断陈述", {}),
    ("cloze", "复现原文", {"submittedBlanks": ["A"]}),
    ("vocabulary", "同义词或等价短语", {}),
    ("passage_cloze", "上下文连贯性", {"submittedBlanks": ["A"]}),
    ("passage_cloze", "核对单选或多选", {"options": [{"label": "A", "text": "回答"}]}),
    ("reading", "核对单选或多选", {"options": [{"label": "A", "text": "回答"}]}),
    ("code", "已提供的测试结果", {"authoritativeScore": 50}),
])
def test_new_types_keep_question_material_in_the_model_request(client, monkeypatch, kind, expected_rubric, extra):
    async def chat(client, settings, system, parts, instruction, parse, **options):
        question = json.loads(parts[0]["text"])
        assert expected_rubric in system
        assert question["type"] == kind and question["answer"] == "A"
        assert all(question[field] == value for field, value in extra.items())
        return parse('{"score":50,"summary":"仅部分正确","referenceAnswer":"正确解答","issues":[]}')

    monkeypatch.setattr(ai_import, "chat_json", chat)
    response = client.post("/api/language/review", json={"type": kind, "stem": "原题", "answer": "A", **extra})
    assert response.status_code == 200


def test_authoritative_grade_triggers_retry_if_model_changes_score(monkeypatch):
    async def settings():
        return {"generator": "api", "provider": "deepseek", "model": "text-model", "apiKey": "mock-key",
                "baseUrl": "https://api.example/v1"}, "text-model"

    monkeypatch.setattr(language_review, "reviewer_settings", settings)
    calls = []

    def provider(request):
        messages = json.loads(request.content)["messages"]
        assert "score 必须等于该值" in messages[0]["content"]
        question = json.loads(messages[1]["content"][0]["text"])
        assert question["authoritativeScore"] == 0 and question["reference"] == "A"
        assert question["options"] == [{"label": "A", "text": "60"}, {"label": "B", "text": "50"}]
        calls.append(messages)
        if len(calls) == 2:
            assert "score 必须与已确定的分数一致，即 0" in json.dumps(messages[-1], ensure_ascii=False)
        content = json.dumps({
            "score": 100 if len(calls) == 1 else 0, "summary": "60 分钟是 1 小时。", "referenceAnswer": "A. 60",
            "issues": [{"original": "B", "suggestion": "A", "reason": "1 小时等于 60 分钟。"}],
        })
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport, **kwargs))
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "choice", "stem": "一小时有多少分钟？", "answer": "B", "reference": "A", "authoritativeScore": 0,
            "options": [{"label": "A", "text": "60"}, {"label": "B", "text": "50"}],
        })
    assert response.status_code == 200 and response.json()["score"] == 0
    assert len(calls) == 2


def test_empty_structured_work_is_not_sent_to_the_model(client, monkeypatch):
    async def unexpected(*args, **kwargs):
        raise AssertionError("blank work should not contact the model")

    monkeypatch.setattr(ai_import, "chat_json", unexpected)
    response = client.post("/api/language/review", json={
        "type": "blank", "stem": "Fill in ______.", "submittedBlanks": ["", "  "],
    })
    assert response.status_code == 422


def test_missing_required_material_has_no_fabricated_score(client, monkeypatch):
    async def chat(client, settings, system, parts, instruction, parse, **options):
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

    async def chat(client, settings, system, parts, instruction, parse, **options):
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

    async def chat(client, settings, system, parts, instruction, parse, **options):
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


def test_non_math_question_with_original_crop_uses_vision(visual_provider, monkeypatch):
    original = image_data_url("PNG")
    visual_provider["visionReviewApiModel"] = "vision-model"

    async def unexpected(*args, **kwargs):
        raise AssertionError("image-backed questions must select the vision model")

    async def chat(client, settings, system, parts, instruction, parse, **options):
        assert settings["model"] == "vision-model"
        assert "直接看图" in system and "得分点" in system
        assert parts[1] == {"type": "text", "text": "题干原图"}
        assert parts[2] == {"type": "image_url", "image_url": {"url": original}}
        assert json.loads(parts[0]["text"])["answer"] == "杭州"
        return parse('{"score":100,"summary":"答案正确","referenceAnswer":"杭州","issues":[]}')

    monkeypatch.setattr(language_review, "reviewer_settings", unexpected)
    monkeypatch.setattr(ai_import, "chat_json", chat)
    with TestClient(app) as client:
        response = client.post("/api/language/review", json={
            "type": "short", "stem": "请见原题图片", "answer": "杭州", "problemImage": original,
        })
    assert response.status_code == 200 and response.json()["model"] == "vision-model"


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

    async def chat(client, settings, system, parts, instruction, parse, **options):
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
    async def chat(client, settings, system, parts, instruction, parse, **options):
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
        assert body["format"] == language_review.LOCAL_REVIEW_SCHEMA and body["stream"] is False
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
