import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.ai_import import AiImportService, AiSettingsInput, create_ai_router
from server.settings_store import SettingsStore, api_status, ollama_status


def test_partial_updates_keep_other_fields_and_migrate_old_generator(tmp_path):
    store = SettingsStore(tmp_path / "s.sqlite")
    store.save({"apiKey": "sk-test-12345678", "ollamaUrl": "http://192.168.1.8:11434/"})
    store.save({"generator": "deepseek", "assistModel": "qwen3:4b"})
    saved = store.get()
    assert saved["generator"] == "api"
    assert saved["ollamaUrl"] == "http://192.168.1.8:11434"
    assert saved["hasApiKey"] and "apiKey" not in saved
    assert store.get(secret=True)["assistModel"] == "qwen3:4b"
    with pytest.raises(ValueError, match="地址"):
        store.save({"ollamaUrl": "localhost:11434"})
    with pytest.raises(ValueError, match="模型名称"):
        store.save({"completionModel": "bad model"})


def test_api_check_reports_models_and_bad_keys():
    def handler(request):
        if request.headers["authorization"] == "Bearer bad":
            return httpx.Response(401, json={"error": {"message": "invalid"}})
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "gpt-x"}, {"id": "qwen-plus"}]})

    transport = httpx.MockTransport(handler)
    ok = asyncio.run(api_status("https://example.test/v1", "good", "qwen-plus", transport))
    assert ok["ok"] and ok["models"] == ["gpt-x", "qwen-plus"] and ok["modelFound"]
    assert asyncio.run(api_status("https://example.test/v1", "good", "missing", transport))["modelFound"] is False
    assert "无效" in asyncio.run(api_status("https://example.test/v1", "bad", "", transport))["error"]
    assert not asyncio.run(api_status("https://example.test/v1", "", "", transport))["ok"]


def test_ollama_check_lists_models_and_explains_failures():
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.0"})
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b", "size": 6, "details": {"parameter_size": "9B", "family": "qwen35"}}]})

    status = asyncio.run(ollama_status("http://ollama.test", httpx.MockTransport(handler)))
    assert status["available"] and status["version"] == "0.40.0"
    assert status["models"][0] == {"name": "qwen3.5:9b", "size": 6, "parameterSize": "9B", "family": "qwen35"}
    down = asyncio.run(ollama_status("http://127.0.0.1:9"))
    assert not down["available"] and "ollama serve" in down["error"]


def test_openai_compatible_provider_skips_deepseek_only_options(tmp_path):
    async def run():
        bodies = []

        def handler(request):
            body = json.loads(request.content)
            bodies.append((request.url.path, body))
            content = json.dumps({"questions": [{"type": "short", "stem": "什么是归一化？", "options": [], "answer": "缩放到 [0,1]", "answerSource": "source"}], "hasMore": False}, ensure_ascii=False)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(provider="openai", apiKey="sk-x", baseUrl="https://api.example.test/v1", model="qwen-plus"))
        job = await service.create_job("q.txt", "1. 什么是归一化？\n答案：缩放到 [0,1]")
        await service.tasks[job["id"]]
        assert service.get_job(job["id"])["status"] == "complete"
        path, body = bodies[0]
        assert path == "/v1/chat/completions" and "thinking" not in body and body["model"] == "qwen-plus"

    asyncio.run(run())


def test_settings_routes_validate_and_test_connections(tmp_path):
    service = AiImportService(tmp_path / "ai.sqlite")
    app = FastAPI()
    app.include_router(create_ai_router(service))
    with TestClient(app) as client:
        assert client.put("/api/ai/settings", json={"ollamaUrl": "nope"}).status_code == 422
        assert client.put("/api/ai/settings", json={"assistModel": "qwen3:4b"}).json()["assistModel"] == "qwen3:4b"
        assert client.get("/api/ai/ollama", params={"url": "ftp://x"}).status_code == 422
        assert client.get("/api/ai/ollama", params={"url": "http://127.0.0.1:9"}).json()["available"] is False


def test_reasoning_effort_maps_to_deepseek_thinking_only():
    from server.ai_import import deepseek_options
    base = {"model": "m", "max_tokens": 16000, "temperature": 0.1}
    assert deepseek_options(base, {"provider": "deepseek", "reasoningEffort": "none"})["thinking"] == {"type": "disabled"}
    thinking = deepseek_options(base, {"provider": "deepseek", "reasoningEffort": "high"})
    assert thinking["thinking"] == {"type": "enabled"} and thinking["reasoning_effort"] == "high"
    assert "temperature" not in thinking and thinking["max_tokens"] == 64000
    assert deepseek_options(base, {"provider": "openai", "reasoningEffort": "high"}) == base


def test_model_details_come_from_models_endpoint():
    def handler(request):
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "deepseek-v4-pro", "name": "DeepSeek-V4-Pro", "context_window": 1048576, "max_output_tokens": 393216, "input_modalities": ["text"], "effort": {"supported_levels": ["low", "high", "max"]}},
            {"id": "deepseek-flash", "name": "DeepSeek-V4.1-Flash", "input_modalities": ["text", "image"]},
        ]})
    result = asyncio.run(api_status("https://api.deepseek.com", "k", "deepseek-flash", httpx.MockTransport(handler)))
    flash, pro = result["details"]
    assert flash["id"] == "deepseek-flash" and "image" in flash["inputModalities"]
    assert pro["contextWindow"] == 1048576 and pro["effortLevels"] == ["low", "high", "max"]


def test_office_files_go_through_deepseek_document_parsing(tmp_path):
    async def run():
        seen = []

        def handler(request):
            seen.append(request.url.path)
            if request.url.path == "/files":
                assert b"presentationml" in request.read()
                return httpx.Response(200, json={"id": "file-api-ppt"})
            if request.method == "DELETE":
                return httpx.Response(200, json={"deleted": True})
            body = json.loads(request.content)
            assert body["messages"][1]["content"][0] == {"type": "file", "file_id": "file-api-ppt"}
            content = json.dumps({"questions": [{"type": "short", "stem": "什么是过拟合？", "options": [], "answer": "记住噪声", "answerSource": "source"}], "hasMore": False}, ensure_ascii=False)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})

        service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
        service.save_settings(AiSettingsInput(apiKey="sk-x"))
        job = await service.create_job("lecture.pptx", b"PK-pptx")
        await service.tasks[job["id"]]
        assert service.get_job(job["id"])["status"] == "complete"
        assert seen[0] == "/files" and seen[-1] == "/files/file-api-ppt"
        service.save_settings(AiSettingsInput(provider="openai", baseUrl="https://api.example.test/v1"))
        other = await service.create_job("lecture.pptx", b"PK-pptx")
        await service.tasks[other["id"]]
        assert "DeepSeek" in service.get_job(other["id"])["error"]

    asyncio.run(run())


def test_knowledge_verification_searches_then_judges_with_citations(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/v1/tools/search":
            body = json.loads(request.content)
            assert body["query"].startswith("归一化") and body["count"] == 6 and body["need_content"] is True
            return httpx.Response(200, json={"results": [
                {"title": "Min-max scaling", "url": "https://example.org/a", "site_name": "Example", "summary": "缩放到 [0,1]，对异常值敏感", "date": None},
                {"title": "bad", "url": "javascript:alert(1)"},
            ]})
        verdict = {"verdict": "partial", "note": "大体正确 [1]", "corrections": ["补充：也可缩放到任意区间"], "citations": [1, 7]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(verdict, ensure_ascii=False)}}]})

    service = AiImportService(tmp_path / "ai.sqlite", transport=httpx.MockTransport(handler))
    app = FastAPI()
    app.include_router(create_ai_router(service))
    point = {"title": "归一化", "chapter": "第二章 数据预处理", "summary": "缩放到 [0,1]", "keyPoints": ["对异常值敏感"]}
    with TestClient(app) as client:
        service.save_settings(AiSettingsInput(apiKey="sk-x"))
        assert client.post("/api/ai/knowledge/verify", json=point).status_code == 400
        service.save_settings(AiSettingsInput(webSearch=True))
        result = client.post("/api/ai/knowledge/verify", json=point).json()
    assert result["verdict"] == "partial" and result["citations"] == [1]
    assert [source["url"] for source in result["sources"]] == ["https://example.org/a"]
    assert result["query"] == "归一化 数据预处理"
    assert calls == ["/v1/tools/search", "/chat/completions"]


def test_inline_citations_are_collected():
    from server.web_check import parse_verdict
    result = parse_verdict(json.dumps({"verdict": "consistent", "note": "与 [1] 和 [3] 一致，[9] 越界", "citations": []}, ensure_ascii=False), 3)
    assert result["citations"] == [1, 3]


def test_all_ai_roles_inherit_default_deepseek_model(tmp_path):
    settings = SettingsStore(tmp_path / "s.sqlite").get()
    assert settings["provider"] == "deepseek" and settings["model"] == "deepseek-flash"
    assert all(settings[key] == "api" for key in ("generator", "assistProvider", "completionProvider", "typeReviewProvider", "codeReviewer", "visionReviewer"))
    assert all(settings[key] == "" for key in ("assistApiModel", "completionApiModel", "typeReviewApiModel", "reviewApiModel", "visionReviewApiModel"))
    assert settings["codeReviewModel"] == "qwen3.5:9b"


def test_model_role_override_can_be_set_and_cleared_independently(tmp_path):
    from server.settings_store import role_model_settings

    store = SettingsStore(tmp_path / "s.sqlite")
    store.save({
        "assistApiModel": "deepseek-v4-pro", "completionProvider": "ollama", "visionReviewApiModel": "visual-model",
        "visionReviewer": "ollama", "visionReviewModel": "qwen3-vl:4b",
    })
    settings = store.get(secret=True)
    cloud, model = role_model_settings(settings, "assistProvider", "assistApiModel", "assistModel")
    local, local_model = role_model_settings(settings, "completionProvider", "completionApiModel", "completionModel")
    assert cloud["generator"] == "api" and model == "deepseek-v4-pro"
    assert local["generator"] == "ollama" and local_model == settings["completionModel"]
    assert store.save({"assistApiModel": ""})["assistApiModel"] == ""
    assert store.get()["visionReviewApiModel"] == "visual-model"
    assert store.get()["visionReviewer"] == "ollama" and store.get()["visionReviewModel"] == "qwen3-vl:4b"
    assert store.save({"visionReviewApiModel": ""})["visionReviewApiModel"] == ""
