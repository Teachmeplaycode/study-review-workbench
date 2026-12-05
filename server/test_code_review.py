import json

import httpx
import pytest
from fastapi.testclient import TestClient

import server.code_review as review
from server.code_review import parse_review, runtime_packages
from server.main import app


def test_review_parsing_keeps_verdict_and_score_consistent():
    raw = json.dumps({"verdict": "correct", "score": 60, "summary": "缺少标准化", "requirements": [
        {"text": "构造 DataFrame", "status": "met", "evidence": "第 1 行；输出 (12, 3)", "note": ""}, {"text": "标准化", "status": "bogus"}],
        "issues": [{"line": 7, "message": "logicalRegression 拼写错误"}, {"line": 99, "message": "越界行号"}], "suggestion": "改成 LogisticRegression"}, ensure_ascii=False)
    result = parse_review(raw, 9)
    assert result["verdict"] == "partial" and result["score"] == 60
    assert [item["text"] for item in result["requirements"]] == ["构造 DataFrame"]
    assert result["issues"] == [{"line": 7, "message": "logicalRegression 拼写错误"}, {"line": None, "message": "越界行号"}]
    assert parse_review(json.dumps({"verdict": "wrong", "score": 90, "summary": "无法运行"}), 3)["score"] == 40
    with pytest.raises(ValueError):
        parse_review(json.dumps({"verdict": "great", "score": 1, "summary": "x"}), 1)


def test_runtime_packages_come_from_the_dockerfile():
    packages = runtime_packages()
    assert packages[0].startswith("Python 3.12")
    assert any(item.startswith("scikit-learn") for item in packages)


def test_review_runs_code_then_asks_the_model(monkeypatch):
    seen = {}

    def fake_run(language, source, stdin):
        return {"verdict": "runtime_error", "stdout": "", "stderr": "NameError: name 'logicalRegression' is not defined", "durationMs": 40}

    async def fake_chat(client, settings, system, parts, instruction, parse):
        seen["payload"] = json.loads(parts[0]["text"])
        return parse(json.dumps({"verdict": "wrong", "score": 20, "summary": "程序报错", "issues": [{"line": 2, "message": "拼写错误"}]}, ensure_ascii=False))

    monkeypatch.setattr(review, "run_once", fake_run)
    monkeypatch.setattr("server.ai_import.chat_json", fake_chat)
    # This test covers the single-pass cloud path; the local path is covered by the stepwise test.
    async def cloud_settings():
        return {"generator": "api", "provider": "deepseek", "apiKey": "mock-key"}, "deepseek-flash"

    monkeypatch.setattr(review, "reviewer_settings", cloud_settings)
    with TestClient(app) as client:
        body = client.post("/api/judge/review", json={"language": "python", "source": "import pandas as pd\nm = logicalRegression()", "problem": "训练逻辑回归"}).json()
    assert body["verdict"] == "wrong" and body["run"]["verdict"] == "runtime_error"
    assert "NameError" in seen["payload"]["运行结果"]["错误输出"]
    assert "  2 | m = logicalRegression()" in seen["payload"]["学生代码（带行号）"]


def test_unproven_requirements_cannot_add_up_to_correct():
    raw = json.dumps({"verdict": "correct", "score": 100, "summary": "全部完成", "requirements": [
        {"text": "构造 DataFrame", "status": "met", "evidence": "第 5 行；输出 (12, 3)"},
        {"text": "输出训练集预测", "status": "met", "evidence": "代码运行成功"},
        {"text": "预测新样本", "status": "met", "evidence": "第 9 行；输出 [1]"},
    ]}, ensure_ascii=False)
    result = parse_review(raw, 10)
    assert [item["status"] for item in result["requirements"]] == ["met", "partial", "met"]
    assert result["verdict"] == "partial" and result["score"] == 83


def test_model_http_errors_become_readable_messages(monkeypatch):
    async def local_settings():
        return {"generator": "ollama"}, "mock-model"

    async def failing_chat(client, settings, system, parts, instruction, parse):
        request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
        raise httpx.HTTPStatusError("boom", request=request, response=httpx.Response(500, request=request))

    monkeypatch.setattr(review, "run_once", lambda *args: None)
    monkeypatch.setattr(review, "reviewer_settings", local_settings)
    monkeypatch.setattr("server.ai_import.chat_json", failing_chat)
    with TestClient(app) as client:
        response = client.post("/api/judge/review", json={"language": "python", "source": "print(1)", "problem": "输出 1"})
    assert response.status_code == 502 and "HTTP 500" in response.json()["detail"]


def test_checklist_scoring_weighs_optional_steps_half():
    from server.code_review import score_checklist
    reqs = lambda *statuses: [{"status": status, "optional": optional} for status, optional in statuses]
    assert score_checklist(reqs(("met", False), ("met", False), ("missing", True))) == ("correct", 85)
    verdict, score = score_checklist(reqs(("met", False), ("missing", False), ("met", False), ("missing", True)))
    assert verdict == "partial" and score == 57
    assert score_checklist(reqs(("missing", False), ("missing", False))) == ("wrong", 0)
    assert score_checklist(reqs(("met", False), ("met", False))) == ("correct", 100)


def test_stepwise_review_checks_each_requirement_separately():
    import asyncio
    from server.code_review import stepwise_review
    calls = []

    async def chat(system, parts, instruction, parse):
        data = json.loads(parts[0]["text"])
        calls.append(instruction)
        if instruction == "拆分要求。":
            return parse(json.dumps({"requirements": [{"text": "输出数据形状"}, {"text": "输出训练集预测标签"}, {"text": "先标准化", "optional": True}]}, ensure_ascii=False))
        if instruction == "检查这一条要求。":
            found = data["要检查的要求"] == "输出数据形状"
            return parse(json.dumps({"status": "met" if found else "met", "evidence": "第 2 行；输出 (12, 3)" if found else "无"}, ensure_ascii=False))
        return parse(json.dumps({"summary": "漏了两步", "issues": [{"line": 3, "message": "没有输出训练集预测"}]}, ensure_ascii=False))

    payload = {"题目": "t", "学生代码（带行号）": "  1 | x", "运行结果": {"标准输出": "(12, 3)"}}
    result = asyncio.run(stepwise_review(chat, payload, 5))
    # "met" with no evidence is demoted, so the unproven steps cannot pass.
    assert [item["status"] for item in result["requirements"]] == ["met", "partial", "partial"]
    assert result["verdict"] == "partial" and result["score"] == 70
    assert calls.count("检查这一条要求。") == 3
