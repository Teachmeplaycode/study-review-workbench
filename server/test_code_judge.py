from fastapi import FastAPI
from fastapi.testclient import TestClient

from server import code_judge


def test_judge_compares_output_and_keeps_private_cases_out_of_response(monkeypatch):
    monkeypatch.setattr(code_judge.shutil, "which", lambda _: "docker")

    def execute(_docker, language, source, stdin):
        assert (language, source) == ("python", "print(1)")
        return {"verdict": "executed", "output": stdin + "\n", "stderr": "", "durationMs": 5}

    monkeypatch.setattr(code_judge, "execute_case", execute)
    app = FastAPI()
    app.include_router(code_judge.router)
    with TestClient(app) as client:
        response = client.post("/api/judge/runs", json={
            "language": "python", "source": "print(1)",
            "cases": [{"input": "1", "expected": "1\r\n"}, {"input": "7", "expected": "8", "public": False}],
        })
    assert response.status_code == 200
    result = response.json()
    assert (result["verdict"], result["passed"], result["total"]) == ("wrong_answer", 1, 2)
    assert result["cases"][0]["output"] == "1\n"
    assert result["cases"][1] == {"index": 2, "verdict": "wrong_answer", "durationMs": 5}


def test_missing_docker_disables_execution(monkeypatch):
    monkeypatch.setattr(code_judge.shutil, "which", lambda _: None)
    app = FastAPI()
    app.include_router(code_judge.router)
    with TestClient(app) as client:
        response = client.post("/api/judge/runs", json={"language": "python", "source": "print(1)", "cases": [{}]})
    assert response.status_code == 503
    assert "Docker" in response.json()["detail"]
