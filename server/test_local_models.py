import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from . import local_models

FRONTEND = "http://127.0.0.1:5173"


def local_ollama(request):
    assert str(request.url).startswith(local_models.LOCAL_URL)
    if request.url.path == "/api/version":
        return httpx.Response(200, json={"version": "0.40.21"})
    if request.url.path == "/api/tags":
        return httpx.Response(200, json={"models": []})
    raise AssertionError(f"Unexpected request to {request.url.path}")


def test_only_local_recall_can_manage_ollama(tmp_path):
    service = local_models.LocalModelService(tmp_path, transport=httpx.MockTransport(local_ollama))
    app = FastAPI()
    app.include_router(local_models.create_local_models_router(service))
    with TestClient(app, base_url="http://127.0.0.1:8787", client=("127.0.0.1", 12000)) as client:
        result = client.get("/api/local-models/status", headers={"Origin": FRONTEND})
        assert result.status_code == 200
        assert result.json()["running"] and result.json()["setupSupported"]
        assert result.json()["machine"]["arch"] is not None
        assert result.json()["recommendations"]
        alternate_port = {"Origin": "http://127.0.0.1:5176", "Sec-Fetch-Site": "same-origin"}
        assert client.get("/api/local-models/status", headers=alternate_port).status_code == 200
        cases = [
            {"Origin": "http://example.test"},
            {"Origin": "http://127.0.0.1:4411"},
            {"Host": "example.test:8787"},
            {"X-Forwarded-For": "203.0.113.20"},
            {"Sec-Fetch-Site": "cross-site"},
        ]
        for headers in cases:
            assert client.post("/api/local-models/setup", headers=headers).status_code == 403
        for model in ("evil.example:5000/alice/model", "http://127.0.0.1:1234/model", "--help", "a/b"):
            response = client.post("/api/local-models/pull", headers={"Origin": FRONTEND}, json={"model": model})
            assert response.status_code == 422 and "模型库" in response.json()["detail"]
        assert service.job is None
        assert client.post("/api/local-models/setup", headers={"Origin": FRONTEND}).status_code == 202
        assert client.get("/api/local-models/status").json()["job"]["status"] == "complete"
    with TestClient(app, base_url="http://127.0.0.1:8787", client=("203.0.113.20", 12000)) as client:
        assert client.post("/api/local-models/pull", json={"model": "qwen3.5:4b"}).status_code == 403


class OllamaPullStream(httpx.AsyncByteStream):
    def __init__(self, release, downloading):
        self.release = release
        self.downloading = downloading
        self.closed = False

    async def __aiter__(self):
        yield b'{"status":"pulling ba","digest":"sha256:ba","total":200,"completed":110}\n'
        self.downloading.set()
        await self.release.wait()
        yield b'{"status":"verifying sha256 digest"}\n'
        yield b'{"status":"success"}\n'

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("cancel", [False, True])
def test_pull_stream_reports_progress_and_settles_cleanly(tmp_path, cancel):
    async def run():
        stream = OllamaPullStream(asyncio.Event(), asyncio.Event())

        def upstream(request):
            if request.url.path == "/api/pull":
                assert request.method == "POST" and str(request.url) == local_models.LOCAL_URL + "/api/pull"
                assert json.loads(request.content) == {"model": "qwen3.5:4b", "stream": True}
                return httpx.Response(200, stream=stream)
            return local_ollama(request)

        service = local_models.LocalModelService(tmp_path, transport=httpx.MockTransport(upstream))
        assert service.begin("pull", "qwen3.5:4b")["job"]["status"] == "running"
        await asyncio.wait_for(stream.downloading.wait(), timeout=3)
        assert (await service.status())["job"]["progress"] == 55
        assert service.begin("pull", "qwen3.5:4b")["job"]["progress"] == 55
        with pytest.raises(HTTPException) as error:
            service.begin("pull", "qwen3.5:2b")
        assert error.value.status_code == 409
        if cancel:
            assert service.cancel()["job"]["status"] == "cancelled"
            with pytest.raises(asyncio.CancelledError):
                await service.task
        else:
            stream.release.set()
            await service.task
            assert service.job["status"] == "complete" and service.job["progress"] == 100
        assert stream.closed

    asyncio.run(run())


def test_pull_failure_keeps_readable_status(tmp_path):
    def upstream(request):
        if request.url.path == "/api/pull":
            return httpx.Response(200, content=b'{"error":"write error: no space left on device: /private/path"}\n')
        return local_ollama(request)

    async def run():
        service = local_models.LocalModelService(tmp_path, transport=httpx.MockTransport(upstream))
        service.begin("pull", "qwen3.5:4b")
        await service.task
        assert service.job["status"] == "failed" and "磁盘空间不足" in service.job["message"]
        assert "/private/path" not in service.job["message"]

    asyncio.run(run())


@pytest.mark.parametrize("valid", [True, False])
def test_portable_mac_setup_verifies_before_installing(tmp_path, monkeypatch, valid):
    payload = b"pinned release asset"
    monkeypatch.setattr(local_models, "MAC_ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(local_models, "MAC_ARCHIVE_SHA", hashlib.sha256(payload).hexdigest() if valid else "0" * 64)
    started = False
    commands = []

    def download(request):
        assert str(request.url) == local_models.MAC_ARCHIVE_URL
        return httpx.Response(200, content=payload)

    async def status(url, transport):
        assert url == local_models.LOCAL_URL
        return {"available": started}

    async def installer(command, timeout):
        commands.append(command[0])
        if command[0] == "/usr/bin/tar":
            cli = Path(command[-1]) / "ollama"
            cli.write_text("fixture")
            cli.chmod(0o700)

    def process(command, **kwargs):
        nonlocal started
        assert command == [str(tmp_path / local_models.MAC_VERSION / "ollama"), "serve"]
        assert kwargs["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"
        started = True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(local_models, "ollama_status", status)
    monkeypatch.setattr(local_models, "run_installer", installer)
    monkeypatch.setattr(local_models.subprocess, "Popen", process)
    monkeypatch.setattr(local_models.shutil, "which", lambda program: None)
    monkeypatch.setattr(local_models.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024 ** 3))

    async def run():
        service = local_models.LocalModelService(tmp_path, transport=httpx.MockTransport(download))
        monkeypatch.setattr(service, "installation", lambda: ("mac", ""))
        # Hide machine-wide clients to simulate a fresh laptop while retaining the managed CLI after install.
        binary = tmp_path / local_models.MAC_VERSION / "ollama"
        monkeypatch.setattr(service, "binary", lambda: str(binary) if binary.exists() else None)
        service.begin("setup")
        await service.task
        if valid:
            assert service.job["status"] == "complete" and started
            assert commands == ["/usr/bin/tar", "/usr/bin/codesign"] and binary.is_file()
        else:
            assert service.job["status"] == "failed" and "校验失败" in service.job["message"]
            assert not commands and not started and not binary.exists()

    asyncio.run(run())
