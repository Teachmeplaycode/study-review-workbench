"""Small, local fill-in-the-middle suggestions for the programming editor."""
from __future__ import annotations

from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .settings_store import default_store

router = APIRouter(prefix="/api/judge")
FIM_MARKERS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|endoftext|>", "<|im_end|>")


class CompletionInput(BaseModel):
    language: Literal["python", "cpp"]
    problem: str = Field(default="", max_length=1200)
    prefix: str = Field(default="", max_length=3600)
    suffix: str = Field(default="", max_length=900)


def completion_prompt(data):
    comment = "#" if data.language == "python" else "//"
    language = "Python" if data.language == "python" else "C++"
    description = "\n".join(f"{comment} {line}" for line in data.problem.splitlines())
    prefix = f"{comment} {language}\n{description}\n\n{data.prefix}"
    suffix = data.suffix
    for marker in FIM_MARKERS:
        prefix = prefix.replace(marker, "")
        suffix = suffix.replace(marker, "")
    return f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"


def clean_suggestion(raw, suffix):
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    for marker in (*FIM_MARKERS, "```"):
        text = text.split(marker, 1)[0]
    starts_on_next_line = text.startswith("\n")
    line = text.lstrip("\n").split("\n", 1)[0][:180].rstrip()
    if not line.strip() or suffix.startswith(line):
        return ""
    return ("\n" if starts_on_next_line else "") + line


@router.post("/complete")
async def complete_code(data: CompletionInput):
    settings = default_store().get()
    model = settings["completionModel"]
    try:
        async with httpx.AsyncClient(base_url=settings["ollamaUrl"], trust_env=False,
                                     timeout=httpx.Timeout(12, connect=1.5)) as client:
            response = await client.post("/api/generate", json={
                "model": model, "prompt": completion_prompt(data), "raw": True,
                "stream": False, "keep_alive": "2m",
                "options": {"num_predict": 48, "num_ctx": 3072, "temperature": 0, "stop": list(FIM_MARKERS)},
            })
            if response.status_code == 404:
                raise HTTPException(503, f"补全模型未安装，请运行 ollama pull {model}")
            response.raise_for_status()
            generated = response.json().get("response")
            if not isinstance(generated, str):
                raise ValueError("missing completion")
    except httpx.ConnectError as error:
        raise HTTPException(503, "本地 Ollama 未运行，仍可继续手写代码") from error
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise HTTPException(503, "本地模型暂时无法补全，可以重试或继续手写") from error
    return {"suggestion": clean_suggestion(generated, data.suffix)}
