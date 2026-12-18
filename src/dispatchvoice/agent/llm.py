"""Pluggable LLM backends: gemini, groq, and a deterministic mock/local backend (zero keys)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import httpx

SECRET_FILES = ["/home/box/.secrets/crashlab.env"]


def load_secret_env() -> None:
    """Load API keys from the box secrets files into os.environ if not already set. Never logs values."""
    for fp in SECRET_FILES:
        p = Path(fp)
        if not p.exists():
            continue
        try:
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.replace("export ", "").strip()
                v = v.strip().strip('"').strip("'")
                if k in ("GEMINI_API_KEY", "GROQ_API_KEY") and not os.environ.get(k):
                    os.environ[k] = v
        except OSError:
            pass


class LLMBackend(Protocol):
    name: str
    is_remote: bool

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str: ...


class MockLLM:
    """Zero-key backend. The session's deterministic dialogue policy produces replies; this backend is
    only used for optional LLM-style extraction, where it returns an empty result."""

    name = "mock"
    is_remote = False

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        return "[]"


class GeminiLLM:
    name = "gemini"
    is_remote = True

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        load_secret_env()
        self.model = model or os.environ.get("DISPATCHVOICE_GEMINI_MODEL", "gemini-3.1-flash-lite")
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set")
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = await self._client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": key},
            json=body,
        )
        r.raise_for_status()
        data = r.json()
        parts = data["candidates"][0]["content"].get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()


class GroqLLM:
    name = "groq"
    is_remote = True

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        load_secret_env()
        self.model = model or os.environ.get("DISPATCHVOICE_GROQ_MODEL", "llama-3.3-70b-versatile")
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 400)
        r = await self._client.post(
            "https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body
        )
        r.raise_for_status()
        out = r.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()


def get_llm(backend: str | None = None, model: str | None = None) -> LLMBackend:
    """Pick a backend. 'auto' uses gemini if a key exists, else groq, else mock."""
    backend = (backend or os.environ.get("DISPATCHVOICE_LLM", "auto")).lower()
    if backend == "auto":
        load_secret_env()
        if os.environ.get("GEMINI_API_KEY"):
            backend = "gemini"
        elif os.environ.get("GROQ_API_KEY"):
            backend = "groq"
        else:
            backend = "mock"
    if backend == "gemini":
        return GeminiLLM(model)
    if backend == "groq":
        return GroqLLM(model)
    if backend in ("mock", "local", "none"):
        return MockLLM()
    raise ValueError(f"unknown LLM backend: {backend}")


def parse_json_object(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
