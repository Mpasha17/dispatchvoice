"""Pluggable LLM backends: gemini, groq, and a deterministic mock/local backend (zero keys)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import httpx


def load_dotenv(path: str | Path = ".env") -> None:
    """Load GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY from a local .env file if they are not already set. Never logs values."""
    p = Path(path)
    if not p.is_file():
        return
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.replace("export ", "").strip()
            v = v.strip().strip('"').strip("'")
            if k in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY") and not os.environ.get(k):
                os.environ[k] = v
    except OSError:
        pass



async def _post_with_retry(
    client: httpx.AsyncClient, url: str, *, headers: dict[str, str], json: dict[str, Any], retries: int = 3
) -> httpx.Response:
    """POST; on HTTP 429 (rate limit) wait and retry before giving up.

    Honours Retry-After / Gemini's RetryInfo delay when present, otherwise backs off 2s, 5s, 10s.
    A final 429 still raises, and the session then falls back to the deterministic policy for that turn.
    Set DISPATCHVOICE_LLM_RETRIES=0 to disable retries.
    """
    retries = int(os.environ.get("DISPATCHVOICE_LLM_RETRIES", str(retries)))
    backoff = [2.0, 5.0, 10.0, 15.0]
    for attempt in range(retries + 1):
        r = await client.post(url, headers=headers, json=json)
        if r.status_code != 429 or attempt == retries:
            return r
        wait = backoff[min(attempt, len(backoff) - 1)]
        try:
            wait = max(wait, float(r.headers.get("retry-after", "") or 0))
        except ValueError:
            pass
        try:
            for d in r.json().get("error", {}).get("details", []):
                rd = str(d.get("retryDelay", ""))
                if rd.endswith("s"):
                    wait = max(wait, float(rd[:-1]))
        except Exception:
            pass
        await asyncio.sleep(min(wait, 30.0))
    return r  # pragma: no cover


class LLMBackend(Protocol):
    name: str
    is_remote: bool

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str: ...

    async def decide(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_tokens: int = 600
    ) -> dict[str, Any]:
        """Structured agent decision (intent, actions, reply_text) constrained by the brain's JSON schema."""
        ...


class MockLLM:
    """Zero-key backend. The session's deterministic dialogue policy produces replies; this backend is
    only used for optional LLM-style extraction, where it returns an empty result."""

    name = "mock"
    is_remote = False

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        return "[]"

    async def decide(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_tokens: int = 600
    ) -> dict[str, Any]:
        raise RuntimeError("mock backend has no agentic brain; the deterministic policy decides")


class GeminiLLM:
    name = "gemini"
    is_remote = True

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        load_dotenv()
        self.model = model or os.environ.get("DISPATCHVOICE_GEMINI_MODEL", "gemini-3.1-flash-lite")
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def _generate(self, prompt: str, system: str | None, gen: dict[str, Any]) -> str:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set")
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = await _post_with_retry(
            self._client,
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": key},
            json=body,
        )
        r.raise_for_status()
        data = r.json()
        parts = data["candidates"][0]["content"].get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        return await self._generate(prompt, system, {"temperature": temperature, "maxOutputTokens": max_tokens})

    async def decide(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_tokens: int = 600
    ) -> dict[str, Any]:
        from dispatchvoice.agent.brain import DECISION_SCHEMA_GEMINI

        out = await self._generate(
            prompt,
            system,
            {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "responseSchema": DECISION_SCHEMA_GEMINI,
            },
        )
        obj = parse_json_object(out)
        if obj is None:
            raise ValueError("Gemini decision was not valid JSON")
        return obj


class GroqLLM:
    name = "groq"
    is_remote = True

    url = "https://api.groq.com/openai/v1/chat/completions"
    key_env = "GROQ_API_KEY"

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        load_dotenv()
        self.model = model or os.environ.get("DISPATCHVOICE_GROQ_MODEL", "openai/gpt-oss-20b")
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def _chat(self, prompt: str, system: str | None, extra: dict[str, Any], max_tokens: int) -> str:
        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"{self.key_env} not set")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "max_tokens": max_tokens, **extra}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 400)
        r = await _post_with_retry(
            self._client,
            self.url, headers={"Authorization": f"Bearer {key}"}, json=body
        )
        r.raise_for_status()
        out = r.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()

    async def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.3, max_tokens: int = 300) -> str:
        return await self._chat(prompt, system, {"temperature": temperature}, max_tokens)

    async def decide(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_tokens: int = 700
    ) -> dict[str, Any]:
        from dispatchvoice.agent.brain import DECISION_SCHEMA_GROQ

        fmt = {"type": "json_schema", "json_schema": {"name": "dispatch_decision", "strict": True, "schema": DECISION_SCHEMA_GROQ}}
        try:
            out = await self._chat(prompt, system, {"temperature": temperature, "response_format": fmt}, max_tokens)
        except httpx.HTTPStatusError as e:
            if e.response.status_code != 400:
                raise
            # model without strict JSON-schema support: fall back to plain JSON mode
            out = await self._chat(prompt, system, {"temperature": temperature, "response_format": {"type": "json_object"}}, max_tokens)
        obj = parse_json_object(out)
        if obj is None:
            raise ValueError("Groq decision was not valid JSON")
        return obj


class OpenRouterLLM(GroqLLM):
    """OpenRouter (OpenAI-compatible). Default model is Gemini 3.1 Flash Lite served through OpenRouter."""

    name = "openrouter"
    is_remote = True
    url = "https://openrouter.ai/api/v1/chat/completions"
    key_env = "OPENROUTER_API_KEY"

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        load_dotenv()
        self.model = model or os.environ.get("DISPATCHVOICE_OPENROUTER_MODEL", "google/gemini-3.1-flash-lite")
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)


def get_llm(backend: str | None = None, model: str | None = None) -> LLMBackend:
    """Pick a backend. 'auto' uses gemini if a key exists, else groq, else mock."""
    backend = (backend or os.environ.get("DISPATCHVOICE_LLM", "auto")).lower()
    if backend == "auto":
        load_dotenv()
        if os.environ.get("GEMINI_API_KEY"):
            backend = "gemini"
        elif os.environ.get("GROQ_API_KEY"):
            backend = "groq"
        elif os.environ.get("OPENROUTER_API_KEY"):
            backend = "openrouter"
        else:
            backend = "mock"
    if backend == "gemini":
        return GeminiLLM(model)
    if backend == "groq":
        return GroqLLM(model)
    if backend == "openrouter":
        return OpenRouterLLM(model)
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
