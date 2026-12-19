"""Провайдеры моделей. Все, кроме OpenClaw, говорят по OpenAI-совместимому протоколу со стримингом и инструментами.

stream() выдаёт события:
  ("text", str)          — кусок ответа
  ("tool_calls", list)   — модель просит вызвать инструменты (сырые dict, как пришли — Gemini требует вернуть их как есть)
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
import threading
import uuid
import queue
from pathlib import Path
from typing import Iterator

import httpx

from .config import Settings

log = logging.getLogger("jarvis.llm")


class ProviderError(Exception):
    pass


def _retry_after(resp: httpx.Response, body: str) -> float:
    """Сколько отдыхать после 429: Groq пишет «try again in 1m2.5s», Gemini — "retryDelay": "12s"."""
    if m := re.search(r"try again in (?:(\d+)m)?([\d.]+)s", body):
        return float(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5
    if m := re.search(r'"retryDelay":\s*"(\d+)', body):
        return float(m.group(1)) + 0.5
    try:
        return float(resp.headers.get("retry-after", 30))
    except ValueError:
        return 30.0


class OpenAICompat:
    supports_tools = True

    def __init__(self, name: str, base: str, key_env: str, model: str, extra: dict | None = None,
                 first_token_timeout: float = 6.0):
        self.name = name
        self.base = base.rstrip("/")
        self.key_env = key_env
        self.model = model
        self.extra = {"max_completion_tokens": 900, **(extra or {})}
        self.http = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0, read=first_token_timeout))
        self.resting_until = 0.0

    def available(self) -> bool:
        return bool(os.environ.get(self.key_env))

    def resting(self) -> bool:
        return time.time() < self.resting_until

    def stream(self, messages: list[dict], tools: list[dict] | None = None,
               cancel: threading.Event | None = None) -> Iterator[tuple[str, object]]:
        body = {"model": self.model, "messages": messages, "stream": True, **self.extra}
        if tools:
            body["tools"] = tools
        headers = {"Authorization": f"Bearer {os.environ[self.key_env]}"}
        calls: dict[int, dict] = {}
        try:
            with self.http.stream("POST", f"{self.base}/chat/completions", json=body, headers=headers) as r:
                if r.status_code != 200:
                    body = r.read()[:600].decode(errors="replace")
                    if r.status_code == 429 or r.status_code >= 500:
                        self.resting_until = time.time() + (_retry_after(r, body) if r.status_code == 429 else 20)
                    raise ProviderError(f"{self.name} HTTP {r.status_code}: {body[:300]}")
                for line in r.iter_lines():
                    if cancel is not None and cancel.is_set():
                        return
                    if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    if d.get("error"):
                        raise ProviderError(f"{self.name}: {d['error']}")
                    choice = (d.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        yield "text", delta["content"]
                    for tc in delta.get("tool_calls") or []:
                        i = tc.get("index", len(calls))
                        cur = calls.setdefault(i, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        cur["function"]["name"] += fn.get("name") or ""
                        cur["function"]["arguments"] += fn.get("arguments") or ""
                        if tc.get("extra_content"):
                            cur["extra_content"] = tc["extra_content"]
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__} {e}") from e
        if calls:
            out = []
            for i in sorted(calls):
                c = calls[i]
                c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:8]}"
                out.append(c)
            yield "tool_calls", out


class OpenClaw:
    """Агент OpenClaw через постоянный WebSocket шлюза (мост на Node). Медленнее (~3–4 с), зато без ключей
    и со всеми инструментами OpenClaw; используется как запасной мозг и для делегирования тяжёлых задач."""

    supports_tools = False
    name = "openclaw"
    resting_until = 0.0

    def resting(self) -> bool:
        return False
    BRIDGE = Path(__file__).with_name("openclaw_bridge.mjs")

    def __init__(self, model: str):
        self.model = model
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._waiters: dict[str, queue.Queue] = {}
        self.connected = False

    def available(self) -> bool:
        return self.BRIDGE.exists() and (Path.home() / ".openclaw" / "openclaw.json").exists()

    def _ensure(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                return
            self._proc = subprocess.Popen(["node", str(self.BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, text=True, bufsize=1)
            threading.Thread(target=self._reader, args=(self._proc,), daemon=True, name="openclaw-bridge").start()

    def _reader(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("ev") == "status":
                self.connected = bool(ev.get("connected"))
                continue
            q = self._waiters.get(ev.get("id", ""))
            if q:
                q.put(ev)
        self.connected = False
        for q in list(self._waiters.values()):
            q.put({"ev": "error", "message": "мост OpenClaw завершился"})

    def run(self, message: str, *, session: str, system: str = "", model: str | None = None,
            thinking: str = "off", timeout: float = 120.0, cancel: threading.Event | None = None) -> Iterator[str]:
        """Текстовые дельты ответа агента."""
        self._ensure()
        rid = str(uuid.uuid4())
        q: queue.Queue = queue.Queue()
        self._waiters[rid] = q
        params = {"message": message, "sessionKey": session, "model": model or self.model, "thinking": thinking,
                  "timeout": int(timeout), "extraSystemPrompt": system, "deliver": False}
        try:
            self._proc.stdin.write(json.dumps({"op": "agent", "id": rid, "params": params,
                                               "timeoutMs": int(timeout * 1000)}) + "\n")
            self._proc.stdin.flush()
            got_text = False
            while True:
                try:
                    ev = q.get(timeout=1.0)
                except queue.Empty:
                    if cancel is not None and cancel.is_set():
                        self._proc.stdin.write(json.dumps({"op": "abort", "id": rid}) + "\n")
                        self._proc.stdin.flush()
                        return
                    continue
                kind = ev.get("ev")
                if kind == "delta" and ev.get("delta"):
                    got_text = True
                    yield ev["delta"]
                elif kind == "final":
                    if not got_text:
                        text = _final_text(ev.get("res"))
                        if text:
                            yield text
                    return
                elif kind == "error":
                    raise ProviderError(f"openclaw: {ev.get('message')}")
        finally:
            self._waiters.pop(rid, None)

    def stream(self, messages: list[dict], tools=None, cancel=None) -> Iterator[tuple[str, object]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        dialog = [m for m in messages if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str)]
        convo = "\n".join(f"{'Пользователь' if m['role'] == 'user' else 'Джарвис'}: {m['content']}" for m in dialog[-8:-1])
        last = dialog[-1]["content"] if dialog else ""
        msg = (f"Недавний разговор:\n{convo}\n\nРеплика: {last}" if convo else last)
        for delta in self.run(msg, session="agent:main:jarvis-voice", system=system, cancel=cancel, timeout=60):
            yield "text", delta


def _final_text(res) -> str:
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        for key in ("reply", "text", "message", "content", "output", "response"):
            v = res.get(key)
            if isinstance(v, str) and v.strip():
                return v
            if isinstance(v, (dict, list)):
                t = _final_text(v)
                if t:
                    return t
        for v in res.values():
            if isinstance(v, (dict, list)):
                t = _final_text(v)
                if t:
                    return t
    if isinstance(res, list):
        return "".join(_final_text(x) for x in res)
    return ""


def build(settings: Settings, openclaw: OpenClaw) -> list:
    """Цепочка доступных провайдеров в заданном порядке."""
    t = settings.first_token_timeout
    def groq(models: list[str]) -> list:
        return [OpenAICompat(f"groq:{m.split('/')[-1]}", "https://api.groq.com/openai/v1", "GROQ_API_KEY", m,
                             {"reasoning_effort": settings.groq_reasoning}
                             if settings.groq_reasoning and "gpt-oss" in m else {}, t)
                for m in models]

    makers = {
        "groq": lambda: groq(settings.groq_models),
        "gemini": lambda: [OpenAICompat("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                                        "GEMINI_API_KEY", settings.gemini_model, {}, t)],
        "deepseek": lambda: [OpenAICompat("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY",
                                          settings.deepseek_model, {}, t)],
        "openclaw": lambda: [openclaw],
    }
    chain = []
    for name in settings.providers:
        if name.startswith("groq:"):  # одна модель Groq на своём месте в цепочке: "groq:openai/gpt-oss-120b"
            makers[name] = lambda m=name[5:]: groq([m])
        if name not in makers:
            raise ValueError(f"неизвестный провайдер: {name}")
        for p in makers[name]():
            if p.available():
                chain.append(p)
            else:
                log.info("провайдер %s пропущен: нет ключа/конфига", p.name)
    if not chain:
        raise RuntimeError("нет доступных моделей: добавьте ключ в ~/.config/jarvis/secrets.env")
    return chain
