"""Multimodal tool-call adapters. Only this module handles provider wire formats."""
from __future__ import annotations

import base64
import json
import os
from http.client import RemoteDisconnected
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from api2action_agent.context import sanitize_state, sanitize_tool_status
from api2action_agent.model import Reply


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def blocks(provider, obs, images):
    def text(value):
        return {"text": value} if provider == "gemini" else {"type": "text", "text": value}

    if not obs:
        return []
    if obs["id"] not in images:
        return [text("[历史图像已省略: " + ", ".join(obs["paths"]) + "]")]
    parts = []
    for view in images[obs["id"]]:
        b64 = base64.b64encode(view.jpeg_bytes).decode("ascii")
        parts.append(text(f"obs_{obs['id']} {view.name}"))
        if provider == "openai":
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
        elif provider == "claude":
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        else:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
    return parts


def _user_message(provider, text, parts):
    if provider == "gemini":
        return {"role": "user", "parts": [{"text": text}, *parts]}
    return {"role": "user", "content": [{"type": "text", "text": text}, *parts]}


def _append_state_header(provider, messages, state_header):
    """Attach dynamic [TaskState] to the latest message so system_prompt stays static for caching."""
    if not state_header:
        return
    if not messages:
        messages.append(_user_message(provider, state_header, []))
        return
    last = messages[-1]
    if provider == "gemini" and last.get("role") == "user" and isinstance(last.get("parts"), list):
        last["parts"] = [*last["parts"], {"text": state_header}]
    elif provider in ("openai", "claude") and last.get("role") == "user" and isinstance(last.get("content"), list):
        last["content"] = [*last["content"], {"type": "text", "text": state_header}]
    else:
        messages.append(_user_message(provider, state_header, []))


def payload(provider, model, spec, history, images, system_prompt=None, tools=None, *, state_header=None):
    system = spec.system_prompt if system_prompt is None else system_prompt
    active_tools = spec.tools if tools is None else tools
    messages = []
    for turn in history:
        kind = turn["kind"]
        if kind == "user":
            clean_state = sanitize_state(turn.get("state"))
            txt = turn["text"] + "\nState: " + dump(clean_state)
            parts = blocks(provider, turn["obs"], images)
            messages.append(_user_message(provider, txt, parts))
        elif kind == "harness":
            parts = blocks(provider, turn.get("obs"), images)
            messages.append(_user_message(provider, turn["text"], parts))
        else:
            messages.append(turn["reply"].replay)
            results = turn["results"]
            if not results:
                continue
            bundle, pictures = [], []
            for r in results:
                status = sanitize_tool_status(r["name"], r["status"])
                parts = blocks(provider, r["obs"], images)
                if provider == "openai":
                    messages.append({"role": "tool", "tool_call_id": r["id"], "content": dump(status)})
                elif provider == "claude":
                    bundle.append({"type": "tool_result", "tool_use_id": r["id"], "is_error": not status["ok"],
                                   "content": [{"type": "text", "text": dump(status)}, *parts]})
                else:
                    response = {"name": r["name"], "response": status}
                    if r.get("wire_id"):
                        response["id"] = r["wire_id"]
                    bundle.append({"functionResponse": response})
                pictures.extend(parts)
            if provider == "gemini":
                messages.append({"role": "user", "parts": bundle + pictures})
            elif provider == "claude" or pictures:
                messages.append({"role": "user", "content": bundle if provider == "claude" else pictures})
    _append_state_header(provider, messages, state_header)
    defs = [{"name": t.name, "description": t.description} for t in active_tools]
    if provider == "openai":
        body = dict(model=model, messages=[{"role": "system", "content": system}, *messages])
        if active_tools:
            body["tools"] = [{"type": "function", "function": dict(d, parameters=t.parameters)}
                             for d, t in zip(defs, active_tools)]
        return body
    if provider == "claude":
        body = dict(model=model, max_tokens=2048, system=system, messages=messages)
        if active_tools:
            body["tools"] = [dict(d, input_schema=t.parameters) for d, t in zip(defs, active_tools)]
        return body
    body = dict(systemInstruction={"parts": [{"text": system}]}, contents=messages)
    if active_tools:
        body["tools"] = [{"functionDeclarations": [dict(d, parametersJsonSchema=t.parameters)
                                                   for d, t in zip(defs, active_tools)]}]
    return body


def _parse_usage(provider, body):
    if provider == "openai":
        u = body.get("usage")
        if isinstance(u, dict):
            inp = int(u.get("prompt_tokens", 0) or 0)
            out = int(u.get("completion_tokens", 0) or 0)
            tot = int(u.get("total_tokens", inp + out) or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
    elif provider == "claude":
        u = body.get("usage")
        if isinstance(u, dict):
            inp = int(u.get("input_tokens", 0) or 0)
            out = int(u.get("output_tokens", 0) or 0)
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    else:
        u = body.get("usageMetadata")
        if isinstance(u, dict):
            inp = int(u.get("promptTokenCount", 0) or 0)
            out = int(u.get("candidatesTokenCount", 0) or 0)
            tot = int(u.get("totalTokenCount", inp + out) or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
    return None


def parse(provider, body):
    calls = []
    if provider == "openai":
        choice = body["choices"][0]
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            raise ValueError("incomplete model response")
        raw = choice["message"]
        msg = {k: v for k, v in raw.items() if k in ("role", "content", "tool_calls", "reasoning_content")}
        text = msg.get("content") or ""
        for c in msg.get("tool_calls") or []:
            f = c["function"]
            calls.append(dict(id=c["id"], name=f["name"], args=json.loads(f["arguments"])))
    elif provider == "claude":
        if body.get("stop_reason") not in ("tool_use", "end_turn", "stop_sequence"):
            raise ValueError("incomplete Claude response")
        parts = body["content"]
        msg = {"role": "assistant", "content": parts}
        text = "\n".join(p["text"] for p in parts if p["type"] == "text")
        calls = [dict(id=p["id"], name=p["name"], args=p["input"]) for p in parts if p["type"] == "tool_use"]
    else:
        candidate = body["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise ValueError("incomplete Gemini response")
        msg = candidate["content"]
        text = "\n".join(p["text"] for p in msg["parts"] if "text" in p and not p.get("thought"))
        for p in msg["parts"]:
            if "functionCall" in p:
                f = p["functionCall"]
                calls.append(dict(id=f.get("id") or uuid4().hex, wire_id=f.get("id"),
                                  name=f["name"], args=f.get("args", {})))
    ids = [c["id"] for c in calls]
    if len(set(ids)) != len(ids) or not all(ids) or not (text.strip() or calls):
        raise ValueError("empty response or invalid tool call IDs")
    return Reply(text, calls, msg, usage=_parse_usage(provider, body))


class Model:
    def __init__(self, provider, model, *, api_key=None, base_url=None):
        self.provider, self.model = provider, model
        var, base = {
            "openai": ("OPENAI", "https://api.openai.com/v1"),
            "claude": ("ANTHROPIC", "https://api.anthropic.com"),
            "gemini": ("GEMINI", "https://generativelanguage.googleapis.com/v1beta"),
        }[provider]
        key = api_key or os.getenv(var + "_API_KEY")
        if not key or not model:
            raise ValueError(f"configure {var}_API_KEY and --model or API2ACTION_MODEL")
        base = (base_url or os.getenv(var + "_BASE_URL", base)).rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if provider == "openai":
            self.url = base + "/chat/completions"
            self.headers["Authorization"] = "Bearer " + key
        elif provider == "claude":
            self.url = base + "/v1/messages"
            self.headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        else:
            self.url = base + "/models/" + quote(model, safe="") + ":generateContent"
            self.headers["x-goog-api-key"] = key

    def on_request(self, data):
        """Hook for inspecting the provider body before transport."""

    def respond(self, spec, history, images, *, system_prompt=None, tools=None, state_header=None):
        data = payload(self.provider, self.model, spec, history, images,
                       system_prompt=system_prompt, tools=tools, state_header=state_header)
        self.on_request(data)
        req = Request(self.url, data=dump(data).encode(), headers=self.headers, method="POST")
        for attempt in range(4):
            try:
                with urlopen(req, timeout=90) as response:
                    return parse(self.provider, json.load(response))
            except HTTPError as exc:
                if exc.code not in (502, 503, 504) or attempt == 3:
                    raise RuntimeError(f"{self.provider} API HTTP {exc.code}: {exc.reason}") from exc
            except (URLError, TimeoutError, RemoteDisconnected):
                if attempt == 3:
                    raise
            time.sleep(2 ** attempt)
