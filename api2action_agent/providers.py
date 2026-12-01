"""Multimodal tool-call adapters. Only this module handles provider wire formats."""
from __future__ import annotations

import base64
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
import socket as _socket
import ssl
from threading import Lock
import time
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from api2action_agent.context import sanitize_state, sanitize_tool_status
from api2action_agent.model import Reply

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_IDLE_CHUNK_TIMEOUT_S = 90.0
DEFAULT_MAX_ATTEMPTS = 3
RETRYABLE_HTTP_CODES = (408, 429, 500, 502, 503, 504, 529)


def _env_flag(name: str, *, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _resolve_timeout(timeout: float | None) -> float:
    if timeout is not None:
        val = float(timeout)
    else:
        env_val = os.getenv("API2ACTION_HTTP_TIMEOUT", "").strip()
        val = float(env_val) if env_val else DEFAULT_TIMEOUT_S
    if val <= 0:
        raise ValueError("HTTP timeout must be positive")
    return val


def _resolve_idle_timeout(idle_timeout: float | None, first_byte_timeout: float) -> float:
    if idle_timeout is not None:
        val = float(idle_timeout)
    else:
        env_val = os.getenv("API2ACTION_STREAM_IDLE_TIMEOUT", "").strip()
        val = float(env_val) if env_val else min(first_byte_timeout, DEFAULT_IDLE_CHUNK_TIMEOUT_S)
    if val <= 0:
        raise ValueError("Stream idle timeout must be positive")
    return val


def _resolve_reasoning_effort(reasoning_effort: str | None) -> str | None:
    raw = reasoning_effort if reasoning_effort is not None else os.getenv("API2ACTION_REASONING_EFFORT")
    if raw is None:
        return None
    clean = str(raw).strip().lower()
    return clean or None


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


def _sanitize_assistant_replay(provider: str, replay: Any) -> Any:
    """Drop non-essential reasoning text on older assistant turns to prevent O(N^2) context bloat."""
    if not isinstance(replay, dict):
        return replay
    if provider == "openai" and "reasoning_content" in replay:
        return {k: v for k, v in replay.items() if k != "reasoning_content"}
    return replay


def payload(
    provider,
    model,
    spec,
    history,
    images,
    system_prompt=None,
    tools=None,
    *,
    state_header=None,
    reasoning_effort: str | None = None,
):
    system = spec.system_prompt if system_prompt is None else system_prompt
    active_tools = spec.tools if tools is None else tools
    messages = []
    assistant_indices = [idx for idx, t in enumerate(history) if t.get("kind") == "assistant"]
    last_assistant_idx = assistant_indices[-1] if assistant_indices else -1
    for idx, turn in enumerate(history):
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
            raw_replay = turn["reply"].replay
            replay_msg = (
                _sanitize_assistant_replay(provider, raw_replay)
                if idx != last_assistant_idx
                else raw_replay
            )
            messages.append(replay_msg)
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
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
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


def _set_response_socket_timeout(response: Any, timeout_s: float) -> None:
    """Lower underlying socket read timeout after first body bytes arrive."""
    for attr_chain in (("fp", "raw", "_sock"), ("fp", "_sock"), ("_sock",)):
        obj = response
        for attr in attr_chain:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "settimeout"):
            try:
                obj.settimeout(timeout_s)
                return
            except OSError:
                return


def _force_close_response(response: Any) -> None:
    """Close both the underlying SSL/TCP socket and HTTPResponse wrapper to unblock in-flight reads."""
    for attr_chain in (("fp", "raw", "_sock"), ("fp", "_sock"), ("_sock",)):
        sock = response
        for attr in attr_chain:
            sock = getattr(sock, attr, None)
            if sock is None:
                break
        if sock is not None:
            try:
                sock.shutdown(_socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
    try:
        response.close()
    except Exception:
        pass


def _read_bytes_chunked(
    response: Any,
    check_stop: Callable[[], None],
    on_first_chunk: Callable[[], None],
    *,
    prefix: bytes = b"",
) -> bytes:
    chunks = [prefix] if prefix else []
    saw_bytes = bool(prefix)
    if saw_bytes:
        on_first_chunk()
    while True:
        check_stop()
        buf = response.read(65536)
        if not buf:
            break
        if not saw_bytes:
            saw_bytes = True
            on_first_chunk()
        chunks.append(buf if isinstance(buf, bytes) else str(buf).encode("utf-8"))
    check_stop()
    return b"".join(chunks)


def _is_sse_line(text_line: str) -> bool:
    stripped = text_line.lstrip()
    return stripped.startswith(("data:", "event:", "id:", "retry:", ":"))


def _iter_sse_lines(
    first_lines: list[bytes],
    response: Any,
    check_stop: Callable[[], None],
    on_substantive_event: Callable[[], None],
) -> Iterator[tuple[str, str]]:
    event_name = "message"
    data_lines: list[str] = []

    def process_line(raw: bytes) -> tuple[str, str] | None:
        nonlocal event_name, data_lines
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                out = (event_name, "\n".join(data_lines))
                event_name = "message"
                data_lines = []
                on_substantive_event()
                return out
            event_name = "message"
            return None
        if line.startswith(":"):
            return None
        field, sep, value = line.partition(":")
        if not sep:
            return None
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value.strip() or "message"
        elif field == "data":
            data_lines.append(value)
        return None

    for raw in first_lines:
        check_stop()
        dispatched = process_line(raw)
        if dispatched is not None:
            yield dispatched

    while True:
        check_stop()
        raw = response.readline()
        if not raw:
            break
        raw_bytes = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
        check_stop()
        dispatched = process_line(raw_bytes)
        if dispatched is not None:
            yield dispatched

    if data_lines:
        on_substantive_event()
        yield (event_name, "\n".join(data_lines))


def _assemble_openai_sse(events: Iterator[tuple[str, str]]) -> dict[str, Any]:
    role = "assistant"
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    done_seen = False
    chunk_seen = False

    for _event, raw_data in events:
        stripped = raw_data.strip()
        if not stripped:
            continue
        if stripped == "[DONE]":
            done_seen = True
            break
        chunk = json.loads(stripped)
        chunk_seen = True
        if chunk.get("error"):
            err = chunk["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"openai stream error: {msg}")
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        delta = choice.get("delta")
        is_full_msg = False
        if delta is None and isinstance(choice.get("message"), dict):
            delta = choice["message"]
            is_full_msg = True
        if not isinstance(delta, dict):
            continue
        if delta.get("role"):
            role = delta["role"]
        if delta.get("content"):
            content_chunks.append(delta["content"])
        if delta.get("reasoning_content"):
            reasoning_chunks.append(delta["reasoning_content"])
        for i, tc in enumerate(delta.get("tool_calls") or []):
            if tc.get("index") is not None:
                idx = int(tc["index"])
            elif tc.get("id"):
                idx = next(
                    (k for k, v in tool_calls_by_idx.items() if v["id"] == tc["id"]),
                    len(tool_calls_by_idx) if i > 0 or (0 in tool_calls_by_idx and tool_calls_by_idx[0]["id"]) else 0,
                )
            else:
                idx = max(tool_calls_by_idx) if tool_calls_by_idx else 0
            slot = tool_calls_by_idx.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("type"):
                slot["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] = fn["name"] if is_full_msg else (slot["function"]["name"] + fn["name"])
            if fn.get("arguments"):
                slot["function"]["arguments"] = (
                    fn["arguments"] if is_full_msg else (slot["function"]["arguments"] + fn["arguments"])
                )

    if not chunk_seen:
        raise RemoteDisconnected("empty OpenAI SSE stream")
    ordered_tools = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    for tc in ordered_tools:
        if not tc["id"]:
            tc["id"] = f"call_{uuid4().hex[:24]}"
        if not tc["function"]["arguments"].strip():
            tc["function"]["arguments"] = "{}"

    if finish_reason is None:
        if done_seen and (content_chunks or ordered_tools):
            finish_reason = "tool_calls" if ordered_tools else "stop"
        else:
            raise RemoteDisconnected("incomplete OpenAI SSE stream")

    message: dict[str, Any] = {"role": role, "content": "".join(content_chunks)}
    if reasoning_chunks:
        message["reasoning_content"] = "".join(reasoning_chunks)
    if ordered_tools:
        message["tool_calls"] = ordered_tools
    body: dict[str, Any] = {"choices": [{"finish_reason": finish_reason, "message": message}]}
    if usage:
        body["usage"] = usage
    return body


def _assemble_claude_sse(events: Iterator[tuple[str, str]]) -> dict[str, Any]:
    blocks_by_idx: dict[int, dict[str, Any]] = {}
    json_bufs: dict[int, list[str]] = {}
    stop_reason: str | None = None
    input_tokens = 0
    output_tokens = 0
    message_stopped = False
    chunk_seen = False

    for event_name, raw_data in events:
        stripped = raw_data.strip()
        if not stripped or stripped == "[DONE]":
            continue
        ev = json.loads(stripped)
        ev_type = ev.get("type") or event_name
        if ev_type == "ping":
            continue
        if ev_type == "error":
            err = ev.get("error") or {}
            err_type = err.get("type", "") if isinstance(err, dict) else ""
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            if err_type in ("overloaded_error", "api_error"):
                raise RemoteDisconnected(f"claude stream {err_type}: {msg}")
            raise RuntimeError(f"claude stream error ({err_type or 'error'}): {msg}")
        chunk_seen = True
        if ev_type == "message_start":
            u = (ev.get("message") or {}).get("usage") or {}
            input_tokens = int(u.get("input_tokens", 0) or 0)
            output_tokens = int(u.get("output_tokens", output_tokens) or output_tokens)
        elif ev_type == "content_block_start":
            idx = int(ev.get("index", len(blocks_by_idx)))
            blk = dict(ev.get("content_block") or {})
            blocks_by_idx[idx] = blk
            if blk.get("type") == "tool_use":
                json_bufs[idx] = []
        elif ev_type == "content_block_delta":
            idx = int(ev.get("index", 0))
            delta = ev.get("delta") or {}
            dtype = delta.get("type")
            blk = blocks_by_idx.setdefault(idx, {"type": "text", "text": ""})
            if dtype == "text_delta":
                blk["text"] = blk.get("text", "") + delta.get("text", "")
            elif dtype == "thinking_delta":
                blk["thinking"] = blk.get("thinking", "") + delta.get("thinking", "")
            elif dtype == "signature_delta":
                blk["signature"] = blk.get("signature", "") + delta.get("signature", "")
            elif dtype == "input_json_delta":
                json_bufs.setdefault(idx, []).append(delta.get("partial_json", ""))
        elif ev_type == "message_delta":
            d = ev.get("delta") or {}
            if d.get("stop_reason"):
                stop_reason = d["stop_reason"]
            u = ev.get("usage") or {}
            if u.get("input_tokens") is not None:
                input_tokens = int(u["input_tokens"] or 0)
            if u.get("output_tokens") is not None:
                output_tokens = int(u["output_tokens"] or 0)
        elif ev_type == "message_stop":
            message_stopped = True
            break

    if not chunk_seen or (stop_reason is None and not message_stopped):
        raise RemoteDisconnected("incomplete Claude SSE stream")

    content: list[dict[str, Any]] = []
    for idx in sorted(blocks_by_idx):
        blk = blocks_by_idx[idx]
        if blk.get("type") == "tool_use" and idx in json_bufs:
            raw_json = "".join(json_bufs[idx]).strip()
            if raw_json:
                blk["input"] = json.loads(raw_json)
            elif "input" not in blk or blk["input"] is None:
                blk["input"] = {}
        content.append(blk)

    return {
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def _assemble_gemini_sse(events: Iterator[tuple[str, str]]) -> dict[str, Any]:
    role = "model"
    parts: list[dict[str, Any]] = []
    finish_reason: str | None = None
    usage_metadata: dict[str, Any] | None = None
    chunk_seen = False

    for _event, raw_data in events:
        stripped = raw_data.strip()
        if not stripped or stripped == "[DONE]":
            continue
        chunk = json.loads(stripped)
        if "error" in chunk and chunk["error"]:
            err = chunk["error"]
            code = err.get("code") if isinstance(err, dict) else None
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            if code in RETRYABLE_HTTP_CODES:
                raise RemoteDisconnected(f"gemini stream {code}: {msg}")
            raise RuntimeError(f"gemini stream error: {msg}")
        chunk_seen = True
        if isinstance(chunk.get("usageMetadata"), dict):
            usage_metadata = chunk["usageMetadata"]
        cands = chunk.get("candidates") or []
        if not cands:
            continue
        cand = cands[0]
        if cand.get("finishReason"):
            finish_reason = cand["finishReason"]
        content = cand.get("content") or {}
        if content.get("role"):
            role = content["role"]
        for part in content.get("parts") or []:
            part_copy = dict(part)
            if (
                parts
                and "text" in part_copy
                and set(part_copy.keys()) <= {"text", "thought", "thoughtSignature"}
                and "text" in parts[-1]
                and set(parts[-1].keys()) <= {"text", "thought"}
                and bool(parts[-1].get("thought")) == bool(part_copy.get("thought"))
            ):
                parts[-1]["text"] += part_copy["text"]
                if "thoughtSignature" in part_copy:
                    parts[-1]["thoughtSignature"] = part_copy["thoughtSignature"]
            else:
                parts.append(part_copy)

    if not chunk_seen or finish_reason is None:
        raise RemoteDisconnected("incomplete Gemini SSE stream")

    body: dict[str, Any] = {
        "candidates": [{"content": {"role": role, "parts": parts}, "finishReason": finish_reason}]
    }
    if usage_metadata:
        body["usageMetadata"] = usage_metadata
    return body


def _read_provider_response(
    provider: str,
    response: Any,
    *,
    stream: bool,
    idle_timeout: float,
    check_stop: Callable[[], None],
    mark_progress: Callable[[], None],
) -> Reply:
    switched_timeout = False

    def on_substantive_progress() -> None:
        nonlocal switched_timeout
        mark_progress()
        if not switched_timeout:
            switched_timeout = True
            _set_response_socket_timeout(response, idle_timeout)

    headers = getattr(response, "headers", None)
    ctype = (headers.get("Content-Type", "") if headers is not None and hasattr(headers, "get") else "").lower()
    if not stream or "application/json" in ctype:
        raw_bytes = _read_bytes_chunked(response, check_stop, on_substantive_progress)
        return parse(provider, json.loads(raw_bytes.decode("utf-8")))

    buffered_lines: list[bytes] = []
    if hasattr(response, "readline"):
        while True:
            check_stop()
            first = response.readline()
            if not first:
                break
            first_bytes = first if isinstance(first, bytes) else str(first).encode("utf-8")
            buffered_lines.append(first_bytes)
            decoded = first_bytes.decode("utf-8", errors="replace")
            if not decoded.strip():
                continue
            if not _is_sse_line(decoded) and decoded.lstrip().startswith("{"):
                raw_bytes = _read_bytes_chunked(
                    response,
                    check_stop,
                    on_substantive_progress,
                    prefix=b"".join(buffered_lines),
                )
                return parse(provider, json.loads(raw_bytes.decode("utf-8")))
            break
    else:
        raw_bytes = _read_bytes_chunked(response, check_stop, on_substantive_progress)
        return parse(provider, json.loads(raw_bytes.decode("utf-8")))

    sse_iter = _iter_sse_lines(buffered_lines, response, check_stop, on_substantive_progress)
    if provider == "openai":
        assembled = _assemble_openai_sse(sse_iter)
    elif provider == "claude":
        assembled = _assemble_claude_sse(sse_iter)
    else:
        assembled = _assemble_gemini_sse(sse_iter)
    return parse(provider, assembled)


def _read_http_error_detail(exc: HTTPError) -> str:
    try:
        raw = exc.read(4096)
    except Exception:
        return ""
    if not raw:
        return ""
    text = (raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)).strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            msg = parsed["error"].get("message")
            if msg:
                return str(msg).strip()[:300]
    except Exception:
        pass
    return " ".join(text.split())[:300]


def _is_connect_timeout(exc: BaseException) -> bool:
    return isinstance(exc, URLError) and isinstance(getattr(exc, "reason", None), TimeoutError)


class Model:
    def __init__(
        self,
        provider,
        model,
        *,
        api_key=None,
        base_url=None,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        stream: bool | None = None,
        reasoning_effort: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        self.provider, self.model = provider, model
        self.timeout = _resolve_timeout(timeout)
        self.idle_timeout = _resolve_idle_timeout(idle_timeout, self.timeout)
        self.stream = _env_flag("API2ACTION_STREAM", default=True) if stream is None else bool(stream)
        self.reasoning_effort = _resolve_reasoning_effort(reasoning_effort)
        self._should_stop = should_stop
        self.max_attempts = max(1, int(max_attempts))
        self._active_lock = Lock()
        self._active_response: Any = None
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
            self.stream_url = self.url
            self.headers["Authorization"] = "Bearer " + key
        elif provider == "claude":
            self.url = base + "/v1/messages"
            self.stream_url = self.url
            self.headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        else:
            quoted_model = quote(model, safe="")
            self.url = base + "/models/" + quoted_model + ":generateContent"
            self.stream_url = base + "/models/" + quoted_model + ":streamGenerateContent?alt=sse"
            self.headers["x-goog-api-key"] = key

    def on_request(self, data):
        """Hook for inspecting the provider body before transport."""

    def should_stop(self) -> bool:
        """Override or pass `should_stop=` to abort in-flight streaming or retry sleeps."""
        return bool(self._should_stop and self._should_stop())

    def abort(self) -> None:
        """Immediately close any in-flight HTTP socket so a blocked `read()` wakes up at once."""
        with self._active_lock:
            resp = self._active_response
            self._active_response = None
        if resp is not None:
            _force_close_response(resp)

    def _check_stop(self) -> None:
        if self.should_stop():
            raise ValueError("任务已停止")

    def _sleep_with_stop(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while True:
            self._check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.1, remaining))

    def _build_http_request(
        self,
        data: dict[str, Any],
        *,
        use_stream: bool,
        include_stream_options: bool,
        include_reasoning_effort: bool,
    ) -> Request:
        wire_data = data
        if self.provider == "openai" and not include_reasoning_effort and "reasoning_effort" in data:
            wire_data = {k: v for k, v in data.items() if k != "reasoning_effort"}
        if not use_stream:
            return Request(self.url, data=dump(wire_data).encode("utf-8"), headers=dict(self.headers), method="POST")
        if self.provider == "openai":
            wire_body = dict(wire_data, stream=True)
            if include_stream_options:
                wire_body["stream_options"] = {"include_usage": True}
        elif self.provider == "claude":
            wire_body = dict(wire_data, stream=True)
        else:
            wire_body = wire_data
        headers = {**self.headers, "Accept": "text/event-stream"}
        return Request(self.stream_url, data=dump(wire_body).encode("utf-8"), headers=headers, method="POST")

    def respond(self, spec, history, images, *, system_prompt=None, tools=None, state_header=None):
        data = payload(
            self.provider,
            self.model,
            spec,
            history,
            images,
            system_prompt=system_prompt,
            tools=tools,
            state_header=state_header,
            reasoning_effort=self.reasoning_effort,
        )
        self.on_request(data)
        include_stream_options = True
        include_reasoning_effort = bool(self.reasoning_effort)
        attempt = 0
        while attempt < self.max_attempts:
            self._check_stop()
            req = self._build_http_request(
                data,
                use_stream=self.stream,
                include_stream_options=include_stream_options,
                include_reasoning_effort=include_reasoning_effort,
            )
            saw_body_progress = False

            def mark_progress() -> None:
                nonlocal saw_body_progress
                saw_body_progress = True

            try:
                with urlopen(req, timeout=self.timeout) as response:
                    with self._active_lock:
                        self._active_response = response
                    if self.should_stop():
                        _force_close_response(response)
                        raise ValueError("任务已停止")
                    try:
                        return _read_provider_response(
                            self.provider,
                            response,
                            stream=self.stream,
                            idle_timeout=self.idle_timeout,
                            check_stop=self._check_stop,
                            mark_progress=mark_progress,
                        )
                    finally:
                        with self._active_lock:
                            if self._active_response is response:
                                self._active_response = None
            except ValueError:
                raise
            except HTTPError as exc:
                detail = _read_http_error_detail(exc)
                if self.provider == "openai" and exc.code == 400:
                    if self.stream and include_stream_options and "stream_options" in detail:
                        include_stream_options = False
                        continue
                    if include_reasoning_effort and "reasoning_effort" in detail:
                        include_reasoning_effort = False
                        continue
                if exc.code not in RETRYABLE_HTTP_CODES or attempt == self.max_attempts - 1:
                    suffix = f" ({detail})" if detail else ""
                    raise RuntimeError(f"{self.provider} API HTTP {exc.code}: {exc.reason}{suffix}") from exc
            except TimeoutError as exc:
                self._check_stop()
                if not saw_body_progress:
                    raise TimeoutError(
                        f"Model API timed out after {self.timeout:g}s waiting for initial response "
                        f"({self.provider}:{self.model}). Increase --timeout / API2ACTION_HTTP_TIMEOUT "
                        "or lower API2ACTION_REASONING_EFFORT."
                    ) from exc
                if attempt == self.max_attempts - 1:
                    raise
            except (URLError, RemoteDisconnected, IncompleteRead, ConnectionError, ssl.SSLError, OSError) as exc:
                self._check_stop()
                if isinstance(exc, TimeoutError) and not _is_connect_timeout(exc) and not saw_body_progress:
                    raise
                if attempt == self.max_attempts - 1:
                    raise
            attempt += 1
            self._sleep_with_stop(2 ** (attempt - 1))
