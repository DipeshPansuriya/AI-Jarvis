"""LLM stage.

Contract: list[ChatMessage] in -> LlmReply out.
Two HTTP clients ship, both stdlib-only (urllib), both config-driven:

  openai_compatible - POST {base_url}/chat/completions. Works against
    Splash (an OpenAI-compatible local server; its base URL is a config
    value, confirmed row 2115) and against any other OpenAI-compatible
    server, including Ollama's /v1 endpoint.
  ollama_native - POST {base_url}/api/chat. Ollama's native API, with
    think:false so reasoning models stay off the voice path (ADR risk note).

base_url, model, and options are config values; no endpoint or model
name is hardcoded here.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator

from .. import egress, secrets
from .base import ChatMessage, LlmReply, StageError, ToolCall, ToolCallParseError
from .reasoning import ReasoningFilter, message_text


class LlmError(StageError):
    pass


def _short(value, limit: int = 200) -> str:
    """Truncate text echoed into errors (a response body may repeat the prompt)."""
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _clamp_timeout(configured: float, cap: float | None) -> float:
    """The configured socket timeout, lowered (never raised) to a caller's remaining deadline."""
    if cap is None:
        return configured
    return max(0.1, min(float(configured), float(cap)))


def _scrub(message: str, secret) -> str:
    """Drop the API key (and any token-shaped text) from an error line; no key = unchanged."""
    return secrets.scrub_text(message, secret) if secret is not None else message


def _body(url: str, payload: dict) -> bytes:
    """The request body. Text bound for a non-local host is secret-scrubbed first (egress)."""
    payload = egress.scrub_payload(url, payload)
    return json.dumps(payload).encode()


def _post_json(url: str, payload: dict, timeout_s: float, headers: dict | None = None) -> dict:
    data = _body(url, payload)
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    received, ok = 0, False
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            received = len(raw)
            result = json.loads(raw.decode())
            ok = True
            return result
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode()[:200]
        except Exception:
            pass  # the error body is only extra detail
        raise LlmError(f"HTTP {e.code} from {url}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        raise LlmError(f"request to {url} failed: {e}") from e
    finally:
        egress.record_egress("llm", url, sent=len(data), received=received, purpose="chat", ok=ok)


class OpenAiCompatibleLlm:
    """OpenAI Chat Completions client (Splash profile uses this)."""

    name = "openai_compatible"

    def __init__(self, cfg: dict):
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.max_tokens = int(cfg.get("max_tokens", 256))
        self.timeout_s = float(cfg.get("timeout_s", 60))
        self.api_key = cfg.get("api_key")
        # api_key_env: the NAME of the secret (env -> Keychain -> project .env, via jarvis.secrets).
        # Read at request time so building the client never needs the key and the value is never stored here.
        self.api_key_env = str(cfg.get("api_key_env") or "").strip() or None
        self.profile_name = str(cfg.get("_name") or "").strip()
        # Reasoning models must not expose their chain of thought on the
        # voice/chat path. "none" is the default (not hardcoded to a model
        # name) so the request asks for no reasoning at all; a config value
        # can still override it, and the output filter below removes any
        # reasoning that slips out regardless.
        self.reasoning_effort = cfg.get("reasoning_effort", "none")

    def _headers(self) -> tuple[dict, "secrets.Secret | str | None"]:
        """Request headers and the secret used (so errors can be scrubbed). Missing key = a plain LlmError."""
        headers = {"Content-Type": "application/json"}
        secret = None
        if self.api_key_env:
            try:
                secret = secrets.get_secret(self.api_key_env)
            except secrets.SecretError as e:
                raise LlmError(str(e)) from e
            if secret is None:
                who = f"the {self.profile_name} profile" if self.profile_name else "this LLM profile"
                raise LlmError(
                    f"{self.api_key_env} is not set, so {who} cannot run. Run `jarvis secrets set {self.api_key_env}`, "
                    f"or put it in the project .env, or export {self.api_key_env}."
                )
            headers["Authorization"] = f"Bearer {secret.reveal()}"
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            # Inline key (config value, not env): scrub it from errors too if a server echoes it back.
            secret = self.api_key
        return headers, secret

    def complete(self, messages: list[ChatMessage], tools: list[dict] | None = None,
                 timeout_s: float | None = None) -> LlmReply:
        payload = {
            "model": self.model,
            "messages": [_serialize_openai_message(m) for m in messages],
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        headers, secret = self._headers()
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, _clamp_timeout(self.timeout_s, timeout_s), headers)
        except LlmError as e:
            if secret is None:
                raise
            raise LlmError(_scrub(str(e), secret)) from None
        try:
            msg = data["choices"][0]["message"]
            # content only: reasoning_content / reasoning / thinking fields
            # are dropped, never used as a fallback when content is empty.
            text = message_text(msg)
            tool_calls = _parse_openai_tool_calls(msg.get("tool_calls"))
        except (KeyError, IndexError) as e:
            raise LlmError(f"unexpected response shape: {_short(data)}") from e
        return LlmReply(text=text.strip(), model=data.get("model", self.model), tool_calls=tool_calls)

    def stream(self, messages: list[ChatMessage]) -> Iterator[str]:
        """Yield text tokens as the server produces them (QA GAP-1).

        Plain chat only (no tools): tool results need the full reply, so
        the pipeline uses this on the tool-free path and complete() (buffered)
        on the tool-loop path. OpenAI SSE: one 'data: {...}' line per delta,
        terminated by 'data: [DONE]'. Only delta.content is yielded; any
        reasoning field or tagged/thinking block in the content is filtered
        (see stages/reasoning.py) so reasoning can never be streamed to the
        UI or TTS. A stream that ends without that marker
        (truncated/failed) raises LlmError instead of looking successful.
        """
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [_serialize_openai_message(m) for m in messages],
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        headers, secret = self._headers()
        data_out = _body(url, payload)
        req = urllib.request.Request(url, data=data_out, headers=headers, method="POST")
        filt = ReasoningFilter()
        received, finished = [0], [False]
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                saw_done = False
                for raw_line in resp:
                    received[0] += len(raw_line)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_line = line[len("data:"):].strip()
                    if data_line == "[DONE]":
                        saw_done = True
                        break
                    data = json.loads(data_line)
                    if not isinstance(data, dict):
                        raise LlmError(f"unexpected stream line from {url}: {_short(data_line)}")
                    delta = (data.get("choices") or [{}])[0].get("delta") or {}
                    # delta.content only; delta.reasoning_content /
                    # delta.reasoning / delta.thinking are ignored here.
                    content = delta.get("content")
                    if content:
                        clean = filt.feed(content)
                        if clean:
                            yield clean
                tail = filt.finish()
                if tail:
                    yield tail
                if not saw_done:
                    raise LlmError(f"stream from {url} ended without completion marker")
                finished[0] = True
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:200]
            except Exception:
                pass  # the error body is only extra detail
            raise LlmError(_scrub(f"HTTP {e.code} from {url}: {body}", secret)) from (None if secret else e)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            raise LlmError(_scrub(f"stream request to {url} failed: {e}", secret)) from (None if secret else e)
        finally:
            egress.record_egress("llm", url, sent=len(data_out), received=received[0], purpose="chat stream",
                                 ok=finished[0])


def _serialize_openai_message(m: ChatMessage) -> dict:
    """ChatMessage -> OpenAI chat/completions wire format (tool-aware)."""
    out: dict = {"role": m.role, "content": m.content}
    if m.tool_call_id is not None:
        out["tool_call_id"] = m.tool_call_id
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in m.tool_calls
        ]
    return out


def _tool_call_items(raw, label: str) -> list[tuple[int, dict]]:
    """The tool_calls array as (index, object) pairs; a bad shape is a parse error."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ToolCallParseError(f"{label} tool_calls is {type(raw).__name__}, not a list")
    items: list[tuple[int, dict]] = []
    for i, tc in enumerate(raw):
        if not isinstance(tc, dict):
            raise ToolCallParseError(
                f"{label} tool_calls[{i}] is {type(tc).__name__}, not an object"
            )
        items.append((i, tc))
    return items


def _tool_arguments(raw, label: str, index: int, name: str) -> dict:
    """One call's arguments as a dict. Undecodable JSON raises, never {} (C-FF-14).

    An Ollama build occasionally emits tool-call arguments that are not valid
    JSON; falling back to {} would have executed the tool blind. The caller
    (tools.run_tool_loop) retries once when this surfaces.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:  # some servers send "" for a zero-argument tool
            return {}
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as e:
            raise ToolCallParseError(
                f"{label} tool call {name or index!r} arguments are not valid JSON: {e}"
            ) from None
    if not isinstance(raw, dict):
        raise ToolCallParseError(
            f"{label} tool call {name or index!r} arguments are {type(raw).__name__}, not an object"
        )
    return raw


def _parse_tool_calls(raw, label: str) -> list[ToolCall]:
    """A tool_calls array (either wire shape) -> list[ToolCall]."""
    calls: list[ToolCall] = []
    for i, tc in _tool_call_items(raw, label):
        fn = tc.get("function")
        name = fn.get("name", "") if isinstance(fn, dict) else ""
        args = _tool_arguments(
            fn.get("arguments") if isinstance(fn, dict) else None, label, i, name
        )
        calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=name, arguments=args))
    return calls


def _parse_openai_tool_calls(raw: list | None) -> list[ToolCall]:
    """OpenAI tool_calls -> list[ToolCall] (arguments JSON string -> dict)."""
    return _parse_tool_calls(raw, "OpenAI")


class OllamaNativeLlm:
    """Ollama native /api/chat client (default working profile)."""

    name = "ollama_native"

    def __init__(self, cfg: dict):
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.think = bool(cfg.get("think", False))
        self.num_predict = int(cfg.get("num_predict", 256))
        self.timeout_s = float(cfg.get("timeout_s", 60))

    def complete(self, messages: list[ChatMessage], tools: list[dict] | None = None,
                 timeout_s: float | None = None) -> LlmReply:
        payload = {
            "model": self.model,
            "messages": [_serialize_ollama_message(m) for m in messages],
            "stream": False,
            "think": self.think,
            "options": {"num_predict": self.num_predict},
        }
        if tools:
            payload["tools"] = tools
        data = _post_json(f"{self.base_url}/api/chat", payload, _clamp_timeout(self.timeout_s, timeout_s))
        try:
            msg = data["message"]
            # content only: Ollama's separate "thinking" field is never read
            # and never used as a fallback when content is empty.
            text = message_text(msg)
            tool_calls = _parse_ollama_tool_calls(msg.get("tool_calls"))
        except (KeyError, TypeError) as e:
            raise LlmError(f"unexpected response shape: {_short(data)}") from e
        return LlmReply(text=text.strip(), model=data.get("model", self.model), tool_calls=tool_calls)

    def stream(self, messages: list[ChatMessage]) -> Iterator[str]:
        """Yield text tokens as the server produces them (QA GAP-1).

        Plain chat only (no tools), same contract as the OpenAI-compatible
        client: the tool-loop path uses complete(). Ollama native streaming
        is NDJSON - one JSON object per line with a message.content delta
        and done:true to terminate; an {"error": ...} line raises LlmError.
        Only message.content is streamed; a separate "thinking" field is
        never yielded, and tagged reasoning inside content is filtered
        (see stages/reasoning.py). A stream that ends without done:true
        raises LlmError (truncated).
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [_serialize_ollama_message(m) for m in messages],
            "stream": True,
            "think": self.think,
            "options": {"num_predict": self.num_predict},
        }
        data_out = _body(url, payload)
        req = urllib.request.Request(
            url, data=data_out,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        filt = ReasoningFilter()
        received, finished = [0], [False]
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                saw_done = False
                for raw_line in resp:
                    received[0] += len(raw_line)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise LlmError(f"unexpected stream line from {url}: {_short(line)}")
                    if data.get("error"):
                        raise LlmError(f"stream error from {url}: {_short(data['error'])}")
                    message = data.get("message") or {}
                    # message.thinking is deliberately not read here.
                    content = message.get("content") or ""
                    if content:
                        clean = filt.feed(content)
                        if clean:
                            yield clean
                    if data.get("done"):
                        saw_done = True
                        break
                tail = filt.finish()
                if tail:
                    yield tail
                if not saw_done:
                    raise LlmError(f"stream from {url} ended without completion marker")
                finished[0] = True
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:200]
            except Exception:
                pass  # the error body is only extra detail
            raise LlmError(f"HTTP {e.code} from {url}: {body}") from e
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            raise LlmError(f"stream request to {url} failed: {e}") from e
        finally:
            egress.record_egress("llm", url, sent=len(data_out), received=received[0], purpose="chat stream",
                                 ok=finished[0])


def _serialize_ollama_message(m: ChatMessage) -> dict:
    """ChatMessage -> Ollama native /api/chat wire format (tool-aware).

    Ollama tool results are role="tool" messages with string content; the
    tool_call_id is kept for parity with the OpenAI shape (harmless extra
    key). Assistant tool_calls carry the arguments dict natively.
    """
    out: dict = {"role": m.role, "content": m.content}
    if m.tool_call_id is not None:
        out["tool_call_id"] = m.tool_call_id
    if m.tool_calls:
        out["tool_calls"] = [
            {"function": {"name": tc.name, "arguments": tc.arguments, "index": i}}
            for i, tc in enumerate(m.tool_calls)
        ]
    return out


def _parse_ollama_tool_calls(raw: list | None) -> list[ToolCall]:
    """Ollama native tool_calls -> list[ToolCall] (arguments usually a dict).

    Structurally bad entries and undecodable argument JSON raise
    ToolCallParseError, which the tool loop retries once (C-FF-14).
    """
    return _parse_tool_calls(raw, "Ollama")