"""Provider-specific multimodal transport with a common plain-text result."""
import base64
from dataclasses import dataclass
import ipaddress
import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

TEMPERATURE = 0
SEED = 1103
MAX_TOKENS = 800

CHAT_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
KEYS = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "local": "CONTACT_READOUT_LOCAL_API_KEY",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The endpoint and receiving provider are fixed for a run.
        return None


def local_endpoint(url):
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("A local base URL must be an HTTP(S) loopback URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("A local base URL cannot contain credentials, query or fragment")
    if parts.hostname != "localhost":
        try:
            is_loopback = ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            raise ValueError("The local backend accepts only loopback hosts")
    # Accessing port also validates malformed or out-of-range ports.
    _ = parts.port
    path = parts.path.rstrip("/")
    return url.rstrip("/") if path.endswith("/chat/completions") else url.rstrip("/") + "/chat/completions"


@dataclass(frozen=True)
class Answer:
    status: str
    transcript: str | None = None
    response: bytes = b""
    http_status: int | None = None
    finish_reason: str | None = None
    model: str | None = None
    usage: dict | None = None
    request_id: str | None = None
    redacted_response: bool = False


@dataclass(frozen=True)
class Backend:
    name: str
    model: str
    endpoint: str

    def payload(self, prompt, image):
        encoded = base64.b64encode(image).decode("ascii")
        if self.name == "gemini":
            return {
                "contents": [{"role": "user", "parts": [
                    {"text": prompt}, {"inlineData": {"mimeType": "image/png", "data": encoded}},
                ]}],
                "generationConfig": {
                    "temperature": TEMPERATURE, "seed": SEED, "maxOutputTokens": MAX_TOKENS,
                },
            }
        token_field = "max_completion_tokens" if self.name == "openai" else "max_tokens"
        return {
            "model": self.model, "temperature": TEMPERATURE, "seed": SEED,
            token_field: MAX_TOKENS, "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
            ]}],
        }

    def credential(self):
        key_name = KEYS[self.name]
        credential = os.environ.get(key_name, "").strip()
        if self.name != "local" and not credential:
            raise ValueError(f"Set {key_name} in the environment before sending requests")
        return credential

    def decode(self, document):
        if self.name == "gemini":
            candidate = document["candidates"][0]
            parts = candidate.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought", False))
            return text, candidate.get("finishReason"), document.get("modelVersion"), document.get("usageMetadata"), "STOP"
        choice = document["choices"][0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if part.get("type") == "text")
        return content, choice.get("finish_reason"), document.get("model"), document.get("usage"), "stop"

    def send(self, body, timeout):
        credential = self.credential()
        headers = {"Content-Type": "application/json"}
        if credential:
            if self.name == "gemini":
                headers["x-goog-api-key"] = credential
            else:
                headers["Authorization"] = f"Bearer {credential}"
        opener = build_opener(ProxyHandler({}), NoRedirect())
        request = Request(self.endpoint, body, headers, method="POST")
        try:
            with opener.open(request, timeout=timeout) as reply:
                response = reply.read()
                http_status = reply.status
                request_id = reply.headers.get("x-request-id")
        except HTTPError as error:
            with error:
                response = error.read()
                http_status = error.code
                request_id = error.headers.get("x-request-id")
        except (OSError, TimeoutError):
            return Answer("transport_error")

        # Keep credentials out of receipts even when a server echoes a request header.
        secret = credential.encode()
        redacted = bool(secret and secret in response)
        if redacted:
            response = response.replace(secret, b"[REDACTED]")
        if secret and request_id and credential in request_id:
            request_id = "[REDACTED]"
        fields = dict(response=response, http_status=http_status, request_id=request_id,
                      redacted_response=redacted)
        if not 200 <= http_status < 300:
            return Answer("http_error", **fields)
        try:
            text, finish_reason, model, usage, success = self.decode(json.loads(response))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return Answer("invalid_response", **fields)
        if not isinstance(text, str):
            return Answer("invalid_response", **fields)
        status = "ok" if finish_reason == success and text.strip() else "incomplete"
        return Answer(status, text, finish_reason=finish_reason, model=model, usage=usage, **fields)


def make_backend(name, model, base_url=None):
    if name not in KEYS:
        raise ValueError(f"Unknown backend {name!r}")
    if not model or not model.strip():
        raise ValueError("A model name is required for a provider backend")
    if base_url is not None and name != "local":
        raise ValueError("A custom base URL is only supported by the local backend")
    if name == "local":
        endpoint = local_endpoint(base_url or "http://127.0.0.1:11459/v1")
    elif name == "gemini":
        model = model.removeprefix("models/")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
            raise ValueError("Expected an official Gemini model ID")
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    else:
        endpoint = CHAT_URLS[name]
    return Backend(name, model, endpoint)
