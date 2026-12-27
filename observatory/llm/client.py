"""Model calls for document chat: embeddings, image descriptions and streamed answers."""

import base64
import logging
import os
import time
from contextlib import contextmanager
from urllib.error import HTTPError

from ..errors import UnavailableError
from .providers import ollama_request, ollama_stream, settings

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH = 32
VISION_ATTEMPTS = 3
VISION_RETRY_SECONDS = 15
VISION_MAX_TOKENS = 2000


@contextmanager
def _model_call(model):
    try:
        yield
    except Exception as exc:
        # Exception text can contain request data, so report only its type or HTTP status.
        reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        raise UnavailableError(
            f"Model {model} could not be used ({reason}); check that it is running and pulled"
        ) from exc


def _openai():
    from openai import OpenAI

    return OpenAI(max_retries=2, timeout=60)


def embed(texts, purpose):
    """Embed texts; purpose is "document" when indexing and "query" when searching."""
    config = settings()
    model = config["embedding_model"]
    vectors = []
    with _model_call(model):
        for start in range(0, len(texts), EMBEDDING_BATCH):
            batch = texts[start : start + EMBEDDING_BATCH]
            if config["provider"] == "ollama":
                if "nomic" in model:
                    batch = [f"search_{purpose}: {text}" for text in batch]
                reply = ollama_request("/api/embed", {"model": model, "input": batch, "truncate": True})
                vectors += reply["embeddings"]
            else:
                reply = _openai().embeddings.create(model=model, input=batch, dimensions=EMBEDDING_DIMENSIONS)
                vectors += [item.embedding for item in reply.data]
    if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
        raise ValueError(f"{model} must produce {EMBEDDING_DIMENSIONS}-dimensional embeddings")
    return vectors


def _ollama_vision(model, prompt, encoded):
    request = {
        "model": model,
        "prompt": prompt,
        "images": [encoded],
        "stream": False,
        "options": {"temperature": 0, "num_predict": VISION_MAX_TOKENS},
    }
    for attempt in range(1, VISION_ATTEMPTS + 1):
        try:
            return ollama_request("/api/generate", request)["response"]
        except OSError as exc:
            # Ollama's runner can crash when memory is short; it reloads on the next request.
            if attempt == VISION_ATTEMPTS or (isinstance(exc, HTTPError) and exc.code < 500):
                raise
            logger.warning("Vision request failed (%s); retrying", type(exc).__name__)
            time.sleep(VISION_RETRY_SECONDS)


def describe_image(prompt, image):
    config = settings()
    model = config["vision_model"]
    encoded = base64.b64encode(image).decode()
    with _model_call(model):
        if config["provider"] == "ollama":
            return _ollama_vision(model, prompt, encoded).strip()
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]
        reply = _openai().chat.completions.create(
            model=model, temperature=0, max_tokens=VISION_MAX_TOKENS, messages=[{"role": "user", "content": content}]
        )
        return (reply.choices[0].message.content or "").strip()


def stream_chat(messages, usage):
    """Yield answer text as it is generated, filling `usage` when the model reports it."""
    config = settings()
    model = config["generator_model"]
    usage.update(provider=config["provider"], model=model)
    with _model_call(model):
        if config["provider"] == "ollama":
            options = {
                "temperature": 0.1,
                "num_ctx": 8192,
                "num_thread": int(os.environ.get("OLLAMA_NUM_THREADS", "4")),
            }
            for part in ollama_stream("/api/chat", {"model": model, "messages": messages, "options": options}):
                if part.get("error"):
                    raise RuntimeError("Ollama stopped generating")
                if part["message"]["content"]:
                    yield part["message"]["content"]
                if part["done"]:
                    usage.update(
                        input_tokens=part.get("prompt_eval_count"),
                        output_tokens=part.get("eval_count"),
                        finish_reason=part.get("done_reason"),
                    )
            return
        stream = _openai().chat.completions.create(
            model=model, temperature=0.1, messages=messages, stream=True, stream_options={"include_usage": True}
        )
        for part in stream:
            if part.usage:
                usage.update(input_tokens=part.usage.prompt_tokens, output_tokens=part.usage.completion_tokens)
            if part.choices:
                if part.choices[0].finish_reason:
                    usage["finish_reason"] = part.choices[0].finish_reason
                if part.choices[0].delta.content:
                    yield part.choices[0].delta.content
