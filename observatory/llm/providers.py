"""Server-selected providers; Ollama keeps generation and evaluation local."""

import importlib.util
import json
import os
from urllib.request import Request, urlopen


def settings():
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    if provider not in {"ollama", "openai"}:
        raise ValueError("LLM_PROVIDER must be ollama or openai")
    local = provider == "ollama"
    return {
        "provider": provider,
        "generator_model": os.environ.get("GENERATOR_MODEL", "llama3.2:3b" if local else "gpt-4o-mini"),
        "judge_model": os.environ.get("JUDGE_MODEL", "llama3.2:3b" if local else "gpt-4o-mini"),
        "vision_model": os.environ.get("VISION_MODEL", "qwen2.5vl:3b" if local else "gpt-4o-mini"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL", "nomic-embed-text" if local else "text-embedding-3-small"),
    }


def _open_ollama(path, data=None, timeout=None):
    base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    body = json.dumps(data).encode() if data is not None else None
    request = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=timeout or float(os.environ.get("MODEL_TIMEOUT_SECONDS", "600")))


def ollama_request(path, data=None, timeout=None):
    with _open_ollama(path, data, timeout) as response:
        return json.load(response)


def ollama_stream(path, data):
    """Yield each JSON line of a streamed reply."""
    with _open_ollama(path, data) as response:
        for line in response:
            yield json.loads(line)


def ollama_chat_options(temperature=0, max_tokens=None):
    options = {
        "temperature": temperature,
        "num_ctx": 8192,
        "num_thread": int(os.environ.get("OLLAMA_NUM_THREADS", "4")),
    }
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    return options


def openai_client():
    from openai import OpenAI

    return OpenAI(max_retries=2, timeout=60)


def capabilities():
    config = settings()
    if config["provider"] == "openai":
        has_key = bool(os.environ.get("OPENAI_API_KEY"))
        has_openai = importlib.util.find_spec("openai") is not None
        has_judge_deps = (
            importlib.util.find_spec("ragas") is not None and importlib.util.find_spec("langchain_openai") is not None
        )
        return {
            **config,
            "generation_ready": has_key and has_openai,
            "judge_ready": has_key and has_judge_deps,
            "vision_ready": has_key and has_openai,
            "provider_status": "API key configured"
            if has_key and has_openai
            else "Set OPENAI_API_KEY"
            if not has_key
            else "Install openai package",
        }
    try:
        models = {m["name"] for m in ollama_request("/api/tags", timeout=2).get("models", [])}

        def present(name):
            return name in models or (":" not in name and name + ":latest" in models)

        missing = sorted(
            {
                config[key]
                for key in ("generator_model", "judge_model", "embedding_model", "vision_model")
                if not present(config[key])
            }
        )
        return {
            **config,
            "generation_ready": present(config["generator_model"]),
            "vision_ready": present(config["vision_model"]),
            "judge_ready": present(config["judge_model"]) and present(config["embedding_model"]),
            "provider_status": "Pull missing models: " + ", ".join(missing)
            if missing
            else "All configured local models are ready",
        }
    except (OSError, ValueError, KeyError):
        return {
            **config,
            "generation_ready": False,
            "judge_ready": False,
            "vision_ready": False,
            "provider_status": "Ollama unavailable; start it and pull the configured models",
        }


def require_provider(generation=False, judge=False):
    status = capabilities()
    if (generation and not status["generation_ready"]) or (judge and not status["judge_ready"]):
        raise ValueError(status["provider_status"] + "; check generator, judge and embedding model configuration")
