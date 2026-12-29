"""Speed, usage and answer-quality signals derived from one application trace."""

import re

CHAT_PROJECT = "document-chat"
DOES_NOT_KNOW = re.compile(r"\bi (?:do not|don['\u2019]t) know\b", re.I)


def cited_numbers(answer, sources):
    """Source numbers such as [2] that the answer cites and that exist."""
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)} & set(range(1, sources + 1)))


def _label(value):
    # PostgreSQL text cannot hold NUL characters or lone surrogates.
    return value and value.encode("utf-8", "replace").decode().replace("\0", "")


def _tokens(value):
    return value if value is None else min(value, 2**53)


def _step_ms(spans, prefix):
    """Total time in the outermost spans whose name starts with prefix."""
    inside, total = set(), None
    for span in spans:
        if span["parent_id"] in inside:
            inside.add(span["id"])
        elif span["name"].lower().startswith(prefix):
            inside.add(span["id"])
            total = (total or 0) + span["duration_ms"]
    return total


def _tokens_per_second(attempt):
    output, total, ttft = (attempt.get(key) for key in ("output_tokens", "latency_ms", "ttft_ms"))
    if not output or total is None or ttft is None or total <= ttft:
        return None
    return output * 1000 / (total - ttft)


def trace_signals(trace):
    """Signals are None when the trace lacks the data. Answer checks cover document chat only."""
    attempt = (trace.get("model_attempts") or [{}])[-1]
    finish = attempt.get("finish_reason")
    errors = [span.get("error_type") for span in trace["spans"] if span["status"] == "ERROR"]
    signals = {
        "model": _label(attempt.get("model")),
        "ttft_ms": attempt.get("ttft_ms"),
        "tokens_per_second": _tokens_per_second(attempt),
        "input_tokens": _tokens(attempt.get("input_tokens")),
        "output_tokens": _tokens(attempt.get("output_tokens")),
        "search_ms": _step_ms(trace["spans"], "retriev"),
        "answer_ms": _step_ms(trace["spans"], "generat"),
        "cut_off": None if finish is None else finish == "length",
        # The innermost failing span is recorded last.
        "error_type": _label((errors or [None])[-1]) or "Unknown" if trace["status"] == "ERROR" else None,
    }
    answer = trace.get("content", {}).get("answer")
    if trace["project"] == CHAT_PROJECT and trace["status"] == "OK" and answer is not None:
        candidates = trace.get("retrieval_candidates", [])
        unknown = bool(DOES_NOT_KNOW.search(answer))
        signals["unknown"] = unknown
        signals["uncited"] = not unknown and not cited_numbers(answer, len(candidates))
        signals["match_score"] = max((c["score"] for c in candidates if c.get("score") is not None), default=None)
    return signals
