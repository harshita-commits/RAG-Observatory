"""Exact lookup of numbered parts such as "figure 9" or "claim 1", which embeddings barely tell apart."""

import re

KINDS = {"fig": r"fig(?:ure|s|ures)?", "table": r"tables?", "claim": r"claims?"}
QUESTION = re.compile(r"\b(fig|table|claim)(?:ure)?s?\b\.?\s*(\d+)", re.I)
MAIN_CLAIM = re.compile(r"\b(?:main|first|independent|broadest)\s+claims?\b", re.I)
PATENT = re.compile(r"\bpatents?\b", re.I)
CLAIM = re.compile(r"\bclaims?\b", re.I)
CLAIM_SECTION = r"(?:^|[^a-z])(?:what\s+is\s+claimed\s+is|we\s+claim|claims)\s*:"
# Cosine similarity is at most 1, so any mention outranks none and a stated claim outranks a cited one.
MENTION_BOOST, REPEAT_BOOST, STATEMENT_BOOST = 2.0, 0.02, 5.0


def find_references(question):
    """Return numbered references or an unnumbered patent claims section."""
    found = {(kind.lower(), int(number)) for kind, number in QUESTION.findall(question)}
    if MAIN_CLAIM.search(question):
        found.add(("claim", 1))
    elif PATENT.search(question) and CLAIM.search(question) and not any(kind == "claim" for kind, _ in found):
        found.add(("claim_section", 0))
    return found


def mention_pattern(references):
    """Pattern valid in both Python and PostgreSQL."""
    parts = [
        rf"(?:^|[^a-z]){KINDS[kind]}\.?\s*{number}(?![0-9])" for kind, number in sorted(references) if kind in KINDS
    ]
    parts += [_statement(number) for kind, number in sorted(references) if kind == "claim"]
    if ("claim_section", 0) in references:
        parts.append(CLAIM_SECTION)
    return "|".join(f"(?:{part})" for part in parts)


def _statement(number):
    # Patents state a claim as "1. A device ..." and cite it elsewhere as "of claim 1".
    return rf"(?:^|[.:;\]]\s+){number}\.\s+(?:An?|The)\s"


def states_claim(text, references):
    for kind, number in references:
        if kind == "claim" and re.search(_statement(number), text, re.I):
            return True
        if kind == "claim_section" and re.search(CLAIM_SECTION, text, re.I):
            return True
    return False


def reference_boost(text, references):
    """Added to cosine similarity when ordering chunks."""
    body = text.split("\n", 1)[-1]  # the first line is the citation
    if states_claim(body, references):
        return STATEMENT_BOOST
    mentions = len(re.findall(mention_pattern(references), body, re.I))
    return MENTION_BOOST + REPEAT_BOOST * min(mentions, 4) if mentions else 0.0
