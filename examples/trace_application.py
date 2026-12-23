"""Trace a small, independent application without an LLM or evaluation labels."""

import argparse

from observatory.tracing import ApplicationTracer

DOCUMENTS = [
    "The support team answers questions Monday to Friday.",
    "Customers can reset their passwords using the account page.",
]


def retrieve(question):
    terms = set(question.lower().split())
    return [document for document in DOCUMENTS if terms.intersection(document.lower().split())]


def generate(documents):
    return documents[0] if documents else "I do not know."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--capture-content", action="store_true", help="Save this example's synthetic question, context and answer"
    )
    args = parser.parse_args()
    tracer = ApplicationTracer("example-app", args.url, capture_content=args.capture_content)
    try:
        question = "Where can customers reset passwords?"
        with tracer.trace("answer-question") as trace:
            trace.record_attribute("session_id", "synthetic-session")
            trace.record_attribute("correlation_id", "synthetic-correlation")
            trace.record_content("question", question)
            with trace.span("retrieval") as span:
                documents = retrieve(question)
                span.record_count(len(documents))
                span.record_attribute("retriever", "synthetic-keyword-match")
                span.record_attribute("query", question)
                span.record_attribute("document_ids", ",".join(str(index + 1) for index, _ in enumerate(documents)))
                span.record_metric("query_characters", len(question))
                span.record_metric("context_characters", len("\n".join(documents)))
                span.record_content("question", question)
                span.record_content("context", "\n".join(documents))
            with trace.span("generation") as span:
                answer = generate(documents)
                span.record_attribute("generator", "first-ranked-document")
                span.record_metric("answer_characters", len(answer))
                trace.record_content("answer", answer)
                span.record_content("answer", answer)
        print(f"Answer: {answer}")
        print(f"Trace ID: {trace.id}")
    finally:
        drained = tracer.close()
        stats = tracer.delivery_stats
        if not drained or stats["failed"] or stats["dropped"]:
            print(f"Trace delivery incomplete: {stats}")
        else:
            print("Trace delivered. Open Application traces in the dashboard.")


if __name__ == "__main__":
    main()
