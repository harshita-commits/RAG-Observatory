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
    parser.add_argument("--capture-content", action="store_true", help="Save this example's synthetic question, context and answer")
    args = parser.parse_args()
    tracer = ApplicationTracer("example-app", args.url, capture_content=args.capture_content)
    try:
        question = "Where can customers reset passwords?"
        with tracer.trace("answer-question") as trace:
            with trace.span("retrieval") as span:
                documents = retrieve(question)
                span.record_count(len(documents))
                span.record_content("question", question)
                span.record_content("context", "\n".join(documents))
            with trace.span("generation") as span:
                answer = generate(documents)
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
