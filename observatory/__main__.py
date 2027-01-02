import argparse
import getpass
import json
import os
import sys

from .limits import SPLITS, STRATEGIES


def use_utf8_console():
    # MLflow prints Unicode run links when ending a run. Windows pipe defaults
    # such as cp1252 cannot encode those symbols and can otherwise fail a job
    # after its metrics/artifacts have already been saved.
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def add_run_options(parser):
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--ragas", action="store_true")
    parser.add_argument("--dataset", help="Path to a labeled custom benchmark JSON")


def build_parser():
    parser = argparse.ArgumentParser(description="RAG Observatory: offline experiments, live RAGAS, MLflow tracing")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run three credential-free retrieval experiments on dev only")
    demo.set_defaults(split="dev", mode="offline", mlflow=False, ragas=False, dataset=None)
    serve = sub.add_parser("serve", help="Open the local observability dashboard")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("worker", help="Run queued uploads and experiments; the dashboard needs one running")
    user = sub.add_parser("user", help="Create a dashboard user or reset their password")
    user.add_argument("email")
    user.add_argument("--remove", action="store_true", help="Delete the user, their sessions and API keys")
    user.add_argument("--admin", action=argparse.BooleanOptionalAction, help="Let the user see everyone's traces")
    add_run_options(sub.add_parser("sweep", help="Run a reproducible retrieval ablation"))
    run = sub.add_parser("run", help="Run a single configuration, including final held-out evaluation")
    run.add_argument("--strategy", choices=STRATEGIES, default="bm25")
    run.add_argument("--top-k", type=int, default=3)
    add_run_options(run)
    ingest = sub.add_parser("ingest", help="Parse supported document formats into an unlabeled benchmark JSON")
    ingest.add_argument("--documents", required=True, help="Folder to scan recursively")
    ingest.add_argument("--output", required=True, help="New JSON filename; never overwrites existing files")
    ingest.add_argument("--chunk-words", type=int, default=300)
    ingest.add_argument("--overlap-words", type=int, default=50)
    comparison = sub.add_parser("compare")
    comparison.add_argument("baseline")
    comparison.add_argument("candidate")
    return parser


def run_ingest(args):
    from .evaluation.benchmark import import_documents

    data = import_documents(args.documents, args.output, args.chunk_words, args.overlap_words)
    print(f"Imported {len(data['documents'])} chunks into {args.output}. Add labeled cases before running experiments.")


def manage_user(database, args):
    from .storage.users import Users

    if args.remove:
        Users(database).remove(args.email)
        print(f"Removed {args.email}")
        return
    if args.admin is not None:
        Users(database).set_admin(args.email, args.admin)
        print(f"{args.email} is {'now' if args.admin else 'no longer'} an admin")
        return
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        raise SystemExit("The passwords do not match")
    Users(database).set_password(args.email, password)
    print(f"{args.email} can sign in")


def configurations(args):
    if args.command == "demo":
        return [("tfidf", 1), ("bm25", 3), ("rrf", 3)]
    if args.command == "run":
        return [(args.strategy, args.top_k)]
    from .evaluation.benchmark import load

    size = len(load(args.dataset)["documents"])
    return [(strategy, k) for strategy in STRATEGIES for k in (1, 3, 5) if k <= size]


def run_experiments(store, args):
    from .evaluation.experiment import run_experiment

    failed = False
    for strategy, k in configurations(args):
        run = run_experiment(
            store,
            strategy,
            k,
            args.split,
            args.mode,
            use_mlflow=args.mlflow,
            use_ragas=args.ragas,
            dataset_path=args.dataset,
        )
        print(json.dumps({key: run[key] for key in ("id", "config", "status", "summary", "gates")}, indent=2))
        failed |= run["status"] == "FAILED" or not all(g["passed"] for g in run["gates"].values())
    # Demo intentionally includes weak baselines. Other commands are useful as CI gates.
    if failed and args.command != "demo":
        raise SystemExit(1)


def main():
    use_utf8_console()
    args = build_parser().parse_args()
    if args.command == "ingest":
        run_ingest(args)
        return
    from .storage.database import ROOT, Database
    from .storage.results import Store

    database, files = Database(), ROOT / "artifacts" / "documents"
    store = Store(database)
    if args.command == "serve":
        from .api.app import serve

        serve(database, files, args.port)
    elif args.command == "worker":
        from .storage.documents import DocumentStore
        from .worker.jobs import Worker

        print("Worker started", flush=True)
        Worker(store, DocumentStore(database, files)).run()
    elif args.command == "user":
        manage_user(database, args)
    elif args.command == "compare":
        from .evaluation.experiment import compare

        print(json.dumps(compare(store, args.baseline, args.candidate), indent=2))
    else:
        run_experiments(store, args)


if __name__ == "__main__":
    main()
