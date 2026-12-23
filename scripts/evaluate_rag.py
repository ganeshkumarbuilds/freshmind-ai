"""Compare keyword and hybrid retrieval on exactly the same frozen questions."""

import json
from time import perf_counter

from backend.app.config import Settings
from backend.app.copilot import Context, route
from backend.app.db import Database
from backend.app.knowledge import Embedder, retrieve
from scripts.rag_benchmark import KNOWLEDGE, ROUTING, VERSION


def score(rows, k):
    n = len(rows)
    return dict(
        denominator=n,
        recall_at_k=sum(bool(x["rank"]) for x in rows) / n,
        precision_at_k=sum(x["matches"] / k for x in rows) / n,
        mrr=sum(1 / x["rank"] if x["rank"] else 0 for x in rows) / n,
        hit_rate=sum(bool(x["rank"]) for x in rows) / n,
        mean_latency_ms=sum(x["latency_ms"] for x in rows) / n,
    )


def main():
    settings = Settings()
    db = Database(settings)
    embedder = Embedder(settings)
    output = {
        "benchmark": VERSION,
        "top_k": settings.rag_top_k,
        "retrieval": {},
        "routing": [],
    }
    try:
        with db.sessions() as session:
            for mode in ("keyword", "hybrid"):
                rows = []
                for i, (question, expected) in enumerate(KNOWLEDGE):
                    started = perf_counter()
                    evidence, actual = retrieve(
                        session,
                        question,
                        settings.rag_top_k,
                        embedder,
                        keyword_only=mode == "keyword",
                    )
                    matches = [
                        j for j, c in enumerate(evidence, 1) if c["source"] == expected
                    ]
                    rows.append(
                        dict(
                            id=i + 1,
                            question=question,
                            expected=expected,
                            rank=matches[0] if matches else None,
                            matches=len(matches),
                            method=actual,
                            latency_ms=(perf_counter() - started) * 1000,
                            sources=[c["source"] for c in evidence],
                            citation_ids=[c["id"] for c in evidence],
                        )
                    )
                output["retrieval"][mode] = dict(
                    all=score(rows, settings.rag_top_k),
                    holdout=score(rows[-10:], settings.rag_top_k),
                    rows=rows,
                )
            for question, expected in ROUTING:
                actual = route(question, Context()).operation
                output["routing"].append(
                    dict(
                        question=question,
                        expected=expected,
                        actual=actual,
                        correct=expected == actual,
                    )
                )
        output["routing_accuracy"] = sum(r["correct"] for r in output["routing"]) / len(
            ROUTING
        )
        print(json.dumps(output))
    finally:
        db.close()


if __name__ == "__main__":
    main()
