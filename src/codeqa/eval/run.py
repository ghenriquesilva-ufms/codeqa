"""Run the retrieval evaluation: compare bm25 / dense / hybrid, and tune the abstention threshold on dev."""
from __future__ import annotations

import json
from collections.abc import Iterable

from ..index import CodeIndex
from ..retrieve import search
from .metrics import abstention_scores, file_hit, first_relevant_rank, summarise

MODES = ("bm25", "dense", "hybrid")


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def eval_retrieval(index: CodeIndex, questions: Iterable[dict], mode: str, k: int = 10) -> dict:
    ranks, file_hits = [], []
    for q in questions:
        if not q["answerable"]:
            continue
        chunks = [h.chunk for h in search(index, q["question"], k=k, mode=mode)]
        ranks.append(first_relevant_rank(chunks, q["expected"]))
        file_hits.append(file_hit(chunks[:5], q["expected"]))
    result = summarise(ranks)
    result["file_hit@5"] = sum(file_hits) / (len(file_hits) or 1)
    result["n"] = len(ranks)
    return result


def top_coverage(index: CodeIndex, question: str, k: int = 5) -> float:
    hits = search(index, question, k=k)
    return max((h.coverage for h in hits), default=0.0)


def tune_threshold(index: CodeIndex, dev: list[dict]) -> float:
    """Pick the coverage threshold with the best abstention F1 on the dev split."""
    cov = [top_coverage(index, q["question"]) for q in dev]
    answerable = [q["answerable"] for q in dev]
    best, best_f1 = 0.0, -1.0
    for t in [x / 20 for x in range(0, 21)]:
        f1 = abstention_scores([c >= t for c in cov], answerable)["abstain_f1"]
        keep = abstention_scores([c >= t for c in cov], answerable)["answerable_kept"]
        score = f1 + 0.5 * keep  # do not "win" by refusing everything
        if score > best_f1:
            best, best_f1 = t, score
    return best


def run_eval(index: CodeIndex, questions: list[dict], threshold: float | None = None) -> dict:
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]
    t = tune_threshold(index, dev) if threshold is None else threshold
    report: dict = {"threshold": t, "splits": {}}
    for name, qs in (("dev", dev), ("test", test)):
        cov = [top_coverage(index, q["question"]) for q in qs]
        report["splits"][name] = {
            "retrieval": {m: eval_retrieval(index, qs, m) for m in MODES},
            "abstention": abstention_scores([c >= t for c in cov], [q["answerable"] for q in qs]),
        }
    return report


def format_report(report: dict) -> str:
    lines = [f"abstention threshold (tuned on dev): {report['threshold']:.2f}"]
    for split, data in report["splits"].items():
        n = data["retrieval"]["hybrid"]["n"]
        lines += ["", f"[{split}] retrieval over {n} answerable questions",
                  f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'hit@10':>7} {'mrr':>6} {'file@5':>7}"]
        for mode, m in data["retrieval"].items():
            lines.append(f"{mode:8} {m['hit@1']:6.2f} {m['hit@3']:6.2f} {m['hit@5']:6.2f} {m['hit@10']:7.2f} "
                         f"{m['mrr']:6.2f} {m['file_hit@5']:7.2f}")
        a = data["abstention"]
        lines.append(f"abstention: precision {a['abstain_precision']:.2f}  recall {a['abstain_recall']:.2f}  "
                     f"f1 {a['abstain_f1']:.2f}  answerable kept {a['answerable_kept']:.2f}")
    return "\n".join(lines)
