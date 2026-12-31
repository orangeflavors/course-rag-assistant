"""批量运行问答评测：30 道可回答 + 10 道无答案，保存回答与自动统计。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.bm25 import BM25Retriever
from rag.generate import AnswerGenerator
from rag.hybrid import HybridRerankRetriever
from rag.retrieval import VectorRetriever

EVAL_DIR = ROOT / "eval"
RESULT_DIR = EVAL_DIR / "results"
GOLD_PATH = RESULT_DIR / "gold_chunks.json"


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="批量问答评测")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--method", choices=("bm25", "vector", "hybrid"), default="bm25"
    )
    parser.add_argument(
        "--strategy", choices=("heading", "fixed"), default="heading"
    )
    args = parser.parse_args()

    if args.method == "hybrid" and args.strategy != "heading":
        parser.error("--method hybrid 目前只支持 --strategy heading")

    questions = load_jsonl(EVAL_DIR / "questions.jsonl")
    unanswerable = load_jsonl(EVAL_DIR / "unanswerable.jsonl")

    if not GOLD_PATH.exists():
        raise SystemExit(
            "缺少 eval/results/gold_chunks.json，请先运行 scripts/evaluate_retrieval.py"
        )
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))[args.strategy]

    if args.method == "hybrid":
        retriever = HybridRerankRetriever("heading")
    elif args.method == "bm25":
        retriever = BM25Retriever(args.strategy)
    else:
        retriever = VectorRetriever(args.strategy)

    generator = AnswerGenerator()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / f"qa_{args.method}_{args.strategy}_top{args.k}.jsonl"
    summary_path = RESULT_DIR / f"qa_{args.method}_{args.strategy}_top{args.k}_summary.json"

    items = (
        [("answerable", q) for q in questions]
        + [("unanswerable", q) for q in unanswerable]
    )

    records = []

    with out_path.open("w", encoding="utf-8") as handle:
        for index, (split, item) in enumerate(items, start=1):
            contexts = retriever.search(item["question"], k=args.k)
            result = generator.generate(item["question"], contexts)

            record = {
                "qid": item["qid"],
                "split": split,
                "question": item["question"],
                "reference_answer": item.get("reference_answer", ""),
                "reason": item.get("reason", ""),
                "answer": result["answer"],
                "status": result["status"],
                "insufficient": result["insufficient"],
                "cited_ids": result["cited_ids"],
                "invalid_citations": result["invalid_citations"],
                "grounded": result["grounded"],
                "raw_answer": result["raw_answer"],
                "model": result["model"],
                "num_contexts": result["num_contexts"],
                "finish_reason": result.get("finish_reason"),
                "usage": result.get("usage"),
                "retrieved": [
                    {
                        "rank": rank,
                        "chunk_id": context["chunk_id"],
                        "score": float(context["score"]),
                        "source": context["source"],
                        "pages": context["pages"],
                        "slide_titles": context["slide_titles"],
                        "text": context["text"],
                        "rerank_score": context.get("rerank_score"),
                        "rrf_score": context.get("rrf_score"),
                        "recall_sources": context.get("recall_sources"),
                        "recall_ranks": context.get("recall_ranks"),
                    }
                    for rank, context in enumerate(contexts, start=1)
                ],
            }

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            records.append(record)

            print(
                f"[{index:02d}/{len(items)}] {item['qid']} {split:<11} "
                f"{result['status']} cited={result['cited_ids']}"
            )

    answerable_records = [r for r in records if r["split"] == "answerable"]
    unanswerable_records = [r for r in records if r["split"] == "unanswerable"]

    ans_status = Counter(r["status"] for r in answerable_records)
    unans_status = Counter(r["status"] for r in unanswerable_records)

    citations_total = 0
    citations_supported = 0

    for r in answerable_records:
        if r["status"] != "answered":
            continue
        gold_sets = [set(hits) for hits in gold[r["qid"]]]
        for cited_id in r["cited_ids"]:
            chunk_id = r["retrieved"][cited_id - 1]["chunk_id"]
            citations_total += 1
            if any(chunk_id in gold_set for gold_set in gold_sets):
                citations_supported += 1

    coverage = []
    for r in answerable_records:
        gold_sets = gold[r["qid"]]
        top_ids = {c["chunk_id"] for c in r["retrieved"]}
        covered = sum(
            1 for hits in gold_sets if top_ids.intersection(hits)
        )
        coverage.append(covered / len(gold_sets))

    answerable_failed = [
        r["qid"] for r in answerable_records if r["status"] != "answered"
    ]
    truncated = [
        r["qid"] for r in records if r.get("finish_reason") == "length"
    ]
    unanswerable_answered = [
        r["qid"]
        for r in unanswerable_records
        if r["status"] == "answered"
    ]

    summary = {
        "method": args.method,
        "strategy": args.strategy,
        "k": args.k,
        "num_answerable": len(answerable_records),
        "num_unanswerable": len(unanswerable_records),
        "answerable_status": dict(ans_status),
        "unanswerable_status": dict(unans_status),
        "answerable_not_answered": answerable_failed,
        "unanswerable_wrongly_answered": unanswerable_answered,
        "answered_citations_supported_by_gold": citations_supported,
        "answered_citations_total": citations_total,
        "evidence_coverage_at_k": (
            sum(coverage) / len(coverage) if coverage else 0.0
        ),
        "finish_reason_length": truncated,
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== 自动统计 =====")
    print("可回答题状态：", dict(ans_status))
    print("无答案题状态：", dict(unans_status))

    if citations_total:
        print(
            "回答中引用的块属于金标准的比例："
            f"{citations_supported}/{citations_total} = "
            f"{citations_supported / citations_total:.4f}"
        )

    print(
        f"可回答题的证据覆盖率@top{args.k}："
        f"{summary['evidence_coverage_at_k']:.4f}"
    )
    print("可回答题未正常回答：", answerable_failed or "无")
    print("无答案题却给出了带引用的回答：", unanswerable_answered or "无")
    print("finish_reason=length 的题：", truncated or "无")
    print(f"\n逐题结果：{out_path}")
    print(f"汇总：{summary_path}")


if __name__ == "__main__":
    main()
