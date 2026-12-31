"""评测 BM25、向量、RRF 与 rerank 的检索效果（heading 切块）。

对比：
1. BM25 单路基线；
2. 向量单路基线；
3. BM25 + 向量多路召回后只用 RRF 排序；
4. BM25 top-20 后 rerank（只验证 rerank 的增益）；
5. 向量 top-20 后 rerank（只验证向量 + rerank）；
6. BM25 + 向量多路召回 + rerank（完整方案）。

检索指标沿用 evaluate_retrieval.py 的口径：Recall@1/3/5/10 与 MRR@10。
另外报告“候选池证据覆盖率”：多路召回的候选池即使 Recall@20 很高，
也不能直接和基线的 Recall@5 比较，因此单独列出。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_retrieval import (  # noqa: E402
    RESULT_DIR,
    load_chunks,
    map_evidence_to_chunks,
    validate_eval_set,
)
from rag.bm25 import BM25Retriever  # noqa: E402
from rag.hybrid import (  # noqa: E402
    DEFAULT_RECALL_K,
    DEFAULT_RERANK_K,
    DEFAULT_RRF_K,
    RERANKER_MODEL,
    HybridRerankRetriever,
)

K_VALUES = (1, 3, 5, 10)

METHODS = (
    (
        "bm25_baseline",
        "BM25 单路 top-10",
        "baseline",
    ),
    (
        "vector_baseline",
        "BGE 向量单路 top-10",
        "baseline",
    ),
    (
        "rrf_only",
        "BM25/BGE 各 top-20 → RRF 排序 top-10（不 rerank）",
        "fusion",
    ),
    (
        "bm25_rerank",
        "BM25 top-20 → rerank top-10",
        "rerank",
    ),
    (
        "vector_rerank",
        "BGE top-20 → rerank top-10",
        "rerank",
    ),
    (
        "hybrid_rerank",
        "BM25/BGE 各 top-20 → RRF → rerank top-10",
        "hybrid",
    ),
)

CSV_FIELDS = (
    ["method", "description", "avg_candidates", "candidate_pool_recall"]
    + [f"Recall@{k}" for k in K_VALUES]
    + ["MRR@10"]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多路召回与 rerank 检索评测")
    parser.add_argument(
        "--recall-k", type=int, default=DEFAULT_RECALL_K, help="每路召回数量"
    )
    parser.add_argument(
        "--rerank-k",
        type=int,
        default=DEFAULT_RERANK_K,
        help="RRF 后保留的重排候选数",
    )
    parser.add_argument(
        "--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF 平滑常数"
    )
    parser.add_argument(
        "--rerank-model",
        default=RERANKER_MODEL,
        help="CrossEncoder 模型名或本地路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅评测前 N 题（0 表示全部 30 题，仅用于冒烟测试）",
    )
    return parser.parse_args()


def recall_for_ids(ids: list[str], evidence_sets: list[list[str]]) -> float:
    """返回 top-k 覆盖的标注证据条数占该题证据总数的比例。"""
    top = set(ids)
    covered = sum(1 for hits in evidence_sets if top.intersection(hits))
    return covered / len(evidence_sets)


def mrr_for_ids(ids: list[str], evidence_sets: list[list[str]]) -> float:
    """第一条命中任意标注证据的排名倒数；top-10 内未命中记 0。"""
    for rank, chunk_id in enumerate(ids[:10], start=1):
        if any(chunk_id in hits for hits in evidence_sets):
            return 1.0 / rank
    return 0.0


def to_ids(entries: list[dict]) -> list[str]:
    return [entry["chunk"]["chunk_id"] for entry in entries]


def build_rankings(
    question: str,
    bm25: BM25Retriever,
    hybrid: HybridRerankRetriever,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """返回：各方法的最终 top-10、候选池、候选池对应条目。

    对完整 hybrid 只调用一次 _recall/_rerank，然后从已打分的候选里筛选
    BM25-only / 向量-only 的消融子集，避免同一批候选被重复送进 CrossEncoder。
    默认 recall_k=20、rerank_k=40 时两路并集最多 40 条，不会被截断。
    """
    bm25_top10 = bm25.search(question, k=10)
    vector_top10 = hybrid.vector.search(question, k=10)

    candidates = hybrid._recall(question)
    ranked = hybrid._rerank(question, candidates)
    bm25_ranked = [entry for entry in ranked if "bm25" in entry["ranks"]]
    vector_ranked = [entry for entry in ranked if "vector" in entry["ranks"]]

    rankings = {
        "bm25_baseline": [item["chunk_id"] for item in bm25_top10],
        "vector_baseline": [item["chunk_id"] for item in vector_top10],
        "rrf_only": to_ids(candidates[:10]),
        "bm25_rerank": to_ids(bm25_ranked[:10]),
        "vector_rerank": to_ids(vector_ranked[:10]),
        "hybrid_rerank": to_ids(ranked[:10]),
    }
    candidate_pools = {
        "bm25_baseline": rankings["bm25_baseline"],
        "vector_baseline": rankings["vector_baseline"],
        "rrf_only": to_ids(candidates),
        "bm25_rerank": to_ids(bm25_ranked),
        "vector_rerank": to_ids(vector_ranked),
        "hybrid_rerank": to_ids(candidates),
    }

    # 详情文件保留每条候选的可解释字段，方便定位 rerank 把谁排上来了。
    def compact(entry: dict) -> dict:
        return {
            "chunk_id": entry["chunk"]["chunk_id"],
            "rerank_score": round(float(entry["rerank_score"]), 6),
            "rrf_score": round(float(entry["rrf_score"]), 8),
            "recall_ranks": entry["ranks"],
            "recall_sources": sorted(entry["ranks"]),
        }

    ranked_details = {
        "rrf_only": [compact(entry) for entry in candidates[:10]],
        "bm25_rerank": [compact(entry) for entry in bm25_ranked[:10]],
        "vector_rerank": [compact(entry) for entry in vector_ranked[:10]],
        "hybrid_rerank": [compact(entry) for entry in ranked[:10]],
    }
    return rankings, candidate_pools, ranked_details


def main() -> None:
    args = parse_args()
    if args.limit < 0:
        raise SystemExit("--limit 不能小于 0")
    if min(args.recall_k, args.rerank_k, args.rrf_k) <= 0:
        raise SystemExit("--recall-k / --rerank-k / --rrf-k 必须大于 0")
    if 2 * args.recall_k > args.rerank_k:
        print(
            "提示：两路并集最多 2 × recall_k = "
            f"{2 * args.recall_k} 条，超过 rerank_k={args.rerank_k}；"
            "多出的候选会被 RRF 截断，消融候选池也不再等于单路完整的 top-recall-k。"
        )

    _, questions, _ = validate_eval_set()
    if args.limit:
        questions = questions[: args.limit]
        print(f"[冒烟模式] 仅评测前 {len(questions)} 题，结果不能当作正式指标。")

    chunks = load_chunks("heading")
    evidence_by_qid = map_evidence_to_chunks(questions, chunks)

    load_started = time.perf_counter()
    bm25 = BM25Retriever("heading")
    hybrid = HybridRerankRetriever(
        "heading",
        recall_k=args.recall_k,
        rerank_k=args.rerank_k,
        rrf_k=args.rrf_k,
        reranker_model=args.rerank_model,
    )
    print(
        f"检索器与 reranker 已加载，耗时 {time.perf_counter() - load_started:.1f}s；"
        f"模型：{args.rerank_model}"
    )

    metric_fields = [f"Recall@{k}" for k in K_VALUES] + ["MRR@10"]
    per_method_metrics: dict[str, dict[str, list[float]]] = {
        name: {field: [] for field in metric_fields} for name, _, _ in METHODS
    }
    per_method_avg_candidates: dict[str, list[int]] = {name: [] for name, _, _ in METHODS}
    per_method_pool_recall: dict[str, list[float]] = {name: [] for name, _, _ in METHODS}
    details: list[dict] = []

    rerank_started = time.perf_counter()
    for question_index, question in enumerate(questions, start=1):
        qid = question["qid"]
        evidence_sets = evidence_by_qid[qid]
        rankings, pools, ranked_details = build_rankings(
            question["question"], bm25, hybrid
        )

        for method, _, _ in METHODS:
            top_ids = rankings[method]
            candidate_ids = pools[method]
            pool_recall = recall_for_ids(candidate_ids, evidence_sets)
            per_method_avg_candidates[method].append(len(candidate_ids))
            per_method_pool_recall[method].append(pool_recall)
            metrics = per_method_metrics[method]
            for k in K_VALUES:
                metrics[f"Recall@{k}"].append(
                    recall_for_ids(top_ids[:k], evidence_sets)
                )
            metrics["MRR@10"].append(mrr_for_ids(top_ids, evidence_sets))

            details.append(
                {
                    "method": method,
                    "qid": qid,
                    "question": question["question"],
                    "candidate_count": len(candidate_ids),
                    "candidate_pool_recall": round(pool_recall, 6),
                    "first_relevant_rank": next(
                        (
                            rank
                            for rank, chunk_id in enumerate(top_ids[:10], start=1)
                            if any(chunk_id in hits for hits in evidence_sets)
                        ),
                        None,
                    ),
                    "top10_chunk_ids": top_ids,
                    "top10_details": ranked_details.get(method, []),
                }
            )

        print(
            f"[{question_index:02d}/{len(questions)}] {qid} "
            f"BM25 R@5={per_method_metrics['bm25_baseline']['Recall@5'][-1]:.2f} "
            f"hybrid R@5={per_method_metrics['hybrid_rerank']['Recall@5'][-1]:.2f} "
            f"pool={len(pools['hybrid_rerank'])}"
        )

    rerank_seconds = time.perf_counter() - rerank_started
    n_questions = len(questions)

    rows = []
    for name, description, _ in METHODS:
        metrics = per_method_metrics[name]
        row = {
            "method": name,
            "description": description,
            "avg_candidates": round(
                sum(per_method_avg_candidates[name]) / n_questions, 2
            ),
            "candidate_pool_recall": round(
                sum(per_method_pool_recall[name]) / n_questions, 4
            ),
        }
        for field, values in metrics.items():
            row[field] = round(sum(values) / len(values), 4)
        rows.append(row)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "hybrid_retrieval_smoke" if args.limit else "hybrid_retrieval"
    metrics_path = RESULT_DIR / f"{prefix}_metrics.csv"
    summary_path = RESULT_DIR / f"{prefix}_summary.json"
    details_path = RESULT_DIR / f"{prefix}_details.jsonl"

    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with details_path.open("w", encoding="utf-8") as handle:
        for record in details:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    baseline = next(row for row in rows if row["method"] == "bm25_baseline")
    deltas = {}
    for row in rows:
        if row["method"] == "bm25_baseline":
            continue
        deltas[row["method"]] = {
            field: round(row[field] - baseline[field], 4)
            for field in [f"Recall@{k}" for k in K_VALUES] + ["MRR@10"]
        }

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "num_questions": n_questions,
        "chunking": "heading",
        "recall_k_per_route": args.recall_k,
        "rerank_k": args.rerank_k,
        "rrf_k": args.rrf_k,
        "rerank_model": args.rerank_model,
        "elapsed_seconds": round(rerank_seconds, 1),
        "limit": args.limit or None,
        "metrics": rows,
        "deltas_vs_bm25_baseline": deltas,
        "notes": [
            "候选池证据覆盖率（candidate_pool_recall）为候选池覆盖的标注证据比例；"
            "基线的候选池等于其 top-10，rerank 方案的候选池为召回池，不能与最终 Recall@5 混比。",
            "Recall@k 与 MRR@10 均按 evaluate_retrieval.py 的 30 题、67 条证据口径计算。",
            "rrf_only 与 bm25_rerank、vector_rerank 均复用同一批已打分候选；"
            "默认 recall_k=20、rerank_k=40 时两路并集不会被截断。",
            "题目同时用于先前主设置选择与本次方法比较，结果仅为原型级比较，"
            "不是统计显著性结论，也不能代表 held-out 泛化。",
        ],
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== 多路召回 / rerank 检索评测 =====")
    header = f"{'method':<16} {'avg_cand':>8} {'pool_R':>7} " + " ".join(
        f"{'R@' + str(k):>7}" for k in K_VALUES
    ) + f" {'MRR@10':>8}"
    print(header)
    for row in rows:
        cells = " ".join(f"{row[f'Recall@{k}']:>7.4f}" for k in K_VALUES)
        print(
            f"{row['method']:<16} {row['avg_candidates']:>8.1f} "
            f"{row['candidate_pool_recall']:>7.4f} {cells} "
            f"{row['MRR@10']:>8.4f}"
        )

    print(f"\n候选与 rerank 评测耗时：{rerank_seconds:.1f}s")
    print(f"指标：{metrics_path}")
    print(f"汇总：{summary_path}")
    print(f"逐题明细：{details_path}")


if __name__ == "__main__":
    main()
