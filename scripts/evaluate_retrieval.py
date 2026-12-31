"""阶段 3：校验评测集，映射证据到 chunks，比较 BM25 与向量检索。"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.bm25 import BM25Retriever
from rag.paths import active_manifest_path
from rag.retrieval import VectorRetriever

EVAL_DIR = ROOT / "eval"
RESULT_DIR = EVAL_DIR / "results"
PAGES_PATH = ROOT / "data" / "processed" / "slides_pages.jsonl"

K_VALUES = (1, 3, 5, 10)


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_validation_pages():
    """评测校验所需页面记录：优先旧版文件，缺失时读资料库 artifacts。"""
    if PAGES_PATH.is_file():
        return load_jsonl(PAGES_PATH)

    from rag.library import load_registry
    from rag.paths import state_dir

    registry = load_registry()
    pages = []
    for record in registry.get("documents", {}).values():
        if record.get("status") != "indexed" or not record.get("artifacts"):
            continue
        artifact = state_dir() / record["artifacts"] / "pages.jsonl"
        if artifact.is_file():
            pages.extend(load_jsonl(artifact))
    if not pages:
        raise FileNotFoundError(
            "找不到页面记录：请先运行 scripts/sync_library.py sync，"
            "或恢复旧版 data/processed/slides_pages.jsonl"
        )
    return pages


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def validate_eval_set():
    pages = load_validation_pages()
    pages_by_key = {(p["doc_id"], p["page"]): p for p in pages}
    questions = load_jsonl(EVAL_DIR / "questions.jsonl")
    unanswerable = load_jsonl(EVAL_DIR / "unanswerable.jsonl")

    expected_qids = {f"Q{i:02d}" for i in range(1, 31)}
    expected_uids = {f"U{i:02d}" for i in range(1, 11)}

    if len(questions) != 30 or {q.get("qid") for q in questions} != expected_qids:
        raise ValueError("questions.jsonl 必须有 Q01–Q30 共 30 条且唯一")
    if len(unanswerable) != 10 or {q.get("qid") for q in unanswerable} != expected_uids:
        raise ValueError("unanswerable.jsonl 必须有 U01–U10 共 10 条且唯一")

    evidence_count = 0
    for q in questions:
        for field in ("question", "reference_answer", "category"):
            if not isinstance(q.get(field), str) or not q[field].strip():
                raise ValueError(f"{q.get('qid')}: 缺少或为空字段 {field}")

        evidence = q.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"{q['qid']}: 没有 evidence")

        for ev in evidence:
            evidence_count += 1
            key = (ev.get("doc_id"), ev.get("page"))
            page = pages_by_key.get(key)
            if page is None:
                raise ValueError(f"{q['qid']}: 页面不存在 {key}")
            if not page["indexable"]:
                raise ValueError(f"{q['qid']}: 页面不可索引 {key}")

            raw_quote = str(ev.get("quote", ""))
            quote = normalize(raw_quote)
            if not quote or quote not in normalize(page["text"]):
                raise ValueError(
                    f"{q['qid']}: quote 不在 {key} 的清洗正文中: {raw_quote!r}"
                )

            non_ws_len = len(re.sub(r"\s+", "", raw_quote))
            if not (10 <= non_ws_len <= 60):
                raise ValueError(
                    f"{q['qid']}: quote 非空白长度 {non_ws_len} 不在 10–60: {key}"
                )

    for q in unanswerable:
        for field in ("question", "reason"):
            if not isinstance(q.get(field), str) or not q[field].strip():
                raise ValueError(f"{q.get('qid')}: 缺少或为空字段 {field}")

    print(
        f"评测集校验通过：{len(questions)} 道可回答题，"
        f"{evidence_count} 条证据，{len(unanswerable)} 道无答案题"
    )
    return pages_by_key, questions, unanswerable


def load_chunks(strategy: str):
    manifest = json.loads(active_manifest_path().read_text(encoding="utf-8"))
    meta = manifest["collections"][strategy]
    chunks = load_jsonl(ROOT / meta["chunks_file"])
    if len(chunks) != meta["count"]:
        raise ValueError(f"{strategy}: chunk 数量与 manifest 不一致")
    return chunks


def map_evidence_to_chunks(questions, chunks):
    normalized_chunk_text = [normalize(c["text"]) for c in chunks]
    mapping = {}

    for q in questions:
        per_evidence = []
        for ev in q["evidence"]:
            quote = normalize(ev["quote"])
            hits = sorted(
                c["chunk_id"]
                for c, text in zip(chunks, normalized_chunk_text)
                if c["doc_id"] == ev["doc_id"]
                and ev["page"] in c["pages"]
                and quote in text
            )
            if not hits:
                raise ValueError(
                    f"{q['qid']} 的证据没有对应 chunk：{ev['quote']!r}"
                )
            per_evidence.append(hits)
        mapping[q["qid"]] = per_evidence

    return mapping


def main():
    _, questions, unanswerable = validate_eval_set()

    strategies = ("fixed", "heading")
    evidence_by_strategy = {}

    for strategy in strategies:
        chunks = load_chunks(strategy)
        evidence_by_strategy[strategy] = map_evidence_to_chunks(
            questions, chunks
        )
        counts = Counter(
            len(per_q)
            for per_q in evidence_by_strategy[strategy].values()
        )
        print(f"[{strategy}] 每题证据数分布：{dict(sorted(counts.items()))}")

    heading_vector = VectorRetriever("heading")
    fixed_vector = VectorRetriever("fixed", model=heading_vector.model)

    retrievers = {
        ("bm25", "fixed"): BM25Retriever("fixed"),
        ("bm25", "heading"): BM25Retriever("heading"),
        ("vector", "fixed"): fixed_vector,
        ("vector", "heading"): heading_vector,
    }

    metrics_rows = []
    details = []

    for (retriever_name, strategy), retriever in retrievers.items():
        evidence_sets = evidence_by_strategy[strategy]
        recalls = {k: [] for k in K_VALUES}
        reciprocal_ranks = []

        for question in questions:
            results = retriever.search(question["question"], k=max(K_VALUES))
            retrieved_ids = [item["chunk_id"] for item in results]

            for k in K_VALUES:
                top_ids = set(retrieved_ids[:k])
                covered = sum(
                    1
                    for hits in evidence_sets[question["qid"]]
                    if top_ids.intersection(hits)
                )
                recalls[k].append(
                    covered / len(evidence_sets[question["qid"]])
                )

            first_rank = None
            for rank, chunk_id in enumerate(retrieved_ids, start=1):
                if any(
                    chunk_id in hits
                    for hits in evidence_sets[question["qid"]]
                ):
                    first_rank = rank
                    break

            reciprocal_ranks.append(
                1.0 / first_rank if first_rank is not None else 0.0
            )

            details.append(
                {
                    "retriever": retriever_name,
                    "chunking": strategy,
                    "qid": question["qid"],
                    "first_relevant_rank": first_rank,
                    "top10_chunk_ids": retrieved_ids,
                    "top10_scores": [
                        round(float(item["score"]), 6) for item in results
                    ],
                    "evidence_hits_at_10": [
                        bool(set(retrieved_ids).intersection(hits))
                        for hits in evidence_sets[question["qid"]]
                    ],
                }
            )

        row = {"retriever": retriever_name, "chunking": strategy}
        for k in K_VALUES:
            row[f"Recall@{k}"] = sum(recalls[k]) / len(questions)
        row["MRR@10"] = sum(reciprocal_ranks) / len(questions)
        metrics_rows.append(row)

        print(f"完成：{retriever_name} / {strategy}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    headers = (
        ["retriever", "chunking"]
        + [f"Recall@{k}" for k in K_VALUES]
        + ["MRR@10"]
    )

    with (RESULT_DIR / "retrieval_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(metrics_rows)

    with (RESULT_DIR / "retrieval_details.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for detail in details:
            handle.write(json.dumps(detail, ensure_ascii=False) + "\n")

    (RESULT_DIR / "gold_chunks.json").write_text(
        json.dumps(evidence_by_strategy, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "num_questions": len(questions),
        "num_unanswerable": len(unanswerable),
        "k_values": list(K_VALUES),
        "recall_definition": (
            "先对每题计算 top-k 覆盖的 evidence 条数占该题 evidence 总数的比例，"
            "再对 30 题取平均。"
        ),
        "mrr_definition": (
            "top-10 中第一条命中任意 evidence 的结果的倒数排名；没有命中记 0。"
        ),
        "metrics": metrics_rows,
    }
    (RESULT_DIR / "retrieval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== 检索指标 =====")
    print(
        f"{'retriever':<9} {'chunking':<9} "
        + " ".join(f"{'R@' + str(k):>7}" for k in K_VALUES)
        + f" {'MRR@10':>8}"
    )
    for row in metrics_rows:
        values = [row[f"Recall@{k}"] for k in K_VALUES]
        recall_cells = " ".join(f"{value:>7.4f}" for value in values)
        print(
            f"{row['retriever']:<9} {row['chunking']:<9} "
            f"{recall_cells} {row['MRR@10']:>8.4f}"
        )

    print(f"\n结果文件已写入：{RESULT_DIR}")


if __name__ == "__main__":
    main()
