"""从现有结果生成报告图表，输出到 reports/figures/。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

K_VALUES = (1, 3, 5, 10)


def load_retrieval_metrics():
    with (RESULTS / "retrieval_metrics.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_chunk_lengths(strategy):
    path = ROOT / "data" / "processed" / f"chunks_{strategy}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [len(json.loads(line)["text"]) for line in handle if line.strip()]


def load_qa_topk():
    stats = []
    for k in K_VALUES:
        path = RESULTS / f"qa_bm25_heading_top{k}.jsonl"
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        answerable = [r for r in rows if r["split"] == "answerable"]
        unanswerable = [r for r in rows if r["split"] == "unanswerable"]
        usage = [r.get("usage") or {} for r in rows]

        summary = json.loads(
            (RESULTS / f"qa_bm25_heading_top{k}_summary.json").read_text(
                encoding="utf-8"
            )
        )

        stats.append(
            {
                "k": k,
                "answerable_answered": sum(
                    r["status"] == "answered" for r in answerable
                ),
                "answerable_total": len(answerable),
                "unanswerable_abstained": sum(
                    r["status"] == "abstained" for r in unanswerable
                ),
                "unanswerable_total": len(unanswerable),
                "avg_prompt_tokens": sum(
                    u.get("prompt_tokens", 0) for u in usage
                ) / len(rows),
                "evidence_coverage": summary["evidence_coverage_at_k"],
            }
        )
    return stats


def plot_recall(metrics):
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {
        "bm25": {"heading": "o", "fixed": "s"},
        "vector": {"heading": "^", "fixed": "D"},
    }

    for row in metrics:
        retriever = row["retriever"]
        chunking = row["chunking"]
        label = ("BM25" if retriever == "bm25" else "Vector") + f" + {chunking}"
        values = [float(row[f"Recall@{k}"]) for k in K_VALUES]
        ax.plot(
            K_VALUES,
            values,
            marker=markers[retriever][chunking],
            linewidth=2,
            markersize=7,
            label=label,
        )

    ax.set_xticks(K_VALUES)
    ax.set_xlabel("top-k")
    ax.set_ylabel("Recall@k")
    ax.set_ylim(0.55, 1.0)
    ax.set_title("Retrieval quality on 30 annotated questions")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_recall_at_k.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_r1_mrr(metrics):
    labels = [
        ("BM25" if row["retriever"] == "bm25" else "Vector")
        + "\n"
        + row["chunking"]
        for row in metrics
    ]
    r1 = [float(row["Recall@1"]) for row in metrics]
    mrr = [float(row["MRR@10"]) for row in metrics]

    positions = list(range(len(metrics)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(
        [p - width / 2 for p in positions],
        r1,
        width,
        label="Recall@1",
        color="#4C78A8",
    )
    ax.bar(
        [p + width / 2 for p in positions],
        mrr,
        width,
        label="MRR@10",
        color="#F58518",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("First-hit recall and mean reciprocal rank")
    ax.legend(frameon=False)
    ax.grid(axis="y", linewidth=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_r1_mrr.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_topk_qa(stats):
    ks = [s["k"] for s in stats]
    xs = list(range(len(ks)))

    answered_rate = [
        100 * s["answerable_answered"] / s["answerable_total"] for s in stats
    ]
    refusal_rate = [
        100 * s["unanswerable_abstained"] / s["unanswerable_total"]
        for s in stats
    ]
    coverage = [100 * s["evidence_coverage"] for s in stats]
    tokens = [s["avg_prompt_tokens"] for s in stats]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.plot(xs, answered_rate, marker="o", label="Answerable: answered", color="#4C78A8")
    ax.plot(xs, refusal_rate, marker="s", label="Unanswerable: refused", color="#F58518")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("top-k")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(80, 103)
    ax.grid(alpha=0.3)
    ax.set_title("Answer / refusal rates")
    ax.annotate(
        "U03 wrongly answered",
        xy=(xs[1], refusal_rate[1]),
        xytext=(xs[1] - 0.15, 81.5),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", linewidth=0.8),
    )
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    ax = axes[1]
    ax.plot(xs, coverage, marker="o", color="#54A24B")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("top-k")
    ax.set_ylabel("Evidence coverage (%)")
    ax.set_ylim(80, 100)
    ax.grid(alpha=0.3)
    ax.set_title("Labeled evidence covered by top-k")

    ax = axes[2]
    ax.bar(xs, tokens, color="#B279A2", width=0.55)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("top-k")
    ax.set_ylabel("Average prompt tokens / call")
    ax.set_title("Context cost")
    for index, value in enumerate(tokens):
        ax.text(index, value + 50, f"{value:.0f}", ha="center", fontsize=8)

    fig.suptitle(
        "End-to-end QA trade-off: BM25 + heading (30 answerable + 10 unanswerable)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "topk_qa_tradeoff.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_chunk_lengths():
    fixed = load_chunk_lengths("fixed")
    heading = load_chunk_lengths("heading")
    bins = list(range(0, 701, 25))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(
        fixed,
        bins=bins,
        alpha=0.55,
        label=f"fixed (n={len(fixed)})",
        color="#4C78A8",
        edgecolor="white",
    )
    ax.hist(
        heading,
        bins=bins,
        alpha=0.55,
        label=f"heading (n={len(heading)})",
        color="#F58518",
        edgecolor="white",
    )
    ax.set_xlabel("Chunk length (characters, including spaces/newlines)")
    ax.set_ylabel("Number of chunks")
    ax.set_title("Chunk length distribution")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chunk_lengths_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    metrics = load_retrieval_metrics()
    qa_stats = load_qa_topk()

    plot_recall(metrics)
    plot_r1_mrr(metrics)
    plot_topk_qa(qa_stats)
    plot_chunk_lengths()

    print("已生成：")
    for name in (
        "retrieval_recall_at_k.png",
        "retrieval_r1_mrr.png",
        "topk_qa_tradeoff.png",
        "chunk_lengths_distribution.png",
    ):
        print(" -", OUT / name)


if __name__ == "__main__":
    main()