"""命令行检索：同一个问题分别查看 heading 和 fixed 的 top-k。"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.retrieval import VectorRetriever


def main():
    parser = argparse.ArgumentParser(description="向量检索命令行测试")
    parser.add_argument(
        "query",
        nargs="?",
        default="牛顿迭代法如何求根？",
        help="要检索的问题",
    )
    parser.add_argument(
        "--strategy",
        choices=("heading", "fixed", "both"),
        default="both",
        help="使用哪套 chunks",
    )
    parser.add_argument("--k", type=int, default=3, help="返回前 k 条")
    args = parser.parse_args()

    names = (
        ["heading", "fixed"]
        if args.strategy == "both"
        else [args.strategy]
    )

    retrievers = {}
    shared_model = None
    for name in names:
        retriever = VectorRetriever(name, model=shared_model)
        shared_model = retriever.model
        retrievers[name] = retriever

    for name in names:
        print(f"\n===== {name} | top-{args.k} | {args.query} =====")
        results = retrievers[name].search(args.query, k=args.k)

        for item in results:
            if item["page_start"] == item["page_end"]:
                page_label = str(item["page_start"])
            else:
                page_label = f"{item['page_start']}-{item['page_end']}"

            titles = " / ".join(item["slide_titles"][:2])
            if len(item["slide_titles"]) > 2:
                titles += " / ..."

            preview = re.sub(r"\s+", " ", item["text"])[:150]

            print(
                f"{item['rank']}. score={item['score']:.4f} | "
                f"page {page_label} | {titles} | {item['chunk_id']}"
            )
            print(f"   {preview}")


if __name__ == "__main__":
    main()