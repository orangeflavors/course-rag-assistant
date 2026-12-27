"""命令行问答：检索 -> 受约束生成 -> 显示引用来源。"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.bm25 import BM25Retriever
from rag.generate import AnswerGenerator
from rag.retrieval import VectorRetriever


def main():
    parser = argparse.ArgumentParser(description="课程资料问答")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument(
        "--method", choices=("bm25", "vector"), default="bm25"
    )
    parser.add_argument(
        "--strategy", choices=("heading", "fixed"), default="heading"
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    if args.method == "bm25":
        retriever = BM25Retriever(args.strategy)
    else:
        retriever = VectorRetriever(args.strategy)

    contexts = retriever.search(args.question, k=args.k)
    generator = AnswerGenerator(max_tokens=args.max_tokens)
    result = generator.generate(args.question, contexts)

    print(f"检索方式：{args.method} + {args.strategy}，top-{args.k}")
    print(f"状态：{result['status']} | finish_reason：{result.get('finish_reason')}")
    print(f"回答：{result['answer']}")

    if result["status"] == "invalid_grounding":
        print(f"模型原始输出：{result['raw_answer']}")
        if result["invalid_citations"]:
            print(f"无效引用编号：{result['invalid_citations']}")

    if result["cited_ids"]:
        print("\n引用来源：")
        for index in result["cited_ids"]:
            context = contexts[index - 1]
            title = (
                context["slide_titles"][0]
                if context.get("slide_titles")
                else ""
            )
            pages = context.get("pages", [])
            page_label = (
                str(pages[0])
                if len(pages) == 1
                else f"{min(pages)}-{max(pages)}"
            )
            snippet = re.sub(r"\s+", " ", context["text"])[:180]
            print(
                f"[{index}] {Path(context['source']).name}，"
                f"第 {page_label} 页；{title}"
            )
            print(f"    {snippet}")
    else:
        print("\n（未引用任何资料）")


if __name__ == "__main__":
    main()