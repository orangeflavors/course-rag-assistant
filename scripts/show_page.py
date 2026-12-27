"""辅助人工标注：列出一讲的页面标题，或打印某页清洗后的正文。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES_PATH = ROOT / "data" / "processed" / "slides_pages.jsonl"


def main():
    parser = argparse.ArgumentParser(description="查看清洗后的幻灯片页面")
    parser.add_argument("doc_id", help="例如 slides-10（不要加 .pdf）")
    parser.add_argument("page", nargs="?", type=int, help="PDF 物理页码，从 1 开始")
    parser.add_argument("--titles", action="store_true", help="只列出可索引页面的标题")
    args = parser.parse_args()

    with PAGES_PATH.open(encoding="utf-8") as handle:
        all_rows = [json.loads(line) for line in handle if line.strip()]

    rows = [row for row in all_rows if row["doc_id"] == args.doc_id]
    if not rows:
        known = ", ".join(sorted({row["doc_id"] for row in all_rows}))
        raise SystemExit(f"找不到 {args.doc_id!r}。可用的 doc_id：{known}")

    if args.titles or args.page is None:
        print(f"{args.doc_id} | {rows[0]['lesson_title']}")
        for row in rows:
            if row["indexable"]:
                print(
                    f"p{row['page']:>3} | {row['slide_title']} "
                    f"| {row['char_count']} 字符"
                )
        return

    row = next((item for item in rows if item["page"] == args.page), None)
    if row is None:
        raise SystemExit(f"该讲没有第 {args.page} 页")

    print(f"doc_id={row['doc_id']}  page={row['page']}")
    print(f"类型={row['page_kind']}  可索引={row['indexable']}")
    print(f"课程={row['lesson_title']}")
    print(f"标题={row['slide_title']}（来源：{row['title_source']}）")
    print(f"非空白字符数={row['char_count']}")
    print("\n--- 清洗后的正文 ---")
    for line_no, line in enumerate(row["text"].splitlines(), start=1):
        print(f"{line_no:>3} | {line}")


if __name__ == "__main__":
    main()