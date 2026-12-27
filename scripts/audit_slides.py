"""只读审计 slides 目录下所有 PDF 的页数、文字和版式规律。"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SLIDES_DIR = ROOT / "data" / "raw" / "Python scientific computing" / "slides"

LOW_TEXT = 30          # 少于这个非空白字符数的页面标出来人工看
TITLE_SIZE = 13.0      # 从 slides-0 观察到的标题字号下限
TITLE_MAX_Y = 60.0     # 标题应当位于页面顶部


def visible_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def iter_text_lines(blocks):
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if spans:
                yield line, spans


def main():
    pdfs = sorted(SLIDES_DIR.glob("*.pdf"))
    print(f"slides 目录：{SLIDES_DIR}")
    print(f"找到 {len(pdfs)} 份 PDF\n")

    all_sizes = Counter()
    grand_pages = 0
    grand_chars = 0

    for path in pdfs:
        doc = pymupdf.open(path)
        page_chars = []
        low_pages = []
        image_pages = []
        sizes = Counter()
        titles = {}

        for page_no, page in enumerate(doc, start=1):
            blocks = page.get_text("dict")["blocks"]
            page_chars.append(visible_len(page.get_text("text")))

            big_pictures = 0
            for block in blocks:
                if block.get("type") != 1:
                    continue
                x0, y0, x1, y1 = block["bbox"]
                width, height = x1 - x0, y1 - y0
                # 过滤 Beamer 的细线、小圆点等装饰图片
                if width >= 30 and height >= 30 and width * height >= 2000:
                    big_pictures += 1
            if big_pictures:
                image_pages.append((page_no, big_pictures))

            for line, spans in iter_text_lines(blocks):
                for span in spans:
                    count = visible_len(span.get("text", ""))
                    if count:
                        size = round(float(span["size"]), 1)
                        sizes[size] += count
                        all_sizes[size] += count

                line_text = "".join(s["text"] for s in spans).strip()
                line_size = max(float(s["size"]) for s in spans)
                y0 = float(line["bbox"][1])
                if y0 < TITLE_MAX_Y and line_size >= TITLE_SIZE:
                    titles.setdefault(page_no, (line_size, line_text))

        low_pages = [
            page_no for page_no, count in enumerate(page_chars, start=1)
            if count < LOW_TEXT
        ]
        missing_titles = [
            page_no for page_no in range(1, len(page_chars) + 1)
            if page_no not in titles and page_no not in low_pages
        ]

        total = sum(page_chars)
        grand_pages += len(page_chars)
        grand_chars += total

        print("=" * 78)
        print(f"{path.name}")
        print(f"  元数据标题：{doc.metadata.get('title')!r}")
        print(
            f"  页数={len(page_chars)}  非空白字符={total}  "
            f"每页中位数={statistics.median(page_chars):.0f}  "
            f"最少={min(page_chars)}  最多={max(page_chars)}"
        )
        print(f"  低文字页(<{LOW_TEXT}字符)：{low_pages or '无'}")
        print(f"  疑似插图页（尺寸较大的图像块）：{image_pages or '无'}")

        font_list = ", ".join(
            f"{size}:{count}" for size, count in sizes.most_common(6)
        )
        print(f"  主要字号(字号:字符数)：{font_list}")
        print(
            f"  顶部大字号标题命中 {len(titles)}/{len(page_chars)} 页；"
            f"非低文字页中未命中：{missing_titles or '无'}"
        )
        for page_no in sorted(titles)[:2]:
            size, text = titles[page_no]
            print(f"    p{page_no} [{size:.1f}pt] {text[:60]!r}")

        doc.close()

    print("\n" + "=" * 78)
    print(f"合计：{len(pdfs)} 份 PDF，{grand_pages} 页，{grand_chars} 个非空白字符")
    top_sizes = ", ".join(
        f"{size}:{count}" for size, count in all_sizes.most_common(12)
    )
    print(f"全局主要字号(字号:字符数)：{top_sizes}")


if __name__ == "__main__":
    main()