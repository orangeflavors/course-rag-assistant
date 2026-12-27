"""查看一份 PDF 的文本、版式和疑似标题的字号。"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = (
    ROOT / "data" / "raw" / "Python scientific computing" / "slides" / "slides-0.pdf"
)


def iter_spans(page):
    """遍历页面中非空的文字 span。"""
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                clean = span.get("text", "").strip()
                if clean:
                    yield span, clean


def main():
    arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    path = arg if arg.is_absolute() else ROOT / arg
    if not path.is_file():
        raise SystemExit(f"找不到文件：{path}")

    doc = pymupdf.open(path)
    meta = doc.metadata or {}
    toc = doc.get_toc(simple=True)

    print(f"文件：{path}")
    print(f"页数：{doc.page_count}")
    print(f"标题元数据：{meta.get('title')!r}")
    print(f"书签条目数：{len(toc)}")
    for level, title, page_no in toc[:12]:
        print(f"  L{level} p{page_no} {title}")

    size_chars = Counter()
    style_chars = Counter()

    print("\n逐页概况：")
    print(f"{'页':>3} {'非空白字符':>10} {'文本块':>6} {'图片':>4}")
    for page_no, page in enumerate(doc, start=1):
        text = page.get_text("text")
        chars = len(re.sub(r"\s+", "", text))
        blocks = page.get_text("dict")["blocks"]
        text_blocks = sum(1 for b in blocks if b.get("type") == 0)
        images = len(page.get_images(full=True))
        print(f"{page_no:>3} {chars:>10} {text_blocks:>6} {images:>4}")

        for span, clean in iter_spans(page):
            size = round(float(span["size"]), 1)
            is_bold = bool(span["flags"] & 16)
            size_chars[size] += len(clean)
            style_chars[(span["font"], size, is_bold)] += len(clean)

    print("\n字号分布（按字符数加权，前 10）：")
    for size, count in size_chars.most_common(10):
        print(f"  {size:>5} pt : {count} 字符")

    print("\n字体/字号/粗体分布（前 12）：")
    for (font, size, is_bold), count in style_chars.most_common(12):
        weight = "粗体" if is_bold else "常规"
        print(f"  {font:<28} {size:>5} pt {weight} {count:>5} 字符")

    for page_no in range(1, min(2, doc.page_count) + 1):
        page = doc[page_no - 1]

        print(f"\n===== 第 {page_no} 页 文本预览 =====")
        plain = re.sub(r"\n{2,}", "\n", page.get_text("text")).strip()
        print(plain[:1200])

        print(f"\n===== 第 {page_no} 页 前 25 个 span =====")
        for index, (span, clean) in enumerate(iter_spans(page)):
            if index >= 25:
                break
            x0, y0, _, _ = span["bbox"]
            weight = "粗" if span["flags"] & 16 else "  "
            print(
                f"y={y0:>6.1f} x={x0:>6.1f} {span['size']:>4.1f}pt "
                f"{weight} {span['font']} | {clean[:60]!r}"
            )

    doc.close()


if __name__ == "__main__":
    main()