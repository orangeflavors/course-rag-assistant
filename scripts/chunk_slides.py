"""读取清洗后的页面记录，生成固定长度和标题感知两套 chunks。"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES_PATH = ROOT / "data" / "processed" / "slides_pages.jsonl"
FIXED_PATH = ROOT / "data" / "processed" / "chunks_fixed.jsonl"
HEADING_PATH = ROOT / "data" / "processed" / "chunks_heading.jsonl"

MAX_CHARS = 400      # 含空格、换行的总字符数上限
OVERLAP = 60         # 仅用于固定长度策略
HEADING_MAX_CHARS = 700  # 仅作整页块的防御性检查；全页最大 449 tokens

def load_pages():
    with PAGES_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_fixed_chunks(pages):
    """
    固定长度切块

    Args:
        pages

    Returns:
        fixed_chunks
    """
    by_doc = defaultdict(list)
    for page in pages:
        if page["indexable"]:
            by_doc[page["doc_id"]].append(page)

    chunks = []
    for doc_id, doc_pages in by_doc.items():
        doc_pages.sort(key=lambda p: p["page"])
        lesson_title = doc_pages[0]["lesson_title"]

        # 先放课程标题 `lesson_title`,再依次放入每一页的幻灯片标题 + 正文 `slide_title + "\n" + text`
        pieces = [(lesson_title, None)]
        pieces.extend(
            (page["slide_title"] + "\n" + page["text"], page["page"])
            for page in doc_pages
        )

        # `marks` 里记录每一页的文本在整条 `stream` 中的起止字符位置之后才能还原页码
        parts = []
        marks = []
        cursor = 0
        for index, (part_text, page_no) in enumerate(pieces):
            if index:
                cursor += 2             # "\n\n" 的长度
            start = cursor
            parts.append(part_text)
            cursor += len(part_text)
            if page_no is not None:
                marks.append((start, cursor, page_no))
        stream = "\n\n".join(parts)

        # 滑动窗口 MAX_CHARS = 400,OVERLAP = 60,窗口每次前进 340 字符
        # 每个窗口 stream[start:end] 两端 strip(),并同步修正真实起止位置
        windows = []
        start = 0
        while start < len(stream):
            end = min(start + MAX_CHARS, len(stream))
            raw = stream[start:end]

            real_start = start + len(raw) - len(raw.lstrip())
            real_end = start + len(raw.rstrip())
            if real_end > real_start:
                windows.append((real_start, real_end, raw.strip()))

            if end == len(stream):
                break
            start += MAX_CHARS - OVERLAP

        by_page = {page["page"]: page for page in doc_pages}

        for index, (start, end, text) in enumerate(windows, start=1):
            # 窗口和某页的区间有交集（mark_start < end and mark_end > start），该页的页码就进入 pages_in_chunk
            pages_in_chunk = sorted(
                page_no
                for mark_start, mark_end, page_no in marks
                if mark_start < end and mark_end > start
            )
            if not pages_in_chunk:
                continue

            slide_titles = []
            for page_no in pages_in_chunk:
                title = by_page[page_no]["slide_title"]
                if not slide_titles or slide_titles[-1] != title:
                    slide_titles.append(title)

            chunks.append(
                {
                    "chunk_id": f"fixed-{doc_id}-{index:04d}",
                    "strategy": "fixed",
                    "doc_id": doc_id,
                    "lesson_title": lesson_title,
                    "source": by_page[pages_in_chunk[0]]["source"],
                    "page_start": pages_in_chunk[0],
                    "page_end": pages_in_chunk[-1],
                    "pages": pages_in_chunk,
                    "slide_titles": slide_titles,
                    "text": text,
                    "char_count": len(text),
                }
            )
    return chunks



def build_heading_chunks(pages):
    """
    标题感知切块

    Arg:
        pages

    Return:
        heading_chunks
    """
    chunks = []
    for page in pages:
        if not page["indexable"]:
            continue

        # 每个可索引内容页生成一个块
        text = (
            page["lesson_title"]
            + "\n"
            + page["slide_title"]
            + "\n"
            + page["text"]
        )
        chunks.append(
            {
                "chunk_id": f"heading-{page['doc_id']}-p{page['page']:03d}",
                "strategy": "heading",
                "doc_id": page["doc_id"],
                "lesson_title": page["lesson_title"],
                "source": page["source"],
                "page_start": page["page"],
                "page_end": page["page"],
                "pages": [page["page"]],
                "slide_titles": [page["slide_title"]],
                "text": text,
                "char_count": len(text),
            }
        )
    return chunks

def write_jsonl(path, chunks):
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def report(label, chunks):
    lengths = [len(chunk["text"]) for chunk in chunks]
    print(
        f"{label}：{len(chunks)} 块；长度 "
        f"min={min(lengths)} median={statistics.median(lengths):.0f} "
        f"max={max(lengths)}"
    )


def main():
    pages = load_pages()
    fixed_chunks = build_fixed_chunks(pages)
    heading_chunks = build_heading_chunks(pages)

    # 基本自检，出错时尽早停下来
    indexable_keys = {
        (page["doc_id"], page["page"])
        for page in pages
        if page["indexable"]
    }
    for label, chunks in (("fixed", fixed_chunks), ("heading", heading_chunks)):
        covered = {
            (chunk["doc_id"], page_no)
            for chunk in chunks
            for page_no in chunk["pages"]
        }
        missing = sorted(indexable_keys - covered)
        print(f"{label} 未覆盖页：{missing or '无'}")
        assert not missing
        limit = MAX_CHARS if label == "fixed" else HEADING_MAX_CHARS
        assert all(0 < len(chunk["text"]) <= limit for chunk in chunks)
        assert len({chunk["chunk_id"] for chunk in chunks}) == len(chunks)

    report("固定长度切块", fixed_chunks)
    report("标题感知切块", heading_chunks)

    cross_pages = sum(1 for chunk in fixed_chunks if len(chunk["pages"]) > 1)
    print(f"固定块中跨页的块数：{cross_pages}")

    write_jsonl(FIXED_PATH, fixed_chunks)
    write_jsonl(HEADING_PATH, heading_chunks)
    print(f"写入 {FIXED_PATH}")
    print(f"写入 {HEADING_PATH}")

    sample = next(
        chunk for chunk in heading_chunks
        if chunk["doc_id"] == "slides-6"
        and chunk["page_start"] == 37
    )
    print("\n标题块示例：slides-6 第 37 页")
    print(f"chunk_id={sample['chunk_id']} 长度={sample['char_count']}")
    print(sample["text"][:260])


if __name__ == "__main__":
    main()