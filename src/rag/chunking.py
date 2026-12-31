"""页面/章节记录 -> 两种 chunk 策略。

`build_fixed_chunks` / `build_heading_chunks` 与原
`scripts/chunk_slides.py` 的规则保持一致（仅增加可选的 doc_version 字段，
以及过滤空标题），因此现有 12 份 slides 的 chunk_id 与文本保持兼容。
`build_generic_heading_chunks` 用于普通 PDF、PPTX、DOCX、Markdown：按页/
章节切分，过长的正文再按字符窗口拆分，避免单个 heading 块超过 embedding
模型长度。新格式的页面记录会带 ``title_path`` / ``locator``，chunk 会保留
可用于引用展示的标题路径与位置标签；旧 PDF 记录没有这些字段，输出不变。
"""
from __future__ import annotations

from collections import defaultdict

CHUNKER_VERSION = "library-chunker-v1"
MAX_CHARS = 400
OVERLAP = 60
HEADING_MAX_CHARS = 700
GENERIC_HEADING_MAX_CHARS = 500
GENERIC_HEADING_OVERLAP = 60


def _add_version(chunk: dict, doc_version: str | None) -> dict:
    if doc_version is not None:
        chunk["doc_version"] = doc_version
    return chunk


def _sliding_windows(text: str, max_chars: int, overlap: int):
    windows = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        raw = text[start:end]
        real_start = start + len(raw) - len(raw.lstrip())
        real_end = start + len(raw.rstrip())
        if real_end > real_start:
            windows.append((real_start, real_end, raw.strip()))
        if end == len(text):
            break
        start += max_chars - overlap
    return windows


def _location_fields(page_objs: list[dict]) -> tuple[str | None, str | None, list[dict]]:
    """汇总若干页面/章节的位置标签，供 fixed 跨页 chunk 使用。"""
    locators: list[dict] = []
    seen: set[tuple] = set()
    for page in page_objs:
        locator = page.get("locator")
        if not isinstance(locator, dict):
            continue
        label = str(locator.get("label") or "").strip()
        if not label:
            continue
        key = (locator.get("kind"), locator.get("index"), label)
        if key in seen:
            continue
        seen.add(key)
        locators.append(dict(locator))
    if not locators:
        return None, None, []

    kinds = {locator.get("kind") for locator in locators}
    kind = locators[0].get("kind") if len(kinds) == 1 else "mixed"
    labels = [str(locator["label"]) for locator in locators]

    if kind == "slide":
        try:
            numbers = sorted({int(locator["index"]) for locator in locators})
        except (KeyError, TypeError, ValueError):
            numbers = []
        if numbers and len(numbers) == len(locators):
            if len(numbers) == 1:
                label = labels[0]
            elif numbers == list(range(numbers[0], numbers[-1] + 1)):
                label = f"第 {numbers[0]}–{numbers[-1]} 张幻灯片"
            else:
                label = f"第 {'、'.join(str(n) for n in numbers)} 张幻灯片"
        else:
            label = "；".join(labels)
    elif kind == "section":
        combined = "；".join(labels)
        if len(labels) <= 3 or len(combined) <= 160:
            label = combined
        else:
            label = f"{labels[0]} 等 {len(labels)} 节"
    elif len(labels) == 1:
        label = labels[0]
    elif len(labels) <= 3:
        label = "；".join(labels)
    else:
        unit = "节" if kind == "section" else "处"
        label = f"{labels[0]} 等 {len(labels)} {unit}"
    return kind, label, locators


def build_fixed_chunks(pages, doc_version: str | None = None) -> list[dict]:
    """固定长度滑窗切块：400 字符窗口、60 字符重叠、步长 340。

    对带 ``locator`` 的新格式记录，额外写入 ``locators`` /
    ``location_kind`` / ``location_label``；旧 PDF 记录不会多出字段。
    """
    by_doc = defaultdict(list)
    for page in pages:
        if page["indexable"]:
            by_doc[page["doc_id"]].append(page)

    chunks = []
    for doc_id, doc_pages in by_doc.items():
        doc_pages.sort(key=lambda p: p["page"])
        lesson_title = doc_pages[0]["lesson_title"]

        # 先放课程标题，再依次放入每一页的幻灯片标题 + 正文
        pieces = [(lesson_title, None)]
        pieces.extend(
            (page["slide_title"] + "\n" + page["text"], page["page"])
            for page in doc_pages
        )

        # marks 记录每一页在拼接 stream 中的起止字符位置，用切片重叠还原页码
        parts = []
        marks = []
        cursor = 0
        for index, (part_text, page_no) in enumerate(pieces):
            if index:
                cursor += 2
            start = cursor
            parts.append(part_text)
            cursor += len(part_text)
            if page_no is not None:
                marks.append((start, cursor, page_no))
        stream = "\n\n".join(parts)

        windows = _sliding_windows(stream, MAX_CHARS, OVERLAP)
        by_page = {page["page"]: page for page in doc_pages}

        for index, (start, end, text) in enumerate(windows, start=1):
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
                if title and (
                    not slide_titles or slide_titles[-1] != title
                ):
                    slide_titles.append(title)

            page_objs = [by_page[page_no] for page_no in pages_in_chunk]
            location_kind, location_label, locators = _location_fields(page_objs)
            chunk = {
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
            if locators:
                chunk["locators"] = locators
                chunk["location_kind"] = location_kind
                chunk["location_label"] = location_label
            title_paths = [
                tuple(page.get("title_path") or []) for page in page_objs
            ]
            if title_paths and all(title_paths) and len(set(title_paths)) == 1:
                chunk["title_path"] = list(title_paths[0])
            chunks.append(_add_version(chunk, doc_version))
    return chunks


def build_heading_chunks(pages, doc_version: str | None = None) -> list[dict]:
    """标题感知切块：每个可索引内容页一块（slides 旧版策略）。"""
    chunks = []
    for page in pages:
        if not page["indexable"]:
            continue

        text = (
            page["lesson_title"]
            + "\n"
            + page["slide_title"]
            + "\n"
            + page["text"]
        )
        chunks.append(
            _add_version(
                {
                    "chunk_id": f"heading-{page['doc_id']}-p{page['page']:03d}",
                    "strategy": "heading",
                    "doc_id": page["doc_id"],
                    "lesson_title": page["lesson_title"],
                    "source": page["source"],
                    "page_start": page["page"],
                    "page_end": page["page"],
                    "pages": [page["page"]],
                    "slide_titles": (
                        [page["slide_title"]] if page["slide_title"] else []
                    ),
                    "text": text,
                    "char_count": len(text),
                },
                doc_version,
            )
        )
    return chunks


def build_generic_heading_chunks(
    pages, doc_version: str | None = None
) -> list[dict]:
    """普通 PDF / PPTX / DOCX / Markdown 的结构块：一页或一节一块。

    与 slides 的 ``build_heading_chunks`` 使用相同的 chunk_id 形式；
    只有同一页被拆成多块时才追加 ``-01``、``-02`` 后缀。
    新格式会附加 ``title_path`` / ``locators`` / ``location_*`` 引用信息。
    """
    chunks = []
    for page in pages:
        if not page["indexable"]:
            continue

        title_path = [
            str(part).strip()
            for part in (page.get("title_path") or [])
            if str(part).strip()
        ]
        if title_path:
            prefix_parts = title_path
        else:
            prefix_parts = [page["lesson_title"]]
            if page["slide_title"]:
                prefix_parts.append(page["slide_title"])
        prefix = "\n".join(part for part in prefix_parts if part)
        body = page.get("text") or ""
        windows = _sliding_windows(
            body, GENERIC_HEADING_MAX_CHARS, GENERIC_HEADING_OVERLAP
        )
        # 标题-only 幻灯片（例如过渡页）也有检索价值。
        if not windows and prefix:
            windows = [(0, 0, "")]

        for part_index, (_, _, part_text) in enumerate(windows, start=1):
            text = (
                prefix + "\n" + part_text
                if prefix and part_text
                else (prefix or part_text)
            )
            suffix = f"-{part_index:02d}" if len(windows) > 1 else ""
            chunk = {
                "chunk_id": (
                    f"heading-{page['doc_id']}-p{page['page']:03d}"
                    f"{suffix}"
                ),
                "strategy": "heading",
                "doc_id": page["doc_id"],
                "lesson_title": page["lesson_title"],
                "source": page["source"],
                "page_start": page["page"],
                "page_end": page["page"],
                "pages": [page["page"]],
                "slide_titles": (
                    [page["slide_title"]] if page["slide_title"] else []
                ),
                "text": text,
                "char_count": len(text),
            }
            if title_path:
                chunk["title_path"] = title_path
            location_kind, location_label, locators = _location_fields([page])
            if locators:
                chunk["locators"] = locators
                chunk["location_kind"] = location_kind
                chunk["location_label"] = location_label
            chunks.append(_add_version(chunk, doc_version))
    return chunks
