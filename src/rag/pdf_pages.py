"""PDF -> 按页记录的统一解析入口。

支持两个 profile：

- ``slides``：沿用原 `scripts/extract_slides.py` 的课程 slides 清洗规则
  （封面/提要/结束页/纯图示页过滤、标题继承、页脚过滤）；
- ``generic``：普通 PDF 的通用文本抽取，保留所有有文字的页面，不做
  cover/outline 过滤，也不假设页面有幻灯片标题。

选择规则很克制：只有 PDF 元数据 Creator 含 Beamer 时才按 slides 处理，
否则按 generic 处理；若 slides 规则没有可索引页则回退 generic。这样现有
12 份 4:3 幻灯片与它们的 chunk/评测保持兼容，同时允许上传普通 PDF。
PPTX/DOCX/Markdown 的解析入口在 ``doc_pages.py``。
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

TITLE_MIN_SIZE = 13.0
TITLE_MAX_Y = 60.0
FOOTER_Y_RATIO = 0.93
FOOTER_MAX_SIZE = 7.5

PARSER_VERSION = "pdf-pages-v1"


def non_ws_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def lesson_sort_key(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else 10**9


def _page_lines(page) -> list[dict]:
    """读取页面中的可见文本行及其字号/位置信息（与旧解析器一致）。"""
    raw_lines = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # 0 为文字块，跳过图片块
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])

            # 把所有 span 拼起来，包括只含空格的 span；
            # 否则 Python 代码里的空格会消失（如 importnumpyasnp）。
            text = "".join(s.get("text", "") for s in spans).strip()

            visible = [s for s in spans if s.get("text", "").strip()]
            if not text or not visible:
                continue

            raw_lines.append(
                {
                    "text": text,
                    "max_size": max(float(s["size"]) for s in visible),
                    "y0": float(line["bbox"][1]),
                }
            )
    return raw_lines


def extract_page(page):
    """读取一页 slides 的标题、正文与完整文本（保持旧版行为）。"""
    raw_lines = _page_lines(page)

    # 过滤页脚和装饰文字：位于底部 7% 且字号不超过 7.5pt
    height = page.rect.height
    kept = [
        line
        for line in raw_lines
        if not (
            line["y0"] >= height * FOOTER_Y_RATIO
            and line["max_size"] <= FOOTER_MAX_SIZE
        )
    ]

    # 识别幻灯片标题：顶部、字号 >=13pt、含实义字符的首行
    title_index = None
    raw_title = ""
    for index, line in enumerate(kept):
        if line["y0"] >= TITLE_MAX_Y or line["max_size"] < TITLE_MIN_SIZE:
            continue
        if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", line["text"]):
            continue
        title_index = index
        raw_title = normalize_space(line["text"])
        break

    body_lines = [
        line["text"] for index, line in enumerate(kept) if index != title_index
    ]
    body_text = "\n".join(body_lines).strip()
    full_text = "\n".join(line["text"] for line in kept).strip()
    return raw_title, body_text, full_text


def _extract_generic_page(page) -> str:
    """普通 PDF 页的文本：保留文本块/行顺序，不做幻灯片规则过滤。"""
    lines = [line["text"] for line in _page_lines(page)]
    return "\n".join(lines).strip()


def _parse_slides(doc, path: Path, doc_id: str, source: str) -> list[dict]:
    """课程 slides 解析；与旧 `extract_slides.py` 页记录逐字段对齐。"""
    doc_title = normalize_space(doc.metadata.get("title") or "")
    lesson_title = normalize_space(doc_title.split(" - ")[0])
    last_content_title = ""
    records: list[dict] = []

    for page_no, page in enumerate(doc, start=1):
        raw_title, body_text, full_text = extract_page(page)
        compact = normalize_space(full_text)

        if page_no == 1:
            kind = "cover"
        elif (
            re.search(r"The\s*End", compact, re.IGNORECASE)
            and non_ws_len(compact) < 30
        ):
            kind = "end"
        elif raw_title == "提要":
            kind = "outline"
        elif non_ws_len(body_text) == 0:
            kind = "visual_only"
        else:
            kind = "content"

        if kind == "content":
            if raw_title:
                slide_title = raw_title
                title_source = "detected"
                last_content_title = raw_title
            else:
                # 无标题 content 页继承上一页 content 标题
                slide_title = last_content_title
                title_source = "inherited"
        else:
            slide_title = raw_title or (compact if kind == "end" else "")
            title_source = "detected" if raw_title else "none"

        records.append(
            {
                "doc_id": doc_id,
                "source": source,
                "lesson_title": lesson_title,
                "page": page_no,
                "page_count": doc.page_count,
                "page_kind": kind,
                "indexable": kind == "content",
                "slide_title": slide_title,
                "title_source": title_source,
                "text": body_text,
                "char_count": non_ws_len(body_text),
            }
        )
    return records


def _parse_generic(doc, path: Path, doc_id: str, source: str) -> list[dict]:
    """普通 PDF 解析：所有有文本的页面均为 content 页。"""
    doc_title = normalize_space(doc.metadata.get("title") or "")
    lesson_title = doc_title or path.stem
    records: list[dict] = []

    for page_no, page in enumerate(doc, start=1):
        body_text = _extract_generic_page(page)
        if non_ws_len(body_text) == 0:
            kind = "visual_only"
        else:
            kind = "content"

        records.append(
            {
                "doc_id": doc_id,
                "source": source,
                "lesson_title": lesson_title,
                "page": page_no,
                "page_count": doc.page_count,
                "page_kind": kind,
                "indexable": kind == "content",
                # 普通 PDF 没有可靠的幻灯片标题；使用课程/文档标题作为回退，
                # 避免生成带空标题的 chunk。
                "slide_title": "",
                "title_source": "none",
                "text": body_text,
                "char_count": non_ws_len(body_text),
            }
        )
    return records


def parse_pdf_document(
    path: Path, doc_id: str, source: str
) -> tuple[list[dict], str]:
    """解析一个 PDF，返回 ``(页面记录列表, profile)``。

    profile 为 ``slides`` 或 ``generic``。只有元数据明确带有 Beamer
    创作者标记（现有 12 份课程 slides）时才使用 slides 清洗规则；否则
    按普通 PDF 保留所有有文本页面。若 slides 规则没有任何可索引页，
    回退 generic，避免单页/横向普通 PDF 被误判后整份丢弃。

    解析失败时由调用方捕获异常并把该文档标记为 failed；不在这里做
    重试或错误降级。
    """
    doc = pymupdf.open(str(path))
    try:
        if doc.page_count == 0:
            return [], "generic"

        creator = str(doc.metadata.get("creator") or "").casefold()
        profile = "slides" if "beamer" in creator else "generic"
        if profile == "slides":
            records = _parse_slides(doc, path, doc_id, source)
            if not any(record["indexable"] for record in records):
                records = _parse_generic(doc, path, doc_id, source)
                profile = "generic"
        else:
            records = _parse_generic(doc, path, doc_id, source)
    finally:
        doc.close()
    return records, profile
