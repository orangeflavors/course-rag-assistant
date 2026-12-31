"""PPTX / DOCX / Markdown -> 统一结构记录。

输出记录与 ``pdf_pages.py`` 的页面记录兼容（``doc_id/source/page/indexable``
等），让 ``chunking.py``、``library.py`` 和检索器可以复用同一套切块与索引
流程；同时额外提供：

- ``title_path``：``[文档标题, 一级标题, ...]``，供标题感知 chunk 的上下文字符串；
- ``locator``：``{"kind": "slide" | "section", "label": ...}``，供引用展示。

PPTX 每张幻灯片是天然的一页；DOCX/Markdown 没有稳定物理页，因此按标题层级
组织成"章节"记录，``page`` 只是文档内序号，不展示给用户。
"""
from __future__ import annotations

import re
from pathlib import Path

PPTX_PARSER_VERSION = "pptx-slides-v1"
DOCX_PARSER_VERSION = "docx-sections-v1"
MARKDOWN_PARSER_VERSION = "markdown-sections-v1"


# ---------------------------------------------------------------------------
# 公共文本/章节工具
# ---------------------------------------------------------------------------

def _squash(text: str) -> str:
    """标题/单行文本：折叠所有空白并去掉首尾空白。"""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _clean_block(text: str) -> str:
    """保留段落/代码块换行与缩进，只清理行尾空白与多余空行。"""
    text = (
        str(text or "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x0b", "\n")
        .replace("\x0c", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    out: list[str] = []
    blank = 0
    for line in lines:
        if line.strip():
            out.append(line)
            blank = 0
        else:
            blank += 1
            if blank <= 1:
                out.append("")
    return "\n".join(out)


def _non_ws_len(text: str) -> int:
    return len(re.sub(r"\s+", "", str(text or "")))


def _same_title(left: str, right: str) -> bool:
    return _squash(left).casefold() == _squash(right).casefold()


def _dedupe_path(parts: list[str]) -> list[str]:
    cleaned: list[str] = []
    for part in parts:
        part = _squash(part)
        if part and (not cleaned or cleaned[-1] != part):
            cleaned.append(part)
    return cleaned


def _build_sections(items: list[tuple], doc_title: str) -> list[dict]:
    """把 heading/text 流组织为章节；每个章节只保存自己直属的正文。

    ``items`` 元素为 ``("heading", level, text)`` 或 ``("text", text)``。
    第一个一级标题若与文档标题相同，视为文档总标题并跳过，避免标题重复。
    """
    sections: list[dict] = []
    stack: list[tuple[int, str]] = []
    current: dict | None = None
    first_heading = True

    for item in items:
        if item[0] == "heading":
            level = int(item[1])
            title = _squash(item[2])
            if not title:
                continue
            if first_heading and level == 1 and _same_title(title, doc_title):
                first_heading = False
                stack = []
                continue
            first_heading = False
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current = {
                "heading_path": [heading for _, heading in stack],
                "parts": [],
            }
            sections.append(current)
        else:
            text = _clean_block(item[1])
            if not text.strip():
                continue
            first_heading = False
            if current is None:
                current = {"heading_path": [], "parts": []}
                sections.append(current)
            current["parts"].append(text)

    return [
        section
        for section in sections
        if section["parts"] or section["heading_path"]
    ]


def _section_records(
    sections: list[dict],
    *,
    doc_id: str,
    source: str,
    doc_title: str,
    file_type: str,
) -> list[dict]:
    records: list[dict] = []
    for section in sections:
        heading_path = _dedupe_path(section["heading_path"])
        body = "\n\n".join(part for part in section["parts"] if part.strip())
        if not body.strip() and not heading_path:
            continue

        title_path = _dedupe_path([doc_title, *heading_path])
        label = " > ".join(heading_path) if heading_path else "正文"
        slide_title = heading_path[-1] if heading_path else ""
        page = len(records) + 1

        records.append(
            {
                "doc_id": doc_id,
                "source": source,
                "lesson_title": _squash(doc_title) or Path(source).stem,
                "page": page,
                "page_count": 0,  # 全部记录生成后回填
                "page_kind": "content",
                "indexable": True,
                "slide_title": slide_title,
                "title_source": "heading" if slide_title else "none",
                "text": body,
                "char_count": _non_ws_len(body),
                "title_path": title_path,
                "locator": {
                    "kind": "section",
                    "index": page,
                    "label": label,
                    "title_path": title_path,
                },
                "file_type": file_type,
            }
        )

    for record in records:
        record["page_count"] = len(records)
    return records


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------

def _pptx_table_text(table) -> str:
    rows: list[str] = []
    for row in table.rows:
        values: list[str] = []
        for cell in row.cells:
            try:
                if cell.is_spanned:
                    continue
            except Exception:  # noqa: BLE001
                pass
            values.append(_squash(cell.text))
        if any(values):
            rows.append(" | ".join(values))
    return "\n".join(rows)


def _pptx_shape_parts(shapes, skip_shape_ids: set[int]) -> list[str]:
    from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

    parts: list[str] = []
    for shape in shapes:
        try:
            shape_id = int(shape.shape_id)
        except Exception:  # noqa: BLE001
            shape_id = None
        if shape_id is not None and shape_id in skip_shape_ids:
            continue

        # 日期、页脚、页码占位符对检索基本无价值，跳过避免 "‹#›" 噪声。
        try:
            if getattr(shape, "is_placeholder", False):
                ptype = shape.placeholder_format.type
                if ptype in (
                    PP_PLACEHOLDER.DATE,
                    PP_PLACEHOLDER.FOOTER,
                    PP_PLACEHOLDER.SLIDE_NUMBER,
                ):
                    continue
        except Exception:  # noqa: BLE001
            pass

        try:
            is_group = shape.shape_type == MSO_SHAPE_TYPE.GROUP
        except Exception:  # noqa: BLE001
            is_group = False
        if is_group:
            parts.extend(_pptx_shape_parts(shape.shapes, skip_shape_ids))
            continue

        try:
            has_table = bool(shape.has_table)
        except Exception:  # noqa: BLE001
            has_table = False
        if has_table:
            table_text = _pptx_table_text(shape.table)
            if table_text.strip():
                parts.append(table_text)
            continue

        try:
            has_text_frame = bool(shape.has_text_frame)
        except Exception:  # noqa: BLE001
            has_text_frame = False
        if has_text_frame:
            lines = [paragraph.text for paragraph in shape.text_frame.paragraphs]
            text = _clean_block("\n".join(lines))
            if text.strip():
                parts.append(text)
    return parts


def parse_pptx_document(
    path: Path, doc_id: str, source: str
) -> tuple[list[dict], str]:
    """解析 PPTX：每张幻灯片一条页记录；提取标题、文本和表格。"""
    from pptx import Presentation

    prs = Presentation(str(path))
    slides = list(prs.slides)
    doc_title = _squash(prs.core_properties.title or "") or path.stem
    records: list[dict] = []

    for slide_no, slide in enumerate(slides, start=1):
        title_shape = None
        try:
            title_shape = slide.shapes.title
        except Exception:  # noqa: BLE001
            title_shape = None

        title = ""
        title_shape_id = None
        if title_shape is not None:
            try:
                title = _squash(title_shape.text_frame.text)
            except Exception:  # noqa: BLE001
                title = ""
            try:
                if title:
                    title_shape_id = int(title_shape.shape_id)
            except Exception:  # noqa: BLE001
                title_shape_id = None

        parts = _pptx_shape_parts(
            slide.shapes,
            {title_shape_id} if title_shape_id is not None else set(),
        )
        body = "\n\n".join(parts).strip()
        indexable = bool(title or body.strip())

        if not indexable:
            page_kind = "visual_only"
        else:
            page_kind = "content"

        title_path = _dedupe_path([doc_title, title]) if title else [doc_title]
        records.append(
            {
                "doc_id": doc_id,
                "source": source,
                "lesson_title": doc_title,
                "page": slide_no,
                "page_count": len(slides),
                "page_kind": page_kind,
                "indexable": indexable,
                "slide_title": title,
                "title_source": "slide_title" if title else "none",
                "text": body,
                "char_count": _non_ws_len(body),
                "title_path": title_path,
                "locator": {
                    "kind": "slide",
                    "index": slide_no,
                    "label": f"第 {slide_no} 张幻灯片",
                },
                "file_type": "pptx",
            }
        )
    return records, "pptx"


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def _docx_style_name(paragraph) -> str:
    try:
        return _squash(paragraph.style.name or "")
    except Exception:  # noqa: BLE001
        return ""


def _docx_style_outline_level(style) -> int | None:
    """沿 style -> base_style 链读取 w:outlineLvl（含自定义/继承样式）。"""
    seen: set[int] = set()
    current = style
    while current is not None:
        element = getattr(current, "element", None)
        if element is None or id(element) in seen:
            break
        seen.add(id(element))
        try:
            p_pr = element.pPr
        except Exception:  # noqa: BLE001
            p_pr = None
        if p_pr is not None:
            try:
                outline = p_pr.outlineLvl
            except Exception:  # noqa: BLE001
                outline = None
            if outline is not None and outline.val is not None:
                try:
                    value = int(outline.val)
                except (TypeError, ValueError):
                    value = -1
                if 0 <= value <= 8:
                    return value + 1
        current = getattr(current, "base_style", None)
    return None


def _docx_heading_level(paragraph) -> int | None:
    compact = re.sub(r"\s+", "", _docx_style_name(paragraph)).casefold()
    match = re.match(r"^(?:heading|标题)([1-9])(?:char)?$", compact)
    if match:
        return int(match.group(1))

    # 自定义样式没有 Heading 名称时，退回段落 XML 的 outlineLvl。
    try:
        p_pr = paragraph._p.pPr
        if p_pr is not None and p_pr.outlineLvl is not None:
            value = p_pr.outlineLvl.val
            if value is not None and 0 <= int(value) <= 8:
                return int(value) + 1
    except Exception:  # noqa: BLE001
        pass

    try:
        style = paragraph.style
    except Exception:  # noqa: BLE001
        style = None
    style_level = _docx_style_outline_level(style)
    if style_level is not None:
        return style_level
    return None


def _is_docx_title_style(paragraph) -> bool:
    compact = re.sub(r"\s+", "", _docx_style_name(paragraph)).casefold()
    return compact in {"title", "标题", "documenttitle", "文档标题"}


def _docx_table_text(table) -> str:
    rows: list[str] = []
    seen_cells: set = set()
    for row in table.rows:
        values: list[str] = []
        for cell in row.cells:
            try:
                cell_id = cell._tc
            except Exception:  # noqa: BLE001
                cell_id = id(cell)
            if cell_id in seen_cells:
                continue
            seen_cells.add(cell_id)
            cell_text = _clean_block(cell.text).replace("\n", " / ")
            values.append(cell_text.strip())
        if any(values):
            rows.append(" | ".join(values))
    return "\n".join(rows)


def parse_docx_document(
    path: Path, doc_id: str, source: str
) -> tuple[list[dict], str]:
    """解析 DOCX：按 Word 标题层级组织章节，提取段落、列表和表格文本。"""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    core_title = _squash(doc.core_properties.title or "")
    title_style_text = ""
    items: list[tuple] = []
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    for child in doc.element.body.iterchildren():
        if child.tag == w_ns + "p":
            paragraph = Paragraph(child, doc)
            text = _clean_block(paragraph.text)
            if not text.strip():
                continue
            if _is_docx_title_style(paragraph):
                if not title_style_text:
                    title_style_text = _squash(text)
                continue
            level = _docx_heading_level(paragraph)
            if level is not None:
                heading = _squash(text)
                if heading:
                    items.append(("heading", level, heading))
            else:
                items.append(("text", text))
        elif child.tag == w_ns + "tbl":
            table_text = _docx_table_text(Table(child, doc))
            if table_text.strip():
                items.append(("text", table_text))

    first_h1 = next(
        (
            item[2]
            for item in items
            if item[0] == "heading" and item[1] == 1
        ),
        "",
    )
    doc_title = core_title or title_style_text or first_h1 or path.stem
    doc_title = _squash(doc_title)

    sections = _build_sections(items, doc_title)
    records = _section_records(
        sections,
        doc_id=doc_id,
        source=source,
        doc_title=doc_title,
        file_type="docx",
    )
    return records, "docx"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _strip_front_matter(text: str) -> tuple[str, str]:
    """剥离 Markdown YAML front matter，并读取简单 ``title:`` 字段。

    仅当开头 ``---`` 与闭合分隔线之间**确实像 YAML mapping**（至少有一行
    ``key:``）时才剥离；普通的 ``---`` 分隔线及其间正文不会被误删。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text, ""
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() in {"---", "..."}:
            closing = index
            break
    if closing is None:
        return text, ""

    front_lines = lines[1:closing]
    key_re = re.compile(r"^[\w.-]+\s*:")
    mapping_lines = [
        line for line in front_lines if key_re.match(line.strip())
    ]
    looks_like_yaml = bool(mapping_lines) and all(
        not line.strip()
        or line.lstrip().startswith("#")
        or key_re.match(line.strip())
        or line.startswith((" ", "\t"))
        or line.lstrip().startswith(("- ", "* "))
        for line in front_lines
    )
    if not looks_like_yaml:
        return text, ""

    front = "\n".join(front_lines)
    match = re.search(r"(?im)^title\s*:\s*(.+?)\s*$", front)
    title = ""
    if match:
        title = match.group(1).strip().strip('"').strip("'").strip()
    body = "\n".join(lines[closing + 1 :])
    return body, _squash(title)


def _markdown_inline_text(token) -> str:
    """从 markdown-it 的 inline token 提取可读纯文本。"""
    children = getattr(token, "children", None) or []
    if not children:
        return _clean_block(getattr(token, "content", "") or "")
    parts: list[str] = []
    for child in children:
        kind = getattr(child, "type", "")
        content = getattr(child, "content", "") or ""
        if kind in {"softbreak", "hardbreak"}:
            parts.append("\n")
        elif kind == "html_inline":
            parts.append(re.sub(r"<[^>]+>", "", content))
        else:
            parts.append(content)
    return _clean_block("".join(parts))


def parse_markdown_document(
    path: Path, doc_id: str, source: str
) -> tuple[list[dict], str]:
    """解析 Markdown：按标题层级组织章节，保留代码块、列表和表格文本。"""
    from markdown_it import MarkdownIt

    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        # 中文 Windows 上常见 GBK/GB18030 编码的 Markdown，作为回退。
        raw = path.read_text(encoding="gb18030")
    body, front_title = _strip_front_matter(raw)

    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(body)
    items: list[tuple] = []

    index = 0
    while index < len(tokens):
        token = tokens[index]

        if token.type == "heading_open":
            level = int(token.tag[1])
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].type != "inline":
                cursor += 1
            title = (
                _squash(_markdown_inline_text(tokens[cursor]))
                if cursor < len(tokens)
                else ""
            )
            if title:
                items.append(("heading", level, title))
            index = cursor + 1
            continue

        if token.type == "table_open":
            rows: list[str] = []
            row: list[str] | None = None
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].type != "table_close":
                cell_token = tokens[cursor]
                if cell_token.type == "tr_open":
                    row = []
                elif cell_token.type == "tr_close":
                    if row and any(cell.strip() for cell in row):
                        rows.append(" | ".join(row))
                    row = None
                elif cell_token.type in {"th_open", "td_open"}:
                    cell_cursor = cursor + 1
                    while (
                        cell_cursor < len(tokens)
                        and tokens[cell_cursor].type != "inline"
                    ):
                        cell_cursor += 1
                    cell_text = (
                        _squash(_markdown_inline_text(tokens[cell_cursor]))
                        if cell_cursor < len(tokens)
                        else ""
                    )
                    if row is None:
                        row = []
                    row.append(cell_text)
                    cursor = cell_cursor
                cursor += 1
            if rows:
                items.append(("text", "\n".join(rows)))
            index = cursor + 1
            continue

        if token.type == "inline":
            text = _markdown_inline_text(token)
            if text.strip():
                items.append(("text", text))
        elif token.type in {"fence", "code_block"}:
            code = _clean_block(token.content)
            if code.strip():
                items.append(("text", code))
        # html_block / hr 等不进入索引。

        index += 1

    first_h1 = next(
        (
            item[2]
            for item in items
            if item[0] == "heading" and item[1] == 1
        ),
        "",
    )
    doc_title = front_title or first_h1 or path.stem

    sections = _build_sections(items, doc_title)
    records = _section_records(
        sections,
        doc_id=doc_id,
        source=source,
        doc_title=doc_title,
        file_type="markdown",
    )
    return records, "markdown"
