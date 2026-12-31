"""引用来源的标题/位置展示工具（PDF、PPTX、DOCX、Markdown 共用）。"""
from __future__ import annotations


def format_page_span(item: dict, *, dash: str = "–") -> str:
    """兼容旧 PDF chunk 的物理页范围；新格式没有 pages 时返回 '?'。"""
    pages = item.get("pages") or []
    if len(pages) == 1:
        return str(pages[0])
    if pages:
        return f"{min(pages)}{dash}{max(pages)}"
    start = item.get("page_start")
    end = item.get("page_end")
    if start is None and end is None:
        return "?"
    if start == end:
        return str(start)
    return f"{start}{dash}{end}"


def title_for(item: dict, *, include_multiplicity: bool = True) -> str:
    """标题感知 chunk 优先展示完整标题路径，否则沿用旧 slide_titles 规则。"""
    title_path = [
        str(part).strip()
        for part in (item.get("title_path") or [])
        if str(part).strip()
    ]
    if title_path:
        return " > ".join(title_path)

    titles = item.get("slide_titles") or []
    title = titles[0] if titles else item.get("lesson_title", "")
    if len(titles) > 1 and include_multiplicity:
        title += f"（共 {len(titles)} 节）"
    # 新格式跨章节的 fixed 块没有单一 title_path，补上文档标题以便定位；
    # 旧 PDF 没有 location_kind，保持原有展示完全不变。
    lesson = str(item.get("lesson_title") or "").strip()
    if (
        item.get("location_kind")
        and lesson
        and title
        and not title.startswith(lesson)
    ):
        title = f"{lesson} > {title}"
    return title


def location_for(
    item: dict,
    *,
    prompt: bool = False,
    page_dash: str | None = None,
) -> str:
    """返回引用位置。

    - 旧 PDF chunk：``第 N 页`` / ``物理页：N``（与历史行为一致）；
    - 新格式 chunk：优先使用 ``location_label``（幻灯片或章节路径）；
    - ``prompt=True`` 的格式兼容旧 prompt 的 ``物理页：`` 写法。
    """
    kind = item.get("location_kind")
    label = str(item.get("location_label") or "").strip()
    if label:
        if kind == "section":
            return f"位置：章节 {label}" if prompt else f"章节：{label}"
        if kind == "slide":
            return f"位置：{label}" if prompt else label
        return f"位置：{label}" if prompt else label

    if page_dash is None:
        page_dash = "-" if prompt else "–"
    pages = format_page_span(item, dash=page_dash)
    if prompt:
        return f"物理页：{pages}"
    return f"第 {pages} 页"
