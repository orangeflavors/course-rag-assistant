"""把 slides PDF 清洗成按页的 JSONL，供后续切块和检索使用。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SLIDES_DIR = ROOT / "data" / "raw" / "Python scientific computing" / "slides" # 初期仅处理该目录下的 12 份 slides PDF
OUT_PATH = ROOT / "data" / "processed" / "slides_pages.jsonl"

TITLE_MIN_SIZE = 13.0
TITLE_MAX_Y = 60.0
FOOTER_Y_RATIO = 0.93
FOOTER_MAX_SIZE = 7.5


def non_ws_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def lesson_sort_key(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else 10**9


def extract_page(page):
    """
    读取版面

    Args:
        page

    Returns:
        raw_title, body_text, full_text
    """
    raw_lines = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0: # 0 为文字块,跳过图片块
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])

            # 关键：把所有 span 拼起来，包括只含空格的 span；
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

    # 过滤页脚和装饰文字
    # 位于底部 7% 且字号不超过 7.5pt 的行被当成页脚
    height = page.rect.height
    kept = [
        line
        for line in raw_lines
        if not (
            line["y0"] >= height * FOOTER_Y_RATIO
            and line["max_size"] <= FOOTER_MAX_SIZE
        )
    ]

    # 识别幻灯片标题 raw_title
    # 满足
    # 1. 行位于页面上方（`y0 < 60`）；
    # 2. 这一行的最大字号 ≥ 13pt；
    # 3. 文本中至少有一个字母、数字或汉字，排除只有 `•••` 的大字号装饰行。
    title_index = None
    raw_title = ""
    for index, line in enumerate(kept):
        if line["y0"] >= TITLE_MAX_Y or line["max_size"] < TITLE_MIN_SIZE:
            continue
        # 排除只有圆点等装饰符号的超大字号行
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


def main():
    pdfs = sorted(SLIDES_DIR.glob("*.pdf"), key=lesson_sort_key)

    # 清洗后页面被分为：
    # content 有正文的内容页
    # cover 每份 PDF 第 1 页
    # outline 标题为“提要”的重复目录
    # end 只有 `The End!` 的结束页
    # visual_only 去掉标题和页脚后没有正文的纯图示页
    # 仅 content 需要建立索引
    records = []
    stats = {"cover": 0, "outline": 0, "end": 0, "visual_only": 0, "content": 0}
    inherited_pages = []

    for path in pdfs:
        doc = pymupdf.open(path)
        doc_title = normalize_space(doc.metadata.get("title") or "")
        lesson_title = normalize_space(doc_title.split(" - ")[0])
        last_content_title = ""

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
            stats[kind] += 1

            if kind == "content":
                if raw_title:
                    slide_title = raw_title
                    title_source = "detected"
                    last_content_title = raw_title
                else:
                    # 无标题 content 页继承上一页 content 标题
                    slide_title = last_content_title
                    title_source = "inherited"
                    inherited_pages.append(f"{path.name} p{page_no}")
            else:
                slide_title = raw_title or (compact if kind == "end" else "")
                title_source = "detected" if raw_title else "none"

            records.append(
                {
                    "doc_id": path.stem,
                    "source": path.relative_to(ROOT).as_posix(),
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

        doc.close()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"写入 {OUT_PATH}，共 {len(records)} 条页面记录")
    print("页面类型：", stats)

    content = [r for r in records if r["indexable"]]
    no_title = [f"{r['doc_id']} p{r['page']}" for r in content if not r["slide_title"]]
    visual_only = [
        f"{r['doc_id']} p{r['page']}"
        for r in records
        if r["page_kind"] == "visual_only"
    ]
    print(f"纯图示页（不索引）：{visual_only}")
    print(f"可索引内容页：{len(content)}")
    print(f"继承前页标题：{len(inherited_pages)} -> {inherited_pages}")
    print(f"内容页仍无标题：{no_title or '无'}")
    print(
        f"内容页正文长度：min={min(r['char_count'] for r in content)} "
        f"max={max(r['char_count'] for r in content)} "
        f"avg={sum(r['char_count'] for r in content) / len(content):.0f}"
    )

    print("\n抽查 slides-12.pdf 第 7 页：")
    sample = next(
        r for r in records
        if r["doc_id"] == "slides-12" and r["page"] == 7
    )
    for key in ("slide_title", "title_source", "page_kind", "char_count"):
        print(f"  {key}: {sample[key]!r}")
    print("  text 前 260 字符：")
    print(sample["text"][:260])


if __name__ == "__main__":
    main()