"""Streamlit 界面：基于课程资料检索并带引用回答。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag.bm25 import BM25Retriever
from rag.citations import location_for, title_for
from rag.generate import AnswerGenerator
from rag.hybrid import (
    DEFAULT_RECALL_K,
    DEFAULT_RERANK_K,
    HybridRerankRetriever,
)
from rag.library import library_status, save_uploaded_document, sync_library
from rag.paths import (
    active_generation,
    active_manifest_path,
    library_dir,
)
from rag.retrieval import VectorRetriever

st.set_page_config(
    page_title="课程资料问答助手",
    page_icon="📚",
    layout="wide",
)

INDEX_MANIFEST = None
INDEX_MANIFEST_ERROR = None
COUNTS = {}
try:
    INDEX_MANIFEST = active_manifest_path()
    if INDEX_MANIFEST.exists():
        manifest = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
        COUNTS = {
            name: meta.get("count")
            for name, meta in manifest.get("collections", {}).items()
        }
except FileNotFoundError as exc:
    INDEX_MANIFEST_ERROR = str(exc)
LIBRARY_STATUS = library_status()
try:
    LIBRARY_DIR_LABEL = (
        library_dir().resolve().relative_to(ROOT.resolve()).as_posix()
    )
except ValueError:
    LIBRARY_DIR_LABEL = str(library_dir())


@st.cache_resource(show_spinner=False, max_entries=1)
def get_heading_vector_retriever(index_generation: str):
    return VectorRetriever("heading")


@st.cache_resource(
    show_spinner="正在加载多路召回与 rerank 模型…", max_entries=1
)
def get_hybrid_retriever(index_generation: str):
    return HybridRerankRetriever(
        "heading",
        vector_retriever=get_heading_vector_retriever(index_generation),
    )


@st.cache_resource(show_spinner="正在准备检索器…", max_entries=1)
def get_retriever(method: str, strategy: str, index_generation: str):
    if method == "hybrid":
        if strategy != "heading":
            raise ValueError("多路召回 + rerank 目前仅支持 heading 切块")
        return get_hybrid_retriever(index_generation)
    if method == "bm25":
        return BM25Retriever(strategy)
    if strategy == "heading":
        return get_heading_vector_retriever(index_generation)
    return VectorRetriever(
        "fixed",
        model=get_heading_vector_retriever(index_generation).model,
    )


@st.cache_resource(show_spinner=False)
def get_generator():
    return AnswerGenerator()


def render_assistant(message: dict):
    result = message["result"]
    contexts = message["contexts"]

    with st.chat_message("assistant"):
        if result["status"] == "answered":
            st.markdown(result["answer"])
        elif result["status"] == "abstained":
            st.info(result["answer"])
        else:
            st.warning(
                "模型输出没有通过引用校验，系统已拒绝显示。"
                "可以切换检索方式或换一种问法。"
            )
            with st.expander("调试信息：模型原始输出"):
                st.text(result["raw_answer"])

        cited_ids = (
            result["cited_ids"]
            if result["status"] == "answered"
            else []
        )

        if cited_ids:
            st.caption("引用来源")
            for index in cited_ids:
                context = contexts[index - 1]
                title = title_for(context)

                label = (
                    f"[{index}] {Path(context['source']).name} · "
                    f"{location_for(context)} · {title}"
                )
                with st.expander(label):
                    st.caption(f"chunk_id：{context['chunk_id']}")
                    if "rerank_score" in context:
                        sources = ", ".join(
                            context.get("recall_sources", [])
                        )
                        st.caption(
                            f"rerank 分数：{context['rerank_score']:.4f}；"
                            f"召回路径：{sources or '?'}"
                        )
                    st.text(context["text"])

        st.caption(
            f"{message['method']} / {message['strategy']} / "
            f"top-{message['k']}"
        )


def _format_sync_result(result: dict) -> str:
    parts = []
    if result.get("added"):
        parts.append(f"新增 {len(result['added'])} 个")
    if result.get("modified"):
        parts.append(f"修改 {len(result['modified'])} 个")
    if result.get("deleted"):
        parts.append(f"删除 {len(result['deleted'])} 个")
    if result.get("failed"):
        parts.append(f"失败 {len(result['failed'])} 个")
    if result.get("skipped_failed"):
        parts.append(f"{result['skipped_failed']} 个失败文件待重试")
    if not parts:
        parts.append("没有检测到新增、修改或删除")

    counts = result.get("chunks", {})
    message = "；".join(parts)
    message += (
        f"。当前索引：{result.get('documents', 0)} 个文档"
        f"（标题块 {counts.get('heading', 0)}，固定块 {counts.get('fixed', 0)}）"
    )
    if result.get("duration_seconds") is not None:
        message += f"，耗时 {result['duration_seconds']:.1f}s"
    if result.get("failed"):
        details = "；".join(
            f"{Path(item['source']).name}：{item['error']}"
            for item in result["failed"][:3]
        )
        message += f"。" + ("详见：" + details if details else "")
    elif result.get("skipped_failed"):
        message += "。可点击“重试失败文件”，或修复文件后重新同步"
    return message


def _upload_status_text(result: dict) -> str:
    status = result.get("status")
    name = Path(result.get("source") or result.get("filename", "?")).name
    labels = {
        "saved": "已保存到资料库",
        "replaced": "已覆盖同名文件（将按修改重建）",
        "unchanged": "内容未变化，未重建",
        "conflict": "同名文件已存在且内容不同，未覆盖",
        "error": f"保存失败：{result.get('error', '未知错误')}",
    }
    return f"{name}：{labels.get(status, str(status))}"


def _clear_index_caches() -> None:
    # 生成新快照后释放旧检索器；下一次查询按新 generation 重新加载。
    get_retriever.clear()
    get_heading_vector_retriever.clear()
    get_hybrid_retriever.clear()


def _set_library_notice(level: str, message: str) -> None:
    st.session_state["library_notice"] = {
        "level": level,
        "message": message,
    }


def main():
    if INDEX_MANIFEST_ERROR:
        st.error(
            f"检索索引当前不可用：{INDEX_MANIFEST_ERROR}。"
            "请在侧栏点击“扫描资料库并同步”修复索引。"
        )
    st.title("📚 课程资料问答助手")
    st.caption(
        "基于本地资料库的检索增强问答。"
        "回答只依据检索到的原文片段，并标注引用来源。"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        notice = st.session_state.pop("library_notice", None)
        if notice:
            getattr(st, notice["level"])(notice["message"])

        st.header("检索设置")

        method_label = st.selectbox(
            "检索方式",
            [
                "BM25（关键词）",
                "向量检索（bge-small-zh）",
                "多路召回 + rerank（BGE）",
            ],
        )
        if method_label.startswith("BM25"):
            method = "bm25"
        elif method_label.startswith("向量"):
            method = "vector"
        else:
            method = "hybrid"

        if method == "hybrid":
            strategy = "heading"
            st.caption("切块策略：heading（多路召回当前只使用标题块）")
        else:
            strategy_label = st.selectbox(
                "切块策略",
                ["按标题层级（heading，推荐）", "固定长度（fixed）"],
            )
            strategy = (
                "heading" if "heading" in strategy_label else "fixed"
            )

        top_k = st.slider(
            "最终 top-k 片段数",
            min_value=1,
            max_value=10,
            value=5,
        )

        if method == "hybrid":
            st.caption(
                f"多路召回：BM25 + 向量各 {DEFAULT_RECALL_K} 条 → "
                f"RRF 融合最多 {DEFAULT_RERANK_K} 条 → rerank 取前 {top_k} 条"
            )

        if st.button("清空对话"):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        if COUNTS:
            st.caption(
                f"标题块 {COUNTS.get('heading', '?')} 个 · "
                f"固定块 {COUNTS.get('fixed', '?')} 个"
            )

        st.caption(
            "当前主设置来自 30 题检索评测：BM25 + heading + top-5。"
        )
        st.caption(
            "检索结果不足时，助手应回答“文档中没有足够信息”。"
        )

        st.divider()
        st.header("资料库")

        status = LIBRARY_STATUS
        indexed_count = status.get("indexed", 0)
        failed_count = status.get("failed", 0)
        doc_count = len(status.get("documents", []))
        st.caption(
            f"支持 PDF、PPTX、DOCX、Markdown；"
            f"原始文件位于 `{LIBRARY_DIR_LABEL}`，"
            f"上传文件默认保存到 `{LIBRARY_DIR_LABEL}/uploads`"
            f"（同名文件可覆盖原文件并触发修改）。"
            f"当前已登记 {doc_count} 个文件，已索引 {indexed_count} 个"
            + (f"，失败 {failed_count} 个" if failed_count else "")
        )
        if status.get("updated_at"):
            st.caption(f"上次同步：{status['updated_at']}")
        if status.get("documents"):
            with st.expander(f"查看已登记文件（{doc_count}）"):
                for doc in status["documents"]:
                    counts = doc.get("chunks") or {}
                    if doc.get("status") == "indexed":
                        kind = str(doc.get("file_type") or "pdf").upper()
                        if kind == "MARKDOWN":
                            kind = "MD"
                        st.caption(
                            f"• [{kind}] {doc['source']} · "
                            f"标题块 {counts.get('heading', 0)} / "
                            f"固定块 {counts.get('fixed', 0)}"
                        )
                    else:
                        st.error(
                            f"{doc['source']} · 入库失败："
                            f"{doc.get('error') or '未知错误'}"
                        )

        nonce = st.session_state.setdefault("library_uploader_nonce", 0)
        uploaded_files = st.file_uploader(
            "上传文档到资料库",
            type=["pdf", "pptx", "docx", "md", "markdown"],
            accept_multiple_files=True,
            key=f"library_uploader_{nonce}",
            help=(
                "支持 PDF、PPTX、DOCX、Markdown（.md/.markdown）；上传文件"
                "默认保存到 data/library/uploads。上传同名文件会匹配资料库"
                "已有文件，确认覆盖后只重建该文件。"
            ),
        )
        overwrite_upload = st.checkbox(
            "同名上传文件内容不同时覆盖",
            value=False,
            key="library_overwrite",
        )
        if st.button("上传并同步资料库", key="library_upload_button"):
            if not uploaded_files:
                _set_library_notice("warning", "请先选择要上传的文件。")
                st.rerun()

            upload_results = []
            with st.spinner("正在保存并同步资料库…"):
                for uploaded in uploaded_files:
                    try:
                        result = save_uploaded_document(
                            uploaded.name,
                            uploaded.getvalue(),
                            overwrite=overwrite_upload,
                        )
                    except Exception as exc:  # noqa: BLE001
                        result = {
                            "status": "error",
                            "filename": uploaded.name,
                            "error": str(exc),
                        }
                    upload_results.append(result)

                sync_result = None
                sync_error = None
                changed = any(
                    result.get("status")
                    in {"saved", "replaced", "unchanged"}
                    for result in upload_results
                )
                if changed:
                    try:
                        sync_result = sync_library()
                    except Exception as exc:  # noqa: BLE001
                        sync_error = f"{type(exc).__name__}: {exc}"

            lines = [_upload_status_text(result) for result in upload_results]
            if sync_result is not None:
                lines.append("资料库同步：" + _format_sync_result(sync_result))
                if sync_result.get("published"):
                    _clear_index_caches()
            elif sync_error:
                lines.append(f"资料库同步失败：{sync_error}")

            has_problem = any(
                result.get("status") in {"conflict", "error"}
                for result in upload_results
            ) or bool(sync_error) or bool(
                sync_result
                and (
                    sync_result.get("failed")
                    or sync_result.get("skipped_failed")
                )
            )
            _set_library_notice(
                "warning" if has_problem else "success",
                "\n".join(lines),
            )
            st.session_state["library_uploader_nonce"] = nonce + 1
            st.rerun()

        if st.button("扫描资料库并同步", key="library_scan_button"):
            with st.spinner("正在扫描资料库并重建索引…"):
                try:
                    scan_result = sync_library()
                except Exception as exc:  # noqa: BLE001
                    _set_library_notice(
                        "error",
                        f"资料库同步失败：{type(exc).__name__}: {exc}",
                    )
                else:
                    if scan_result.get("published"):
                        _clear_index_caches()
                    _set_library_notice(
                        "warning"
                        if (
                            scan_result.get("failed")
                            or scan_result.get("skipped_failed")
                        )
                        else "success",
                        "资料库同步：" + _format_sync_result(scan_result),
                    )
            st.rerun()

        if failed_count:
            if st.button("重试失败文件", key="library_retry_button"):
                with st.spinner("正在重试失败文件…"):
                    try:
                        retry_result = sync_library(retry_failed=True)
                    except Exception as exc:  # noqa: BLE001
                        _set_library_notice(
                            "error",
                            f"重试失败：{type(exc).__name__}: {exc}",
                        )
                    else:
                        if retry_result.get("published"):
                            _clear_index_caches()
                        _set_library_notice(
                            "warning"
                            if retry_result.get("failed")
                            else "success",
                            "重试失败文件：" + _format_sync_result(retry_result),
                        )
                st.rerun()

    if not st.session_state.messages:
        st.info(
            "可以试试：Python 语言在 1989 年末由谁开发？"
            "或者：本课程如何用 Flask 部署 Web 应用？"
        )

    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        elif "error" in message:
            with st.chat_message("assistant"):
                st.error(message["error"])
        else:
            render_assistant(message)

    prompt = st.chat_input("输入你的问题，例如：牛顿迭代法如何求根？")
    if prompt:
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )

        with st.spinner("正在检索并生成回答…"):
            try:
                retriever = get_retriever(
                    method, strategy, active_generation()
                )
                contexts = retriever.search(prompt, k=top_k)
                result = get_generator().generate(prompt, contexts)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "result": result,
                        "contexts": contexts,
                        "method": method,
                        "strategy": strategy,
                        "k": top_k,
                    }
                )
            except Exception as exc:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "error": f"请求失败：{exc}",
                    }
                )

        st.rerun()


main()
