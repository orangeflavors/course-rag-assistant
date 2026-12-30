"""Streamlit 界面：基于课程资料检索并带引用回答。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag.bm25 import BM25Retriever
from rag.generate import AnswerGenerator
from rag.hybrid import (
    DEFAULT_RECALL_K,
    DEFAULT_RERANK_K,
    HybridRerankRetriever,
)
from rag.retrieval import VectorRetriever

st.set_page_config(
    page_title="课程资料问答助手",
    page_icon="📚",
    layout="wide",
)

INDEX_MANIFEST = ROOT / "data" / "index" / "embedding_manifest.json"
COUNTS = {}
if INDEX_MANIFEST.exists():
    manifest = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
    COUNTS = {
        name: meta.get("count")
        for name, meta in manifest.get("collections", {}).items()
    }


@st.cache_resource(show_spinner=False)
def get_heading_vector_retriever():
    return VectorRetriever("heading")


@st.cache_resource(show_spinner="正在加载多路召回与 rerank 模型…")
def get_hybrid_retriever():
    return HybridRerankRetriever(
        "heading",
        vector_retriever=get_heading_vector_retriever(),
    )


@st.cache_resource(show_spinner="正在准备检索器…")
def get_retriever(method: str, strategy: str):
    if method == "hybrid":
        if strategy != "heading":
            raise ValueError("多路召回 + rerank 目前仅支持 heading 切块")
        return get_hybrid_retriever()
    if method == "bm25":
        return BM25Retriever(strategy)
    if strategy == "heading":
        return get_heading_vector_retriever()
    return VectorRetriever(
        "fixed", model=get_heading_vector_retriever().model
    )


@st.cache_resource(show_spinner=False)
def get_generator():
    return AnswerGenerator()


def format_pages(context: dict) -> str:
    pages = context.get("pages") or []
    if not pages:
        return "?"
    if len(pages) == 1:
        return str(pages[0])
    return f"{min(pages)}–{max(pages)}"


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
                titles = context.get("slide_titles") or []
                title = (
                    titles[0]
                    if titles
                    else context.get("lesson_title", "")
                )
                if len(titles) > 1:
                    title += f"（共 {len(titles)} 节）"

                label = (
                    f"[{index}] {Path(context['source']).name} · "
                    f"第 {format_pages(context)} 页 · {title}"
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


def main():
    st.title("📚 课程资料问答助手")
    st.caption(
        "基于《Python 科学计算》课程 slides 的检索增强问答。"
        "回答只依据检索到的原文片段，并标注引用来源。"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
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
                retriever = get_retriever(method, strategy)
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
