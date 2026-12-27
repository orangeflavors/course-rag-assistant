"""BM25 关键词检索基线：jieba 分词 + rank_bm25。"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "index" / "embedding_manifest.json"

jieba.setLogLevel(logging.WARNING)

STOPWORDS = set(
    """
    的 了 和 是 在 有 为 与 及 或 而 但 并 且 把 被 对 从 到 由 于 以 之 其
    这 那 这个 那个 一个 一种 一些 哪些 哪个 什么 怎么 怎样 如何 为什么
    是否 可以 能够 需要 应该 会 要 能 就 都 也 还 很 更 最 不 没 没有
    如果 那么 因为 所以 然后 以及 中 上 下 里 时 时候 等 例如 比如 一下
    使用 通过 进行
    """.split()
)
TOKEN_RE = re.compile(r"[0-9a-z\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if not token or token in STOPWORDS:
            continue
        if not TOKEN_RE.search(token):
            continue
        tokens.append(token)
    return tokens


class BM25Retriever:
    def __init__(self, collection: str):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if collection not in manifest["collections"]:
            raise ValueError(f"未知 collection：{collection}")

        meta = manifest["collections"][collection]
        chunks_path = PROJECT_ROOT / meta["chunks_file"]
        with chunks_path.open(encoding="utf-8") as handle:
            self.chunks = [
                json.loads(line) for line in handle if line.strip()
            ]

        self.collection = collection
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, query: str, k: int = 5) -> list[dict]:
        if k <= 0:
            raise ValueError("k 必须大于 0")
        k = min(k, len(self.chunks))

        query_tokens = tokenize(query)
        if query_tokens:
            scores = self.bm25.get_scores(query_tokens)
        else:
            scores = [0.0] * len(self.chunks)

        order = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(scores[i]), i),
        )[:k]

        results = []
        for rank, index in enumerate(order, start=1):
            item = dict(self.chunks[index])
            item["rank"] = rank
            item["score"] = float(scores[index])
            results.append(item)
        return results