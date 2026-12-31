"""BM25 + 向量多路召回，再用 BGE CrossEncoder rerank。"""
from __future__ import annotations

from rag.bm25 import BM25Retriever
from rag.retrieval import VectorRetriever  # 先导入，内部会设置 HF_HOME
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_RECALL_K = 20
DEFAULT_RERANK_K = 40
DEFAULT_RRF_K = 60


def _get_chunk_id(item: dict) -> str:
    """
    从检索结果中提取并校验文本片段的 ID。

    Args:
        item: 检索器返回的单条文本片段记录。

    Returns:
        合法的 chunk_id 字符串。

    Raises:
        ValueError: 当 chunk_id 不存在、不是字符串或为空字符串时抛出。
    """

    chunk_id = item.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError(
            f"chunk_id 必须是非空字符串，实际为 "
            f"{type(chunk_id).__name__}: {chunk_id!r}"
        )
    return chunk_id


class HybridRerankRetriever:
    """
    基于 BM25、向量检索和 CrossEncoder 的混合检索器。

    Attributes:
        recall_k: 每种检索方式最多召回的文本片段数量。
        rerank_k: RRF 融合后保留用于重排序的候选数量。
        rrf_k: RRF 算法使用的平滑常数。
        bm25: BM25 检索器实例。
        vector: 向量检索器实例。
        reranker: CrossEncoder 重排序模型实例。
    """

    def __init__(
        self,
        collection: str = "heading",
        *,
        recall_k: int = DEFAULT_RECALL_K,
        rerank_k: int = DEFAULT_RERANK_K,
        rrf_k: int = DEFAULT_RRF_K,
        vector_retriever: VectorRetriever | None = None,
        reranker_model: str = RERANKER_MODEL,
        reranker: CrossEncoder | None = None,
    ):
        """
        初始化混合检索器及其内部检索模型。

        Args:
            collection: 要检索的数据集合名称，默认为 "heading"。
            recall_k: BM25 和向量检索各自最多召回的结果数量，
                默认为 20。
            rerank_k: RRF 融合后最多保留的候选数量，
                默认为 40。
            rrf_k: RRF 排名融合算法的平滑常数，默认为 60。
            vector_retriever: 可选的向量检索器实例。
                未提供时自动创建 VectorRetriever。
            reranker_model: CrossEncoder 重排序模型的名称，
                默认为 BAAI/bge-reranker-base。
            reranker: 可选的 CrossEncoder 模型实例。
                未提供时根据 reranker_model 自动加载模型。

        Raises:
            ValueError: 当 recall_k、rerank_k 或 rrf_k
                小于或等于 0 时抛出。
            ValueError: 当 vector_retriever 的集合名称与 collection
                不一致时抛出。
        """

        if min(recall_k, rerank_k, rrf_k) <= 0:
            raise ValueError("recall_k / rerank_k / rrf_k 必须大于 0")
        self.recall_k = recall_k
        self.rerank_k = rerank_k
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(collection)
        self.vector = vector_retriever or VectorRetriever(collection)
        if self.vector.collection != collection:
            raise ValueError(
                f"向量检索器使用 {self.vector.collection!r}，"
                f"与混合检索器的 {collection!r} 不一致"
            )
        self.reranker = reranker or CrossEncoder(
            reranker_model, device="cpu", max_length=512
        )

    def _recall(self, query: str) -> list[dict]:
        """
        使用 BM25 和向量检索执行多路召回，并通过 RRF 融合结果。

        Args:
            query: 用户输入的查询文本。

        Returns:
            融合排序后的候选文本列表。
            每个元素包含以下信息：
                chunk: 文本片段的原始内容和元数据。
                ranks: 该文本片段在各检索路径中的排名。
                route_scores: 各检索路径返回的原始分数。
                rrf_score: RRF 算法计算得到的融合分数。

        Raises:
            ValueError: 当检索结果中的 chunk_id 不符合要求时抛出。
            KeyError: 当检索结果缺少 rank 或 score 等必要字段时抛出。
        """

        routes = {
            "bm25": self.bm25.search(query, k=self.recall_k),
            "vector": self.vector.search(query, k=self.recall_k),
        }

        # 合并去重 recall 的检索结果
        merged: dict[str, dict] = {}
        for route, items in routes.items():
            for item in items:
                cid = _get_chunk_id(item)

                # 如果当前 Chunk 第一次出现，就初始化一份记录；如果之前已经出现，就沿用原来的记录
                entry = merged.setdefault(
                    cid,
                    {
                        # 遍历 item 中的所有键值对，只保留键不是 "rank" 和 "score" 的内容
                        "chunk": {
                            k: v for k, v in item.items()
                            if k not in {"rank", "score"}
                        },
                        "ranks": {},
                        "route_scores": {},
                    },
                )

                # 保存各路检索排名和分数
                entry["ranks"][route] = int(item["rank"])
                entry["route_scores"][route] = float(item["score"])

        # RRF 倒数排名融合
        # 如果一个文本片段能够被多个不同的检索系统同时认为相关，那么它通常更值得优先考虑
        for entry in merged.values():
            entry["rrf_score"] = sum(
                1.0 / (self.rrf_k + rank)
                for rank in entry["ranks"].values()
            )

        # 按 RRF 分数降序，同分时按 chunk_id 升序
        ordered = sorted(
            merged.values(),
            key=lambda e: (-e["rrf_score"], e["chunk"]["chunk_id"]),
        )
        # 返回排序后的前 rerank_k 个候选结果
        return ordered[: self.rerank_k]

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """
        使用 CrossEncoder 模型对候选文本进行重排序。

        Args:
            query: 用户输入的查询文本。
            candidates: 经过 RRF 融合排序的候选文本列表。

        Returns:
            按照 CrossEncoder 相关性分数降序排列的候选文本列表。
            每个候选项会新增 rerank_score 字段。

        Note:
            本方法会直接修改 candidates 中的字典，
            为每个候选结果添加 rerank_score。
            当候选列表为空时，直接返回空列表。
        """

        if not candidates:
            return []

        # 为每个候选文本构建一个二元组 (query, document)
        pairs = [(query, c["chunk"]["text"]) for c in candidates]

        # batch_size=16 每次模型推理最多处理 16 个文本对
        scores = self.reranker.predict(
            pairs, batch_size=16, show_progress_bar=False
        )

        # 保存重排序分数
        for entry, score in zip(candidates, scores):
            entry["rerank_score"] = float(score)

        # 根据 rerank 分数降序,RRF 分数降序,chunk id 升序
        return sorted(
            candidates,
            key=lambda e: (
                -e["rerank_score"],
                -e["rrf_score"],
                e["chunk"]["chunk_id"],
            ),
        )

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        执行完整的混合检索流程并返回排名靠前的文本片段。

        Args:
            query: 用户输入的查询文本。
            k: 最终需要返回的文本片段数量，默认为 5。

        Returns:
            按照 CrossEncoder 分数降序排列的文本片段列表。
            每个结果包含原始文本信息以及以下检索字段：
                rank: 最终排名，从 1 开始。
                score: 最终相关性分数，即 CrossEncoder 分数。
                rerank_score: CrossEncoder 重排序分数。
                rrf_score: RRF 融合分数。
                recall_sources: 召回该文本片段的检索路径。
                recall_ranks: 该文本片段在各检索路径中的排名。
                recall_scores: 各检索路径返回的原始分数。

        Raises:
            ValueError: 当 k 小于或等于 0 时抛出。
        """

        if k <= 0:
            raise ValueError("k 必须大于 0")
        candidates = self._recall(query)
        ranked = self._rerank(query, candidates)

        results = []
        for rank, entry in enumerate(ranked[:k], start=1):
            item = dict(entry["chunk"])
            item.update(
                {
                    "rank": rank,
                    "score": entry["rerank_score"],
                    "rerank_score": entry["rerank_score"],
                    "rrf_score": entry["rrf_score"],
                    "recall_sources": sorted(entry["ranks"]),
                    "recall_ranks": entry["ranks"],
                    "recall_scores": entry["route_scores"],
                }
            )
            results.append(item)
        return results
