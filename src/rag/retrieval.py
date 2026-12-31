"""加载向量索引并执行 top-k 检索的共用代码"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface")
)

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.paths import active_manifest_path


class VectorRetriever:
    """
    基于向量相似度的文档检索器

    加载已经构建好的 FAISS 向量索引和对应的文档块
    将用户查询转换为向量,并在索引中检索最相似的文档块

    Attributes:
        collection (str): 当前使用的文档集合名称
        chunks (list[dict]): 文档块列表,每个元素对应一个文档块及其元数据
        index: FAISS 向量索引对象,用于执行向量相似度搜索
        model (SentenceTransformer): 用于将文本转换为向量的嵌入模型
        query_instruction (str): 添加到用户查询前的检索指令,通常用于 BGE 等支持指令的嵌入模型
    """

    def __init__(
        self,
        collection: str,
        model: SentenceTransformer | None = None,
    ):
        """
        初始化向量检索器,加载指定 collection 的文档块和向量索引

        Args:
            collection (str): 文档集合名称,需要存在于 manifest 配置文件中
            model (SentenceTransformer | None):
                用于生成文本向量的模型
                如果不提供,则根据 manifest 中配置的模型名称加载模型,
                并默认在 CPU 上运行

        Raises:
            ValueError: 当 collection 不存在时抛出
            ValueError: 当 FAISS 索引中的向量数量与文档块数量不一致时抛出
            ValueError: 当 FAISS 索引的向量维度与嵌入模型的输出维度不一致时抛出
        """

        manifest_path = active_manifest_path()
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"找不到检索索引 manifest：{manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if collection not in manifest["collections"]:
            raise ValueError(f"未知 collection：{collection}")

        meta = manifest["collections"][collection]
        self.collection = collection

        chunks_path = PROJECT_ROOT / meta["chunks_file"]
        index_path = PROJECT_ROOT / meta["index_file"]

        with chunks_path.open(encoding="utf-8") as handle:
            self.chunks = [
                json.loads(line) for line in handle if line.strip()
            ]

        # 加载 FAISS 向量索引
        self.index = faiss.read_index(str(index_path))
        if self.index.ntotal != len(self.chunks):
            raise ValueError("索引数量与 chunks 文件行数不一致")

        # 设置文本嵌入模型
        # 优先使用外部传入的模型
        # 如果没有传入,则根据 manifest 中的配置加载模型
        self.model = model or SentenceTransformer(
            manifest["model"], device="cpu"
        )
        self.query_instruction = manifest.get("query_instruction", "")

        if self.index.d != self.model.get_embedding_dimension():
            raise ValueError(
                f"索引维度 {self.index.d} 与模型维度不一致"
            )

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        根据用户查询检索最相似的 k 个文档块

        Args:
            query (str): 用户输入的查询文本
            k (int): 希望返回的最相似文档块数量,默认为 5,必须大于 0
                实际检索数量不会超过索引中的向量总数

        Returns:
            list[dict]: 检索得到的文档块列表,每个文档块包含原有的数据和
                两个额外字段：
                - rank (int): 当前文档块在检索结果中的排名,从 1 开始
                - score (float): FAISS 返回的相似度分数或距离,
                    具体含义取决于索引使用的度量方式

        Raises:
            ValueError: 当 k 小于或等于 0 时抛出
        """

        if k <= 0:
            raise ValueError("k 必须大于 0")
        k = min(k, self.index.ntotal)
        if k == 0:
            return []

        # 只有查询加 BGE 的检索指令；文档块在 build_index 时没有加
        query_vector = self.model.encode(
            [self.query_instruction + query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        query_vector = np.ascontiguousarray(
            query_vector, dtype=np.float32
        )
        faiss.normalize_L2(query_vector) # 查询向量再次进行 L2 归一化

        scores, indices = self.index.search(query_vector, k) # FAISS 返回余弦相似度 scores 和行号 indices

        # 用行号到 self.chunks[int(index)] 取原文,附加 rank,score 后返回
        results = []
        for rank, (score, index) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):
            # FAISS 使用 -1 表示无效索引,跳过无效结果
            if index < 0:
                continue

            # 根据 FAISS 返回的索引位置,从文档块列表中获取原始文档
            # 转换为 dict 是为了创建一个副本,避免直接修改 self.chunks 中的数据
            item = dict(self.chunks[int(index)])
            item["rank"] = rank
            item["score"] = float(score)
            results.append(item)
        return results
