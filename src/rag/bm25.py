"""BM25 关键词检索基线：jieba 分词 + rank_bm25"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from rag.paths import active_manifest_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    """
    对输入文本进行分词和预处理,生成用于 BM25 检索的词语列表

    Args:
        text (str): 需要进行分词处理的原始文本

    Returns:
        list[str]: 经过分词和过滤后得到的词语列表,
            每个元素表示一个有效词语
    """

    tokens = []
    # 将文本转换为小写后,使用 Jieba 进行中文分词
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if not token or token in STOPWORDS:
            continue

        # 使用正则表达式检查词语是否包含中文、英文或数字
        # 不包含这些有效字符的词语通常是无意义的标点符号等
        if not TOKEN_RE.search(token):
            continue
        tokens.append(token)
    return tokens


class BM25Retriever:
    """
    基于 BM25 算法的关键词检索器

    Attributes:
        collection (str): 当前使用的文档集合名称
        chunks (list[dict]): 文档块列表,每个元素包含原始文本及其元数据
        bm25 (BM25Okapi): BM25 关键词检索模型,
            内部保存文档分词结果及计算相关性分数所需的统计信息
    """

    def __init__(self, collection: str):
        """
        初始化 BM25 检索器,加载指定 collection 的文档块并构建 BM25 模型

        Args:
            collection (str): 文档集合名称,需要存在于 manifest 配置文件中

        Raises:
            ValueError: 当指定的 collection 不存在时抛出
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
        chunks_path = PROJECT_ROOT / meta["chunks_file"]
        with chunks_path.open(encoding="utf-8") as handle:
            self.chunks = [
                json.loads(line) for line in handle if line.strip()
            ]

        self.collection = collection

        # 初始化 BM25 模型
        # 首先使用 tokenize() 对每个文档块的 text 字段进行分词和预处理,得到一个二维列表
        # 然后将分词后的文档集合传递给 BM25Okapi,由其统计词频、文档频率、文档长度等信息,
        # 为后续计算查询与文档之间的 BM25 相关性分数做准备
        # 注意：BM25 模型在初始化时就完成了文档侧的统计,后续 search() 不需要重新处理所有文档
        self.bm25 = (
            BM25Okapi([tokenize(c["text"]) for c in self.chunks])
            if self.chunks
            else None
        )

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        根据 BM25 算法检索与用户查询最相关的 k 个文档块

        Args:
            query (str): 用户输入的查询文本
            k (int): 希望返回的文档块数量,默认为 5,必须大于 0
                实际返回数量不会超过文档块总数

        Returns:
            list[dict]: 按照 BM25 分数从高到低排列的检索结果
                每个文档块保留原有内容和元数据,并增加两个字段：
                - rank (int): 当前文档块的检索排名,从 1 开始
                - score (float): 当前文档块对应的 BM25 相关性分数

        Raises:
            ValueError: 当 k 小于或等于 0 时抛出
        """

        if k <= 0:
            raise ValueError("k 必须大于 0")
        k = min(k, len(self.chunks))
        if k == 0:
            return []

        # 对用户查询文本进行分词和预处理
        # 使用与文档块相同的 tokenize() 方法,保证查询文本与文档文本采用一致的分词和过滤规则
        query_tokens = tokenize(query)
        if query_tokens and self.bm25 is not None:
            # get_scores() 会计算查询文本与文档集合中每一个文档的 BM25 分数
            # 返回的 scores 是一个一维数组或列表,其中 scores[i] 对应 self.chunks[i] 的相关性分数
            # 通常 BM25 分数越高,表示文档与查询的关键词匹配程度越高
            scores = self.bm25.get_scores(query_tokens)
        else:
            # 如果查询经过预处理后没有剩余有效词语,则将所有文档的分数设为 0
            # 避免空查询无法计算 BM25 分数的问题
            scores = [0.0] * len(self.chunks)

        # 根据 BM25 分数对文档块进行排序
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
