"""加载向量索引并执行 top-k 检索的共用代码。"""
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

INDEX_DIR = PROJECT_ROOT / "data" / "index"
MANIFEST_PATH = INDEX_DIR / "embedding_manifest.json"


class VectorRetriever:
    def __init__(
        self,
        collection: str,
        model: SentenceTransformer | None = None,
    ):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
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

        self.index = faiss.read_index(str(index_path))
        if self.index.ntotal != len(self.chunks):
            raise ValueError("索引数量与 chunks 文件行数不一致")

        self.model = model or SentenceTransformer(
            manifest["model"], device="cpu"
        )
        self.query_instruction = manifest.get("query_instruction", "")

        if self.index.d != self.model.get_embedding_dimension():
            raise ValueError(
                f"索引维度 {self.index.d} 与模型维度不一致"
            )

    def search(self, query: str, k: int = 5) -> list[dict]:
        if k <= 0:
            raise ValueError("k 必须大于 0")
        k = min(k, self.index.ntotal)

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
        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(query_vector, k)

        results = []
        for rank, (score, index) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):
            if index < 0:
                continue
            item = dict(self.chunks[int(index)])
            item["rank"] = rank
            item["score"] = float(score)
            results.append(item)
        return results
