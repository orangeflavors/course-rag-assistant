"""阶段 2 第 2 步：编码两套 chunks，构建归一化 FAISS 内积索引。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 文档编码时不加 QUERY_INSTRUCTION 而是作为交给 tokenizer 的普通文本一起参与 Transformer 计算,在查询时添加该前缀
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

INDEX_DIR = ROOT / "data" / "index"
COLLECTIONS = {
    "fixed": ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    "heading": ROOT / "data" / "processed" / "chunks_heading.jsonl",
}


def load_chunks(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    # 编码、归一化、建库
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print("模型：", MODEL_NAME)
    print("向量维度：", model.get_embedding_dimension())
    print("max_seq_length：", model.max_seq_length)

    # 初始化 manifest 清单
    manifest = {
        "model": MODEL_NAME,
        "embedding_dim": int(model.get_embedding_dimension()),
        "max_seq_length": int(model.max_seq_length),
        "similarity": "cosine (inner product on L2-normalized vectors)",
        "index_type": "faiss.IndexFlatIP",
        "normalized": True,
        "document_prefix": "",
        "query_instruction": QUERY_INSTRUCTION,
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "collections": {},
    }
    chunk_sets = {}

    for name, chunks_path in COLLECTIONS.items():
        chunks = load_chunks(chunks_path)
        texts = [chunk["text"] for chunk in chunks]

        # 把文本编码成向量
        print(f"\n[{name}] 编码 {len(texts)} 个块 ...")
        # 模型进行 tokenizer 分词
        # token embedding + position embedding
        # 4 层 Transformer 自注意力
        # 取 [CLS] 向量
        # L2 归一化
        # 返回 (N, 512) 的向量矩阵
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        # 再做一次归一化，确保内积严格等于余弦相似度
        faiss.normalize_L2(vectors)

        norms = np.linalg.norm(vectors, axis=1)
        print(
            f"  shape={vectors.shape}  dtype={vectors.dtype}  "
            f"范数 min={norms.min():.6f}  max={norms.max():.6f}"
        )

        # 建立 FAISS 索引并保存
        # 不做近似压缩,不训练聚类中心
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        index_path = INDEX_DIR / f"faiss_{name}.index" # FAISS 的原生索引文件,在线检索用
        vectors_path = INDEX_DIR / f"embeddings_{name}.npy" # 向量矩阵备份,分析或重新构建索引时用
        faiss.write_index(index, str(index_path))
        np.save(vectors_path, vectors)

        # 读回索引做自检
        check = faiss.read_index(str(index_path))
        assert check.ntotal == len(chunks) # 索引向量数量必须等于块数
        assert check.d == vectors.shape[1] # 索引维度必须等于模型维度
        print(f"  索引已保存：{index_path}（ntotal={check.ntotal}，d={check.d}）")

        # 集合信息写入 manifest
        manifest["collections"][name] = {
            "chunks_file": chunks_path.relative_to(ROOT).as_posix(),
            "index_file": index_path.relative_to(ROOT).as_posix(),
            "vectors_file": vectors_path.relative_to(ROOT).as_posix(),
            "count": len(chunks),
            "rows_follow_chunk_file_order": True,
        }
        chunk_sets[name] = chunks

    # 写入 manifest 文件
    manifest_path = INDEX_DIR / "embedding_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n清单已写入：{manifest_path}")

    # 冒烟测试：查询手动加 BGE 查询前缀，文档编码时没有加
    heading_index = faiss.read_index(str(INDEX_DIR / "faiss_heading.index"))
    heading_chunks = chunk_sets["heading"]
    queries = ["牛顿迭代法如何求根？", "Python 中怎么定义函数？"]

    query_vectors = model.encode(
        [QUERY_INSTRUCTION + query for query in queries],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vectors = np.ascontiguousarray(query_vectors, dtype=np.float32)

    scores, indices = heading_index.search(query_vectors, 3)

    print("\n标题索引检索冒烟测试：")
    for query, row_scores, row_indices in zip(queries, scores, indices):
        print(f"\n查询：{query}")
        for rank, (score, index) in enumerate(
            zip(row_scores, row_indices), start=1
        ):
            chunk = heading_chunks[int(index)]
            print(
                f"  {rank}. score={float(score):.4f} | {chunk['chunk_id']} "
                f"| page={chunk['page_start']} | "
                f"{chunk['slide_titles'][0][:50]}"
            )


if __name__ == "__main__":
    main()