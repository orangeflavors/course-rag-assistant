"""阶段 2 第 1 步：加载 bge 模型并检查真实 token 长度。"""
from __future__ import annotations

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

# 加载 BAAI/bge-small-zh-v1.5 用它的 tokenizer 对两套 chunks 编码
ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
CHUNK_FILES = {
    "fixed": ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    "heading": ROOT / "data" / "processed" / "chunks_heading.jsonl",
}


def load_chunks(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(sorted_values, fraction):
    index = min(
        len(sorted_values) - 1,
        int(fraction * (len(sorted_values) - 1)),
    )
    return sorted_values[index]


def main():
    # 检查 tokens
    # 超过长度的输入会被模型截断,导致丢失尾块证据
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length

    print("模型：", MODEL_NAME)
    print("向量维度：", model.get_embedding_dimension())
    print("max_seq_length：", max_tokens)
    print("默认 prompt：", getattr(model, "default_prompt_name", None))
    print("模型 prompts：", getattr(model, "prompts", None))
    print("tokenizer 类：", type(tokenizer).__name__)
    print("tokenizer.model_max_length：", tokenizer.model_max_length)
    print()

    for name, path in CHUNK_FILES.items():
        chunks = load_chunks(path)
        texts = [chunk["text"] for chunk in chunks]

        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
        lengths = [len(ids) for ids in encoded]
        sorted_lengths = sorted(lengths)

        over = [
            (chunk["chunk_id"], length)
            for chunk, length in zip(chunks, lengths)
            if length > max_tokens
        ]

        print(f"[{name}] {len(chunks)} 块")
        print(
            "  token 长度："
            f" min={sorted_lengths[0]}"
            f" p50={percentile(sorted_lengths, 0.50)}"
            f" p90={percentile(sorted_lengths, 0.90)}"
            f" p95={percentile(sorted_lengths, 0.95)}"
            f" max={sorted_lengths[-1]}"
        )
        print(f"  超过 {max_tokens} tokens 的块数：{len(over)}")
        if over:
            print("  前几个：", over[:5])

        longest_index = max(range(len(lengths)), key=lengths.__getitem__)
        longest = chunks[longest_index]
        print(
            "  最长块："
            f"{longest['chunk_id']} | tokens={lengths[longest_index]} "
            f"| chars={longest['char_count']}"
        )
        print("  text 预览：", repr(longest["text"][:100]))
        print()

    smoke = model.encode(
        ["这是一条向量模型加载测试。"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    print("encode 测试通过：向量形状", smoke.shape)
    print("归一化后模长：", float((smoke ** 2).sum()) ** 0.5)


if __name__ == "__main__":
    main()