#!/usr/bin/env python
r"""阶段 0 环境自检。安装依赖前也可以运行。

用法：
    .\.venv\Scripts\python.exe scripts\check_env.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_SUFFIXES = {".pdf", ".pptx", ".docx", ".md", ".markdown"}

# (pip 包名, 可接受的 import 名, 用途)
PACKAGES = [
    ("pymupdf", ("pymupdf", "fitz"), "PDF 解析"),
    ("python-pptx", ("pptx",), "PPTX 解析"),
    ("python-docx", ("docx",), "DOCX 解析"),
    ("markdown-it-py", ("markdown_it",), "Markdown 解析"),
    ("sentence-transformers", ("sentence_transformers",), "向量编码"),
    ("torch", ("torch",), "PyTorch 后端"),
    ("faiss-cpu", ("faiss",), "向量检索"),
    ("rank-bm25", ("rank_bm25",), "BM25 对照"),
    ("jieba", ("jieba",), "中文分词"),
    ("streamlit", ("streamlit",), "界面"),
    ("ollama", ("ollama",), "本地 Ollama 客户端"),
    ("openai", ("openai",), "OpenAI 兼容 API 客户端"),
    ("python-dotenv", ("dotenv",), "读取 .env"),
    ("pandas", ("pandas",), "实验表格"),
    ("matplotlib", ("matplotlib",), "报告图表"),
]


def load_dotenv_values(path: Path) -> dict[str, str]:
    """只解析简单的 KEY=VALUE，不依赖 python-dotenv。"""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values.setdefault(key, value)
    return values


def configured(key: str, dotenv_values: dict[str, str], default: str = "") -> str:
    return os.getenv(key) or dotenv_values.get(key) or default


def module_available(names: tuple[str, ...]) -> bool:
    return any(importlib.util.find_spec(name) is not None for name in names)


def check_ollama(base_url: str, model: str) -> None:
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        print(f"[WARN] Ollama 服务不可达：{url}（{exc}）")
        print("       本地路线：安装并启动 Ollama 后重试。")
        return

    names = {
        item.get("name") or item.get("model") or ""
        for item in payload.get("models", [])
        if isinstance(item, dict)
    }
    print(f"[OK] Ollama 服务可达：{base_url}")
    if model and model not in names:
        print(f"[WARN] Ollama 中未找到模型 {model!r}；已安装：{', '.join(sorted(names)) or '无'}")
        print(f"       执行 ollama pull {model}")
    elif model:
        print(f"[OK] Ollama 模型已安装：{model}")


def main() -> int:
    print("=== 阶段 0 环境检查 ===")
    critical = False

    version = sys.version_info
    version_text = ".".join(str(v) for v in version[:3])
    if (3, 10) <= (version.major, version.minor) <= (3, 12):
        print(f"[OK] Python {version_text}（推荐 3.11）")
    else:
        critical = True
        print(f"[FAIL] Python {version_text}：需要 3.11（3.10/3.12 也可）")
    print(f"      解释器：{sys.executable}")

    missing = []
    for pip_name, import_names, purpose in PACKAGES:
        if module_available(import_names):
            print(f"[OK] 依赖 {pip_name}（{purpose}）")
        else:
            missing.append(pip_name)
            print(f"[MISSING] 依赖 {pip_name}（{purpose}）")
    if missing:
        critical = True
        print("       安装：.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt")

    raw_dir = Path(
        os.environ.get("RAG_LIBRARY_DIR", str(ROOT / "data" / "library"))
    )
    if not raw_dir.is_absolute():
        raw_dir = ROOT / raw_dir
    docs = []
    if raw_dir.is_dir():
        docs = sorted(
            p for p in raw_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in DOC_SUFFIXES
            and not p.name.startswith(".")
            and not p.name.startswith("~$")
        )
    if docs:
        print(
            f"[OK] data/library/ 中有 {len(docs)} 份支持格式的资料"
            "（PDF/PPTX/DOCX/Markdown）："
        )
        for path in docs[:8]:
            print(f"       - {path.name}")
    else:
        critical = True
        print(
            "[MISSING] data/library/ 中还没有可用资料"
            "（支持 PDF/PPTX/DOCX/Markdown）"
        )

    for relative in ("data/library", "eval"):
        target = ROOT / relative
        print(f"[{'OK' if target.is_dir() else 'MISSING'}] 目录 {relative}/")
        if not target.is_dir():
            critical = True

    for relative in (
        "data/library_state",
        "data/processed",
        "data/index",
        "reports/figures",
    ):
        target = ROOT / relative
        if target.is_dir():
            print(f"[OK] 目录 {relative}/")
        else:
            print(f"[INFO] 可选目录 {relative}/ 尚未生成")

    dotenv_values = load_dotenv_values(ROOT / ".env")
    provider = configured("LLM_PROVIDER", dotenv_values, "ollama").lower()
    if provider == "ollama":
        base_url = configured("OLLAMA_BASE_URL", dotenv_values, "http://localhost:11434")
        model = configured("OLLAMA_MODEL", dotenv_values, "qwen2.5:3b")
        check_ollama(base_url, model)
    elif provider == "openai":
        required = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
        lacking = [key for key in required if not configured(key, dotenv_values)]
        if lacking:
            print(f"[WARN] 缺少 API 配置：{', '.join(lacking)}（写入 .env）")
        else:
            print(f"[OK] API 配置已填写（模型 {configured('OPENAI_MODEL', dotenv_values)}）")
    else:
        print(f"[WARN] 未知 LLM_PROVIDER={provider!r}，应为 ollama 或 openai")

    print("=== 结论 ===")
    if critical:
        print("[BLOCKED] 先解决上面的 FAIL/MISSING 项。")
        return 1
    print("[READY] 阶段 0 必需项已通过；LLM 路线见上面的 WARN/OK。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
