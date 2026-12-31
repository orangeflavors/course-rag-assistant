"""多格式资料库：扫描、变更检测、增量向量化与版本化发布。

当前支持 PDF、PPTX、DOCX、Markdown（.md/.markdown）：

    data/library/           原始文件（唯一真源）
      └─ 扫描 + sha256 → registry.json
           ├─ 新增/修改：解析 → chunk → 仅对该文档 embedding
           ├─ 删除：从 active 文档集合移除
           └─ 新 generation 快照（chunks + vectors + FAISS + manifest）
                → 原子切换 current.json
                → Streamlit 清缓存/按 generation 重新加载检索器

旧的 `data/processed/chunks_*.jsonl` 与 `data/index/*` 仅作为 legacy 回退；
有 `data/library_state/current.json` 时，检索器优先读取当前快照。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import faiss
import numpy as np

from rag.chunking import (
    CHUNKER_VERSION,
    build_fixed_chunks,
    build_generic_heading_chunks,
    build_heading_chunks,
)
from rag.doc_pages import (
    DOCX_PARSER_VERSION,
    MARKDOWN_PARSER_VERSION,
    PPTX_PARSER_VERSION,
    parse_docx_document,
    parse_markdown_document,
    parse_pptx_document,
)
from rag.paths import (
    ROOT,
    active_generation,
    active_manifest_path,
    library_dir,
    read_current,
    state_dir,
)
from rag.pdf_pages import PARSER_VERSION, parse_pdf_document

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIM = 512
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
MAX_SEQ_LENGTH = 512
UPLOAD_SUBDIR = "uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
STRATEGIES = ("fixed", "heading")

FILE_TYPES_BY_SUFFIX = {
    ".pdf": "pdf",
    ".pptx": "pptx",
    ".docx": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
}
SUPPORTED_SUFFIXES = tuple(FILE_TYPES_BY_SUFFIX)
FILE_TYPE_LABELS = {
    "pdf": "PDF",
    "pptx": "PPTX",
    "docx": "DOCX",
    "markdown": "Markdown",
}
SUPPORTED_FORMATS_LABEL = "PDF / PPTX / DOCX / Markdown"
PARSER_VERSIONS = {
    "pdf": PARSER_VERSION,
    "pptx": PPTX_PARSER_VERSION,
    "docx": DOCX_PARSER_VERSION,
    "markdown": MARKDOWN_PARSER_VERSION,
}

_LEGACY_SLIDE_RE = re.compile(r"^Python scientific computing/slides/slides-\d+\.pdf$")
_LOCK = threading.Lock()


class LibraryError(RuntimeError):
    """资料库同步/上传的可预期错误。"""


class LibraryBusy(LibraryError):
    """已有同步进程/线程在运行。"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _natural_key(text: str):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", text)
        if part
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _manifest_path_string(path: Path) -> str:
    """写入 manifest 的路径：项目内用相对路径，项目外保留绝对路径。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _state_relative(path: Path) -> str:
    return path.resolve().relative_to(state_dir().resolve()).as_posix()


def _doc_id_for_source(source: str) -> str:
    """保持原 12 份 slides 的 doc_id（slides-N）；其他文档用路径哈希。"""
    if _LEGACY_SLIDE_RE.match(source):
        return Path(source).stem
    digest = hashlib.sha1(source.casefold().encode("utf-8")).hexdigest()[:12]
    return f"doc-{digest}"


def _file_type_for_source(source: str) -> str | None:
    return FILE_TYPES_BY_SUFFIX.get(Path(source).suffix.lower())


def _iter_library_files(library: Path) -> list[Path]:
    if not library.is_dir():
        return []
    root = library.resolve()
    found = []
    for path in library.rglob("*"):
        if path.is_dir():
            continue
        rel_parts = path.relative_to(library).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            if not path.resolve().is_relative_to(root):
                continue
        except OSError:
            continue
        if path.is_file():
            found.append(path)
    return sorted(found, key=lambda p: _natural_key(p.relative_to(library).as_posix()))


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {
        "sha256": _sha256_file(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


@contextmanager
def _sync_lock(state: Path, timeout: float = 30.0):
    """单写者锁：进程内 threading.Lock + 操作系统级文件锁。

    文件锁由操作系统在进程退出/崩溃时自动释放，不依赖可能残留的 lock 文件。
    """
    if not _LOCK.acquire(timeout=timeout):
        raise LibraryBusy("汇总索引同步正在进行，请稍后再试")
    lock_path = state / "sync.lock"
    fd: int | None = None
    deadline = time.monotonic() + timeout
    locked = False
    try:
        state.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise LibraryBusy(
                            "另一个同步任务正在运行，请稍后刷新重试"
                        ) from exc
                    time.sleep(0.2)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise LibraryBusy(
                            "另一个同步任务正在运行，请稍后刷新重试"
                        ) from exc
                    time.sleep(0.2)
        yield
    finally:
        if fd is not None:
            if locked and os.name == "nt":
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            elif locked and os.name != "nt":
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        _LOCK.release()


# ---------------------------------------------------------------------------
# 登记表 / 状态
# ---------------------------------------------------------------------------

def _empty_registry() -> dict:
    return {
        "schema_version": 1,
        "generation": None,
        "updated_at": None,
        "documents": {},
    }


def load_registry() -> dict:
    path = state_dir() / "registry.json"
    if not path.is_file():
        return _empty_registry()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_registry()
    if not isinstance(data, dict):
        return _empty_registry()
    data.setdefault("documents", {})
    return data


def _artifact_dir(record: dict) -> Path:
    return state_dir() / str(record["artifacts"])


def _artifact_ready(record: dict) -> bool:
    if record.get("status") != "indexed" or not record.get("artifacts"):
        return False
    artifact = _artifact_dir(record)
    for strategy in STRATEGIES:
        if not (artifact / f"chunks_{strategy}.jsonl").is_file():
            return False
        if not (artifact / f"vectors_{strategy}.npy").is_file():
            return False
    return (artifact / "meta.json").is_file()


def _is_reusable(record: dict | None, sha256: str) -> bool:
    if not record:
        return False
    if record.get("sha256") != sha256:
        return False
    if record.get("status") != "indexed":
        return False
    file_type = record.get("file_type") or "pdf"
    if record.get("parser_version") != PARSER_VERSIONS.get(file_type):
        return False
    if record.get("chunker_version") != CHUNKER_VERSION:
        return False
    if record.get("embedding_model") != MODEL_NAME:
        return False
    return _artifact_ready(record)


def _should_skip_failed(
    record: dict | None,
    sha256: str,
    force: bool,
    retry_failed: bool = False,
) -> bool:
    if force or retry_failed or not record:
        return False
    return (
        record.get("status") == "failed"
        and record.get("attempted_hash") == sha256
    )


def _failed_record(
    doc_id: str,
    source: str,
    sha256: str,
    size: int,
    mtime_ns: int,
    error: str,
    *,
    old_record: dict | None = None,
) -> dict:
    file_type = _file_type_for_source(source) or "pdf"
    return {
        "doc_id": doc_id,
        "source": source,
        "file_type": file_type,
        "sha256": sha256,
        "version": sha256[:16],
        "size": size,
        "mtime_ns": mtime_ns,
        "status": "failed",
        "error": error[:500],
        "attempted_hash": sha256,
        "parser_version": PARSER_VERSIONS.get(file_type, ""),
        "chunker_version": CHUNKER_VERSION,
        "embedding_model": MODEL_NAME,
        "parser_profile": (old_record or {}).get("parser_profile"),
        "chunk_counts": {},
        "artifacts": None,
        "indexed_at": None,
    }


# ---------------------------------------------------------------------------
# 上传
# ---------------------------------------------------------------------------

def _safe_upload_name(filename: str) -> str:
    raw = str(filename).replace("\\", "/").split("/")[-1].strip()
    if not raw or raw in {".", ".."}:
        raise LibraryError("文件名不能为空")
    if raw.startswith(".") or raw.startswith("~$"):
        raise LibraryError("不能上传隐藏文件或 Office 临时文件")
    if any(ord(ch) < 32 or ch in '<>:"|?*' for ch in raw):
        raise LibraryError("文件名包含 Windows 不支持的字符")
    if len(raw) > 120:
        raise LibraryError("文件名过长（最多 120 个字符）")
    suffix = Path(raw).suffix.lower()
    if suffix in {".ppt", ".doc"}:
        raise LibraryError(
            "暂不支持旧版 Office 二进制格式（.ppt/.doc）；"
            "请另存为 .pptx/.docx 后再上传"
        )
    if suffix not in SUPPORTED_SUFFIXES:
        raise LibraryError(
            f"当前仅支持上传 {SUPPORTED_FORMATS_LABEL} 文件"
            "（.pdf / .pptx / .docx / .md / .markdown）"
        )
    return raw


def save_uploaded_document(
    filename: str,
    data: bytes,
    *,
    overwrite: bool = False,
) -> dict:
    """保存上传的文档到资料库 uploads/；不负责本次同步。

    目标路径优先级：
    1. 已存在的 `uploads/<文件名>`（再次上传同名上传文件）；
    2. 资料库中唯一一个同名文件（便于通过上传更新已有文件）；
    3. 否则写入 `uploads/<文件名>`。

    返回 status：
      - saved：新建；
      - replaced：同名文件内容不同，已覆盖；
      - unchanged：同名文件内容完全相同，未改动；
      - conflict：同名文件已存在、内容不同且未允许覆盖。
    """
    name = _safe_upload_name(filename)
    if len(data) == 0:
        raise LibraryError("上传文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise LibraryError(
            f"文件过大（{len(data) / 1024 / 1024:.1f} MB）；"
            f"上限为 {MAX_UPLOAD_BYTES // 1024 // 1024} MB"
        )

    library = library_dir()
    uploads = library / UPLOAD_SUBDIR
    sha256 = _sha256_bytes(data)

    # 上传写入与 sync 共用同一把锁：避免 sync 已读取旧指纹后才解析到新文件，
    # 也避免并发上传/同步在“检查同名→写文件”之间互相覆盖。
    with _sync_lock(state_dir()):
        uploads.mkdir(parents=True, exist_ok=True)

        target = uploads / name
        if not target.exists():
            same_name = [
                candidate
                for candidate in _iter_library_files(library)
                if candidate.name.casefold() == name.casefold()
            ]
            if len(same_name) == 1:
                target = same_name[0]
            elif len(same_name) > 1:
                raise LibraryError(
                    "资料库中存在多个同名文件，无法确定要覆盖哪一个；"
                    "请重命名上传文件，或直接在资料库目录修改目标文件"
                )
        source = target.relative_to(library).as_posix()
        existed = target.exists()
        status = "saved"

        if existed:
            try:
                old_sha = _sha256_file(target)
            except OSError as exc:
                raise LibraryError(f"无法读取已有文件：{exc}") from exc
            if old_sha == sha256:
                return {
                    "status": "unchanged",
                    "source": source,
                    "sha256": sha256,
                    "path": str(target),
                }
            if not overwrite:
                return {
                    "status": "conflict",
                    "source": source,
                    "sha256": sha256,
                    "path": str(target),
                }
            status = "replaced"

        # 临时文件以 .uploading 结尾（不在支持的后缀里），扫描器不会提前看到。
        temp = uploads / f".{name}.{uuid.uuid4().hex[:8]}.uploading"
        try:
            temp.write_bytes(data)
            os.replace(temp, target)
        finally:
            if temp.exists():
                try:
                    temp.unlink()
                except OSError:
                    pass

        return {
            "status": status,
            "source": source,
            "sha256": sha256,
            "path": str(target),
        }


# 兼容上一版函数名；新代码请使用 save_uploaded_document。
save_uploaded_pdf = save_uploaded_document


# ---------------------------------------------------------------------------
# 单文档处理
# ---------------------------------------------------------------------------

def _embed_texts(model, texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def _load_embedding_model():
    # 与 build_index/retrieval 保持同一个项目内模型缓存目录。
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def _common_chunk_meta(
    chunks: list[dict],
    *,
    doc_id: str,
    source: str,
    doc_version: str,
    profile: str,
    file_type: str,
    parser_version: str,
) -> None:
    for chunk in chunks:
        chunk["doc_id"] = doc_id
        chunk["source"] = source
        chunk["file_type"] = file_type
        chunk["doc_version"] = doc_version
        chunk["parser_profile"] = profile
        chunk["parser_version"] = parser_version
        chunk["chunker_version"] = CHUNKER_VERSION


def _process_document(
    path: Path,
    rel_source: str,
    doc_id: str,
    info: dict,
    state: Path,
    model,
) -> dict:
    """解析、切块、embedding 一个文档，写入 per-doc artifact 并返回登记记录。"""
    sha256 = info["sha256"]
    version = sha256[:16]
    file_type = _file_type_for_source(rel_source)
    if file_type is None:
        raise LibraryError(f"不支持的文件类型：{Path(rel_source).suffix or '(无扩展名)'}")
    parser_version = PARSER_VERSIONS[file_type]

    if file_type == "pdf":
        records, profile = parse_pdf_document(path, doc_id, rel_source)
    elif file_type == "pptx":
        records, profile = parse_pptx_document(path, doc_id, rel_source)
    elif file_type == "docx":
        records, profile = parse_docx_document(path, doc_id, rel_source)
    elif file_type == "markdown":
        records, profile = parse_markdown_document(path, doc_id, rel_source)
    else:  # pragma: no cover - _file_type_for_source 已限制范围
        raise LibraryError(f"不支持的文档类型：{file_type}")

    indexable = [record for record in records if record["indexable"]]
    if not indexable:
        label = FILE_TYPE_LABELS.get(file_type, file_type)
        raise LibraryError(
            f"{label} 没有可提取的文本内容"
            "（可能是扫描件、纯图片、空文档或只含标题）"
        )

    if profile == "slides":
        heading_chunks = build_heading_chunks(records, doc_version=version)
    else:
        heading_chunks = build_generic_heading_chunks(
            records, doc_version=version
        )
    fixed_chunks = build_fixed_chunks(records, doc_version=version)
    if not heading_chunks:
        raise LibraryError("未能生成标题感知 chunks")

    _common_chunk_meta(
        heading_chunks,
        doc_id=doc_id,
        source=rel_source,
        doc_version=version,
        profile=profile,
        file_type=file_type,
        parser_version=parser_version,
    )
    _common_chunk_meta(
        fixed_chunks,
        doc_id=doc_id,
        source=rel_source,
        doc_version=version,
        profile=profile,
        file_type=file_type,
        parser_version=parser_version,
    )

    chunks_by_strategy = {
        "heading": heading_chunks,
        "fixed": fixed_chunks,
    }
    vectors_by_strategy = {}
    for strategy in STRATEGIES:
        texts = [chunk["text"] for chunk in chunks_by_strategy[strategy]]
        vectors_by_strategy[strategy] = _embed_texts(model, texts)

    # 解析/编码期间用户可能绕过锁直接编辑文件；发布前再核对一次内容哈希，
    # 避免把“旧 sha 的登记 + 新内容的 chunks”写进同一快照。下一次 sync 再处理。
    try:
        latest_sha = _sha256_file(path)
    except OSError as exc:
        raise LibraryError(f"文件在同步期间不可读：{exc}") from exc
    if latest_sha != sha256:
        raise LibraryError("文件在同步期间发生变化，请重新同步")

    temp = state / ".staging" / f"{doc_id}-{uuid.uuid4().hex[:8]}"
    temp.mkdir(parents=True, exist_ok=True)
    try:
        _write_jsonl(temp / "pages.jsonl", records)
        for strategy in STRATEGIES:
            _write_jsonl(
                temp / f"chunks_{strategy}.jsonl",
                chunks_by_strategy[strategy],
            )
            np.save(
                temp / f"vectors_{strategy}.npy",
                vectors_by_strategy[strategy],
            )
        meta = {
            "doc_id": doc_id,
            "source": rel_source,
            "sha256": sha256,
            "version": version,
            "parser_profile": profile,
            "file_type": file_type,
            "parser_version": parser_version,
            "chunker_version": CHUNKER_VERSION,
            "embedding_model": MODEL_NAME,
            "chunk_counts": {
                strategy: len(chunks_by_strategy[strategy])
                for strategy in STRATEGIES
            },
        }
        _write_json_atomic(temp / "meta.json", meta)

        dest = state / "docs" / doc_id / version
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(temp, dest)
    finally:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)

    return {
        "doc_id": doc_id,
        "source": rel_source,
        "file_type": file_type,
        "sha256": sha256,
        "version": version,
        "size": info["size"],
        "mtime_ns": info["mtime_ns"],
        "status": "indexed",
        "error": None,
        "attempted_hash": sha256,
        "parser_profile": profile,
        "parser_version": parser_version,
        "chunker_version": CHUNKER_VERSION,
        "embedding_model": MODEL_NAME,
        "chunk_counts": {
            strategy: len(chunks_by_strategy[strategy])
            for strategy in STRATEGIES
        },
        "artifacts": _state_relative(dest),
        "indexed_at": _now(),
    }


# ---------------------------------------------------------------------------
# 快照发布会话
# ---------------------------------------------------------------------------

def _snapshot_paths(snapshot_dir: Path, strategy: str) -> dict:
    return {
        "chunks_file": _manifest_path_string(
            snapshot_dir / f"chunks_{strategy}.jsonl"
        ),
        "index_file": _manifest_path_string(
            snapshot_dir / f"faiss_{strategy}.index"
        ),
        "vectors_file": _manifest_path_string(
            snapshot_dir / f"embeddings_{strategy}.npy"
        ),
    }


def _build_snapshot(
    state: Path,
    generation: str,
    active_records: list[dict],
) -> tuple[dict, dict]:
    """按 active 文档重建可供现有检索器加载的完整快照。"""
    snapshots = state / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    temp = snapshots / f".{generation}.tmp"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)

    try:
        collections = {}
        counts = {}
        for strategy in STRATEGIES:
            all_chunks: list[dict] = []
            vector_parts: list[np.ndarray] = []

            for record in active_records:
                artifact = _artifact_dir(record)
                chunks = _read_jsonl(artifact / f"chunks_{strategy}.jsonl")
                vectors = np.load(artifact / f"vectors_{strategy}.npy")
                if vectors.dtype != np.float32:
                    vectors = vectors.astype(np.float32)
                if len(chunks) != int(vectors.shape[0]):
                    raise LibraryError(
                        f"{record['doc_id']} 的 {strategy} chunk 与向量数量不一致"
                    )
                if not chunks:
                    continue
                all_chunks.extend(chunks)
                vector_parts.append(vectors)

            if vector_parts:
                vectors = np.ascontiguousarray(
                    np.vstack(vector_parts), dtype=np.float32
                )
            else:
                vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

            chunks_file = temp / f"chunks_{strategy}.jsonl"
            vectors_file = temp / f"embeddings_{strategy}.npy"
            index_file = temp / f"faiss_{strategy}.index"
            _write_jsonl(chunks_file, all_chunks)
            np.save(vectors_file, vectors)

            index = faiss.IndexFlatIP(EMBEDDING_DIM)
            if len(vectors):
                index.add(vectors)
            faiss.write_index(index, str(index_file))

            check = faiss.read_index(str(index_file))
            if check.ntotal != len(all_chunks) or check.d != EMBEDDING_DIM:
                raise LibraryError(f"{strategy} 索引自检失败")
            counts[strategy] = len(all_chunks)
            collections[strategy] = {
                **_snapshot_paths(temp, strategy),
                "count": len(all_chunks),
                "rows_follow_chunk_file_order": True,
            }

        manifest = {
            "schema_version": 2,
            "generation": generation,
            "built_at": _now(),
            "library_root": str(library_dir()),
            "model": MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "max_seq_length": MAX_SEQ_LENGTH,
            "similarity": "cosine (inner product on L2-normalized vectors)",
            "index_type": "faiss.IndexFlatIP",
            "normalized": True,
            "document_prefix": "",
            "query_instruction": QUERY_INSTRUCTION,
            "parser_version": PARSER_VERSION,
            "parser_versions": dict(PARSER_VERSIONS),
            "chunker_version": CHUNKER_VERSION,
            "parser_profiles": {
                record["doc_id"]: record.get("parser_profile")
                for record in active_records
            },
            "documents": [
                {
                    "doc_id": record["doc_id"],
                    "source": record["source"],
                    "file_type": record.get("file_type"),
                    "parser_profile": record.get("parser_profile"),
                    "parser_version": record.get("parser_version"),
                    "sha256": record["sha256"],
                    "version": record["version"],
                    "chunk_counts": record["chunk_counts"],
                }
                for record in active_records
            ],
            "collections": collections,
        }
        _write_json_atomic(temp / "embedding_manifest.json", manifest)

        final_dir = snapshots / generation
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(temp, final_dir)

        # 将 manifest 中的临时路径替换为最终快照路径。
        for strategy in STRATEGIES:
            manifest["collections"][strategy].update(
                _snapshot_paths(final_dir, strategy)
            )
        _write_json_atomic(final_dir / "embedding_manifest.json", manifest)
        return manifest, counts
    finally:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)


def _cleanup_snapshots(state: Path, keep_generation: str, keep: int = 2) -> None:
    snapshots = state / "snapshots"
    if not snapshots.is_dir():
        return
    candidates = sorted(
        (p for p in snapshots.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    kept = []
    if keep_generation:
        current = snapshots / keep_generation
        if current.is_dir():
            kept.append(current)
    for path in candidates:
        if path in kept:
            continue
        if len(kept) >= keep:
            shutil.rmtree(path, ignore_errors=True)
        else:
            kept.append(path)


def _cleanup_artifacts(state: Path, active_records: list[dict]) -> None:
    """删除不再被任何 active 文档引用的 per-doc 版本目录。

    不依赖 registry 历史，因此在“当前指针写入失败/崩溃恢复”等场景下
    也能清掉孤儿 artifacts。
    """
    keep = {
        (state / record["artifacts"]).resolve()
        for record in active_records
        if record.get("artifacts")
    }
    docs_root = state / "docs"
    if docs_root.is_dir():
        for version_dir in list(docs_root.glob("*/*")):
            if not version_dir.is_dir():
                continue
            if version_dir.resolve() in keep:
                continue
            shutil.rmtree(version_dir, ignore_errors=True)
        for doc_dir in list(docs_root.iterdir()):
            if doc_dir.is_dir():
                try:
                    if not any(doc_dir.iterdir()):
                        doc_dir.rmdir()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# 主同步入口
# ---------------------------------------------------------------------------

def sync_library(
    *,
    force: bool = False,
    retry_failed: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """扫描资料库并增量更新索引。

    - 未变化的文档复用已有 chunks/向量；
    - 新增/修改的文档只重新解析、chunk、embedding 自己；
    - 失败文档默认不再自动重试；``retry_failed=True`` 或文件哈希变化时重试；
    - 删除的文档不再进入 active 集合；
    - 出错文档记录 failed，不阻塞其他文件，但旧 chunks 不再保留；
    - 全部完成后以 current.json 原子切换 generation。

    返回摘要（可直接用于 UI/CLI 展示）。
    """
    started = time.perf_counter()
    library = library_dir()
    state = state_dir()
    library.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    def note(message: str) -> None:
        if progress:
            progress(message)

    with _sync_lock(state):
        registry = load_registry()
        old_docs: dict = dict(registry.get("documents") or {})
        old_generation = registry.get("generation")

        paths = _iter_library_files(library)
        scanned: dict[str, tuple[Path, dict]] = {}
        scan_errors: dict[str, str] = {}
        for path in paths:
            rel = path.relative_to(library).as_posix()
            try:
                info = _fingerprint(path)
            except Exception as exc:  # noqa: BLE001 - 单个不可读文件不阻塞其他文件
                scan_errors[rel] = f"{type(exc).__name__}: {exc}"
                info = {}
            scanned[rel] = (path, info)

        note(f"扫描资料库：发现 {len(scanned)} 个支持的文件")

        # 选择/保留 doc_id，保证同一路径稳定，也避免极端情况下碰撞。
        used_ids: set[str] = set()
        doc_ids: dict[str, str] = {}
        for rel in sorted(scanned, key=_natural_key):
            old = old_docs.get(rel)
            candidate = (old or {}).get("doc_id") or _doc_id_for_source(rel)
            if candidate in used_ids:
                candidate = (
                    f"{candidate}-{hashlib.sha1(rel.casefold().encode()).hexdigest()[:6]}"
                )
            used_ids.add(candidate)
            doc_ids[rel] = candidate

        added: list[str] = []
        modified: list[str] = []
        deleted: list[str] = []
        failed: list[dict] = []
        unchanged = 0
        skipped_failed = 0
        new_docs: dict[str, dict] = {}
        model = None

        for rel in sorted(scanned, key=_natural_key):
            path, info = scanned[rel]
            old = old_docs.get(rel)
            doc_id = doc_ids[rel]
            if "sha256" not in info:
                # 扫描阶段不可读（权限/文件锁等）：标记失败，不沿用旧 chunks；
                # attempted_hash 置空，下一次同步会重新尝试读取。
                error = scan_errors.get(rel, "文件不可读")
                record = _failed_record(
                    doc_id,
                    rel,
                    (old or {}).get("sha256", ""),
                    (old or {}).get("size", 0),
                    (old or {}).get("mtime_ns", 0),
                    error,
                    old_record=old,
                )
                record["attempted_hash"] = None
                new_docs[rel] = record
                failed.append({"source": rel, "error": error[:300]})
                (added if old is None else modified).append(rel)
                continue

            sha = info["sha256"]

            if _is_reusable(old, sha) and not force:
                new_docs[rel] = dict(old)
                unchanged += 1
                continue

            if _should_skip_failed(old, sha, force, retry_failed):
                new_docs[rel] = dict(old)
                skipped_failed += 1
                continue

            if model is None:
                note("加载 embedding 模型…")
                model = _load_embedding_model()

            note(f"处理：{rel}")
            try:
                record = _process_document(
                    path, rel, doc_id, info, state, model
                )
                new_docs[rel] = record
                if old is None:
                    added.append(rel)
                else:
                    modified.append(rel)
            except Exception as exc:  # noqa: BLE001 - 单个文件失败不应中断整个同步
                error = f"{type(exc).__name__}: {exc}"
                new_docs[rel] = _failed_record(
                    doc_id,
                    rel,
                    sha,
                    info["size"],
                    info["mtime_ns"],
                    error,
                    old_record=old,
                )
                failed.append({"source": rel, "error": error[:300]})
                if old is None:
                    added.append(rel)
                else:
                    modified.append(rel)

        for rel in sorted(set(old_docs) - set(scanned), key=_natural_key):
            deleted.append(rel)

        active_records = [
            record
            for record in new_docs.values()
            if record.get("status") == "indexed"
        ]
        active_records.sort(key=lambda r: _natural_key(r["source"]))

        try:
            current_gen = active_generation()
        except FileNotFoundError:
            # current.json 存在但快照丢失/损坏：允许 sync 重新发布来修复；
            # 检索器会明确报错，不会静默回退 legacy。
            current_gen = "__invalid__"
        try:
            manifest_available = active_manifest_path().is_file()
        except FileNotFoundError:
            manifest_available = False
        previous_gen = old_generation if old_generation is not None else "legacy"
        changed = bool(added or modified or deleted or failed)
        needs_publish = bool(
            changed
            or force
            or current_gen != previous_gen
            or not (state / "registry.json").is_file()
            or not manifest_available
        )

        generation = old_generation
        published = False
        chunk_counts: dict[str, int] = {}
        if needs_publish:
            generation = (
                f"gen-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                f"{uuid.uuid4().hex[:6]}"
            )
            note("生成新索引快照…")
            manifest, chunk_counts = _build_snapshot(
                state, generation, active_records
            )
            registry_docs = new_docs
            new_registry = {
                "schema_version": 1,
                "generation": generation,
                "updated_at": _now(),
                "documents": registry_docs,
                "last_sync": {
                    "added": added,
                    "modified": modified,
                    "deleted": deleted,
                    "failed": failed,
                },
            }
            # 先原子切换 current.json（检索器的唯一提交点），再写 registry；
            # 若当前指针写入失败，旧 registry 仍与旧快照一致，不会出现
            # “登记表已删文档、检索仍能搜到”的状态。registry 写失败时下一次
            # sync 会发现 generation 不一致并重建/修复。
            _write_json_atomic(
                state / "current.json",
                {
                    "generation": generation,
                    "snapshot": f"snapshots/{generation}",
                    "published_at": _now(),
                    "documents": len(active_records),
                    "chunks": chunk_counts,
                    "manifest": _manifest_path_string(
                        state / "snapshots" / generation / "embedding_manifest.json"
                    ),
                },
            )
            published = True
            _write_json_atomic(state / "registry.json", new_registry)
            chunk_counts = {
                strategy: int(manifest["collections"][strategy]["count"])
                for strategy in STRATEGIES
            }
            _cleanup_snapshots(state, generation)
            _cleanup_artifacts(state, active_records)
            registry = new_registry
        else:
            # 无变化时从当前 active manifest 读取真实计数。
            try:
                manifest = json.loads(
                    active_manifest_path().read_text(encoding="utf-8")
                )
                chunk_counts = {
                    strategy: int(
                        manifest.get("collections", {})
                        .get(strategy, {})
                        .get("count", 0)
                    )
                    for strategy in STRATEGIES
                }
            except (OSError, json.JSONDecodeError, KeyError):
                chunk_counts = {strategy: 0 for strategy in STRATEGIES}

        duration = round(time.perf_counter() - started, 2)
        return {
            "changed": changed,
            "published": published,
            "generation": generation,
            "added": added,
            "modified": modified,
            "deleted": deleted,
            "failed": failed,
            "unchanged": unchanged,
            "skipped_failed": skipped_failed,
            "documents": len(active_records),
            "failed_documents": sum(
                1
                for record in new_docs.values()
                if record.get("status") == "failed"
            ),
            "chunks": chunk_counts,
            "duration_seconds": duration,
        }


# ---------------------------------------------------------------------------
# UI 用状态摘要
# ---------------------------------------------------------------------------

def library_status() -> dict:
    """读取当前资料库/登记表摘要；不触发扫描或模型加载。"""
    registry = load_registry()
    documents = registry.get("documents") or {}
    current = read_current()
    docs = []
    for rel in sorted(documents, key=_natural_key):
        record = documents[rel]
        docs.append(
            {
                "source": rel,
                "file_type": record.get("file_type") or "pdf",
                "parser_profile": record.get("parser_profile"),
                "status": record.get("status"),
                "error": record.get("error"),
                "chunks": record.get("chunk_counts", {}),
            }
        )
    return {
        "library_dir": str(library_dir()),
        "generation": (current or {}).get("generation")
        or registry.get("generation"),
        "updated_at": registry.get("updated_at"),
        "last_sync": registry.get("last_sync", {}),
        "documents": docs,
        "indexed": sum(
            1 for record in documents.values() if record.get("status") == "indexed"
        ),
        "failed": sum(
            1 for record in documents.values() if record.get("status") == "failed"
        ),
        "current": current,
    }
