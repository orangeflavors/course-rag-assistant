"""项目路径与活动索引位置。

旧版离线脚本仍写入 `data/index/embedding_manifest.json`；
新版资料库同步会把发布快照写到 `data/library_state/current.json`
指向的位置。只要存在 current.json，所有检索器就优先使用新快照。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_dir(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def library_dir() -> Path:
    """资料库原始文件目录（唯一真源），可通过 RAG_LIBRARY_DIR 覆盖。"""
    return _env_dir("RAG_LIBRARY_DIR", ROOT / "data" / "library")


def state_dir() -> Path:
    """资料库派生状态目录，可通过 RAG_STATE_DIR 覆盖。"""
    return _env_dir("RAG_STATE_DIR", ROOT / "data" / "library_state")


def legacy_manifest_path() -> Path:
    """旧版流程的固定 manifest。"""
    return ROOT / "data" / "index" / "embedding_manifest.json"


def current_path() -> Path:
    """新版资料库的当前快照指针。"""
    return state_dir() / "current.json"


def read_current() -> dict | None:
    path = current_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def snapshot_manifest_path(snapshot: str) -> Path:
    path = Path(snapshot)
    if path.is_absolute():
        return path / "embedding_manifest.json"
    return state_dir() / path / "embedding_manifest.json"


def _resolve_current_state() -> tuple[dict, Path] | None:
    """解析资料库当前状态。

    - current.json 不存在：返回 None，由调用方回退 legacy；
    - current.json 存在但损坏，或指向的快照/manifest 不存在：明确抛错，
      不能静默回退旧索引，否则 UI 显示的是资料库而查询用的是旧 12 份 slides。
    """
    pointer = current_path()
    if not pointer.is_file():
        return None
    current = read_current()
    if not current or not current.get("snapshot"):
        raise FileNotFoundError(
            f"资料库指针损坏：{pointer}（缺少 snapshot 字段）"
        )
    manifest_path = snapshot_manifest_path(str(current["snapshot"]))
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"资料库当前快照不存在：{manifest_path}；"
            f"请运行 scripts/sync_library.py sync 修复索引"
        )
    return current, manifest_path


def active_manifest_path() -> Path:
    """返回当前生效的 embedding_manifest.json 路径。

    有资料库 current.json 时使用它指向的快照；只有 current.json 不存在时
    才回退到旧版 manifest。current.json 存在但损坏时抛 FileNotFoundError。
    返回的路径可能在调用之间变化，调用方应在加载检索器时重新解析。
    """
    resolved = _resolve_current_state()
    if resolved is not None:
        return resolved[1]
    return legacy_manifest_path()


def active_generation() -> str:
    """返回当前索引代次，用作 Streamlit 资源缓存的 key。"""
    resolved = _resolve_current_state()
    if resolved is not None:
        current, _ = resolved
        return str(current.get("generation") or current["snapshot"])

    manifest_path = legacy_manifest_path()
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "legacy"
        return str(manifest.get("generation", "legacy"))
    return "legacy"
