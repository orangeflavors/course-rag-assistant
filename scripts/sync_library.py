r"""资料库同步 CLI：扫描 data/library（PDF/PPTX/DOCX/Markdown）、增量入库并发布新索引快照。

用法：
    .\.venv\Scripts\python.exe scripts\sync_library.py sync
    .\.venv\Scripts\python.exe scripts\sync_library.py sync --force
    .\.venv\Scripts\python.exe scripts\sync_library.py status
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.library import library_status, sync_library  # noqa: E402


def print_status() -> None:
    status = library_status()
    print(f"资料库目录：{status['library_dir']}")
    print(f"当前 generation：{status.get('generation')}")
    print(f"已索引：{status['indexed']}；失败：{status['failed']}")
    if status.get("updated_at"):
        print(f"上次同步：{status['updated_at']}")
    for doc in status["documents"]:
        counts = doc.get("chunks") or {}
        if doc.get("status") == "indexed":
            kind = str(doc.get("file_type") or "pdf").upper()
            if kind == "MARKDOWN":
                kind = "MD"
            print(
                f"  [indexed] [{kind}] {doc['source']} | "
                f"标题块 {counts.get('heading', 0)}，"
                f"固定块 {counts.get('fixed', 0)}"
            )
        else:
            print(f"  [{doc.get('status')}] {doc['source']}")
            if doc.get("error"):
                print(f"      {doc['error']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="多格式资料库增量同步（PDF / PPTX / DOCX / Markdown）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sync_parser = sub.add_parser("sync", help="扫描资料库并发布新快照")
    sync_parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新解析、切块并 embedding 所有文档",
    )
    sync_parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="重试上次失败的文档；不重建未变化文档",
    )
    sync_parser.add_argument(
        "--json", action="store_true", help="只输出 JSON 摘要"
    )

    sub.add_parser("status", help="查看当前登记表和索引状态")

    args = parser.parse_args()

    if args.command == "status":
        print_status()
        return

    started = time.perf_counter()
    result = sync_library(
        force=args.force,
        retry_failed=args.retry_failed,
        progress=None if args.json else (lambda msg: print(f"[sync] {msg}", flush=True)),
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("\n===== 同步摘要 =====")
        print(f"generation：{result['generation']}")
        print(
            f"新增 {len(result['added'])}，修改 {len(result['modified'])}，"
            f"删除 {len(result['deleted'])}，失败 {len(result['failed'])}，"
            f"未变 {result['unchanged']}，跳过失败 {result['skipped_failed']}"
        )
        print(
            f"当前索引：{result['documents']} 个文档；"
            f"标题块 {result['chunks'].get('heading', 0)}，"
            f"固定块 {result['chunks'].get('fixed', 0)}"
        )
        print(f"是否发布新快照：{result['published']}；耗时 {result['duration_seconds']:.1f}s")
        for item in result["failed"]:
            print(f"  [failed] {item['source']}: {item['error']}")
    if not args.json:
        print(f"总耗时：{time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
