from __future__ import annotations

import argparse
import asyncio
from collections.abc import Iterable
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.db import init_db
from app.services.rag import index_paper_fulltext
from app.services.repository import list_papers, update_summary
from app.services.summarizer import summarize_paper
from app.services.vector_search import refresh_embeddings


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def safe_print(message: str) -> None:
    text = str(message)
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))


def fetch_all_papers(*, has_pdf: bool | None = None) -> list[dict]:
    items: list[dict] = []
    offset = 0
    page_size = 200
    while True:
        payload = list_papers(
            settings,
            source="all",
            days=None,
            has_pdf=has_pdf,
            limit=page_size,
            offset=offset,
            sort="recent",
        )
        batch = payload.get("items", [])
        if not batch:
            break
        items.extend(batch)
        offset += len(batch)
        if len(batch) < page_size:
            break
    return items


async def run_summaries(papers: Iterable[dict]) -> dict[str, object]:
    total = 0
    updated = 0
    failed: list[dict[str, object]] = []
    changed_ids: list[int] = []

    for paper in papers:
        total += 1
        paper_id = int(paper["id"])
        title = str(paper.get("title") or "제목 없음")
        try:
            summary = await summarize_paper(settings, paper)
            previous = str(paper.get("summary") or "").strip()
            if summary.strip() != previous:
                update_summary(settings, paper_id, summary)
                updated += 1
                changed_ids.append(paper_id)
            safe_print(f"[summary] {total}: {title}")
        except Exception as exc:
            failed.append({"paper_id": paper_id, "title": title, "error": str(exc)})
            safe_print(f"[summary:failed] {paper_id}: {title} / {exc}")

    reindex_result: dict[str, object] | None = None
    if changed_ids:
        reindex_result = await refresh_embeddings(
            settings,
            limit=len(changed_ids),
            force=True,
            paper_ids=changed_ids,
        )

    return {
        "total": total,
        "updated": updated,
        "failed": failed,
        "reindexed": reindex_result or {"reindexed": 0},
    }


async def run_fulltext(papers: Iterable[dict]) -> dict[str, object]:
    total = 0
    indexed = 0
    skipped = 0
    failed: list[dict[str, object]] = []

    for paper in papers:
        total += 1
        paper_id = int(paper["id"])
        title = str(paper.get("title") or "제목 없음")
        status = str(paper.get("fulltext_status") or "missing")
        if status == "indexed":
            skipped += 1
            safe_print(f"[fulltext:skip] {paper_id}: {title} / already indexed")
            continue
        if status == "extracting":
            skipped += 1
            safe_print(f"[fulltext:skip] {paper_id}: {title} / already running")
            continue
        try:
            result = await index_paper_fulltext(settings, paper_id, force=False)
            if result.get("status") in {"indexed", "cached", "reembedded"}:
                indexed += 1
            safe_print(f"[fulltext] {paper_id}: {title} / {result.get('status')}")
        except Exception as exc:
            failed.append({"paper_id": paper_id, "title": title, "error": str(exc)})
            safe_print(f"[fulltext:failed] {paper_id}: {title} / {exc}")

    return {
        "total": total,
        "indexed": indexed,
        "skipped": skipped,
        "failed": failed,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and fulltext-index stored papers in bulk.")
    parser.add_argument("--summaries-only", action="store_true", help="Run only summary generation.")
    parser.add_argument("--fulltext-only", action="store_true", help="Run only fulltext indexing.")
    args = parser.parse_args()

    init_db(settings.database_path)

    if args.summaries_only and args.fulltext_only:
        raise SystemExit("--summaries-only and --fulltext-only cannot be used together.")

    summary_result: dict[str, object] | None = None
    fulltext_result: dict[str, object] | None = None

    if not args.fulltext_only:
        all_papers = fetch_all_papers()
        safe_print(f"Loaded {len(all_papers)} stored papers for summary pass.")
        summary_result = await run_summaries(all_papers)

    if not args.summaries_only:
        pdf_papers = fetch_all_papers(has_pdf=True)
        safe_print(f"Loaded {len(pdf_papers)} PDF-backed papers for fulltext pass.")
        fulltext_result = await run_fulltext(pdf_papers)

    safe_print("\n=== BULK PREPARE SUMMARY ===")
    if summary_result is not None:
        safe_print(
            f"Summaries: total={summary_result['total']} updated={summary_result['updated']} "
            f"failed={len(summary_result['failed'])} embeddings={summary_result['reindexed'].get('reindexed', 0)}"
        )
    if fulltext_result is not None:
        safe_print(
            f"Fulltext: total={fulltext_result['total']} indexed={fulltext_result['indexed']} "
            f"skipped={fulltext_result['skipped']} failed={len(fulltext_result['failed'])}"
        )


if __name__ == "__main__":
    asyncio.run(main())
