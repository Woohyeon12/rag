from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from pypdf import PdfReader

try:
    from openai import AsyncOpenAI
except Exception:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore[assignment]


CHUNK_CHARS = 1400
CHUNK_OVERLAP_CHARS = 220
MAX_PDF_BYTES = 32 * 1024 * 1024
PDF_TIMEOUT = httpx.Timeout(90.0, connect=20.0)
BACKEND_KEY = "openai:text-embedding-3-small:1536"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMENSIONS = 1536
MAX_PARAGRAPH_UNIT_CHARS = 800

if hasattr(os.sys.stdout, "reconfigure"):
    os.sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(os.sys.stderr, "reconfigure"):
    os.sys.stderr.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class Chunk:
    chunk_index: int
    page_from: int | None
    page_to: int | None
    text: str
    content_hash: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    text = "".join(ch for ch in text if not 0xD800 <= ord(ch) <= 0xDFFF)
    return re.sub(r"\s+", " ", text).strip()


def safe_print(message: str) -> None:
    text = str(message)
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))


def clean_pdf_page_text(text: str) -> str:
    text = "".join(ch for ch in text if not 0xD800 <= ord(ch) <= 0xDFFF)
    text = text.replace("\x00", "")
    text = text.replace("-\n", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_url(row: sqlite3.Row) -> str | None:
    pdf_url = row["pdf_url"]
    if pdf_url:
        return str(pdf_url)
    external_ids = json.loads(row["external_ids_json"] or "{}")
    arxiv_id = external_ids.get("arxiv") or external_ids.get("ArXiv")
    if arxiv_id:
        return f"https://arxiv.org/pdf/{str(arxiv_id).strip()}.pdf"
    url = row["url"]
    if url and "arxiv.org/abs/" in str(url):
        return str(url).replace("/abs/", "/pdf/") + ".pdf"
    return None


async def download_pdf(client: httpx.AsyncClient, url: str) -> bytes:
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        content_type = (response.headers.get("content-type") or "").lower()
        if content_type and "pdf" not in content_type and "octet-stream" not in content_type:
            raise RuntimeError(f"PDF가 아닌 응답을 받았습니다. content-type={content_type}")
        content_length = response.headers.get("content-length")
        if content_length and int(content_length) > MAX_PDF_BYTES:
            raise RuntimeError("PDF 파일이 너무 커서 가져올 수 없습니다.")
        parts: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > MAX_PDF_BYTES:
                raise RuntimeError("PDF 파일이 너무 커서 가져올 수 없습니다.")
            parts.append(chunk)
        payload = b"".join(parts)
        if not payload.startswith(b"%PDF-"):
            raise RuntimeError("PDF 헤더가 없는 응답이라 본문 인덱싱을 건너뜁니다.")
        return payload


def extract_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = clean_pdf_page_text(page.extract_text() or "")
        if text:
            pages.append((idx, text))
    return pages


def paragraph_units(page_number: int, text: str) -> list[tuple[int, str]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    paragraphs = [normalize_whitespace(part) for part in re.split(r"\n\s*\n", normalized) if normalize_whitespace(part)]
    units: list[tuple[int, str]] = []
    for paragraph in paragraphs:
        if len(paragraph) <= 900:
            units.append((page_number, paragraph))
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        buffer = ""
        for sentence in sentences:
            sentence = normalize_whitespace(sentence)
            if not sentence:
                continue
            if len(sentence) > MAX_PARAGRAPH_UNIT_CHARS:
                if buffer:
                    units.append((page_number, buffer))
                    buffer = ""
                for start in range(0, len(sentence), MAX_PARAGRAPH_UNIT_CHARS):
                    piece = sentence[start : start + MAX_PARAGRAPH_UNIT_CHARS].strip()
                    if piece:
                        units.append((page_number, piece))
                continue
            candidate = sentence if not buffer else f"{buffer} {sentence}"
            if buffer and len(candidate) > 900:
                units.append((page_number, buffer))
                buffer = sentence
            else:
                buffer = candidate
        if buffer:
            units.append((page_number, buffer))
    return units


def build_chunks(pages: list[tuple[int, str]]) -> tuple[str, list[Chunk]]:
    units: list[tuple[int, str]] = []
    extracted_text_parts: list[str] = []
    for page_number, text in pages:
        extracted_text_parts.append(text)
        units.extend(paragraph_units(page_number, text))

    extracted_text = "\n\n".join(extracted_text_parts).strip()
    if not units:
        return extracted_text, []

    chunks: list[Chunk] = []
    buffer_units: list[tuple[int, str]] = []
    buffer_text = ""

    def flush() -> None:
        nonlocal buffer_units, buffer_text
        if not buffer_units or not buffer_text.strip():
            return
        chunk_index = len(chunks)
        pages_in_chunk = [page for page, _ in buffer_units]
        chunk_text = buffer_text.strip()
        chunks.append(
            Chunk(
                chunk_index=chunk_index,
                page_from=min(pages_in_chunk) if pages_in_chunk else None,
                page_to=max(pages_in_chunk) if pages_in_chunk else None,
                text=chunk_text,
                content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
            )
        )
        overlap_text = chunk_text[-CHUNK_OVERLAP_CHARS:].strip()
        if overlap_text:
            buffer_units = [(pages_in_chunk[-1], overlap_text)]
            buffer_text = overlap_text
        else:
            buffer_units = []
            buffer_text = ""

    for page_number, unit_text in units:
        candidate = unit_text if not buffer_text else f"{buffer_text}\n\n{unit_text}"
        if buffer_text and len(candidate) > CHUNK_CHARS:
            flush()
            candidate = unit_text if not buffer_text else f"{buffer_text}\n\n{unit_text}"
        buffer_units.append((page_number, unit_text))
        buffer_text = candidate

    flush()
    return extracted_text, chunks


async def embed_chunks(client: AsyncOpenAI, chunk_texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    batch_size = 64
    for start in range(0, len(chunk_texts), batch_size):
        batch = chunk_texts[start : start + batch_size]
        response = await client.embeddings.create(
            model=EMBED_MODEL,
            input=batch,
            dimensions=EMBED_DIMENSIONS,
        )
        vectors.extend([item.embedding for item in response.data])
    return vectors


def upsert_fulltext_failure(conn: sqlite3.Connection, paper_id: int, source_url: str | None, error_text: str) -> None:
    now = utc_now_iso()
    conn.execute(
        """
        insert into paper_fulltexts (
            paper_id, source_url, extraction_status, page_count, chunk_count,
            extracted_text, content_hash, extraction_error, created_at, updated_at
        ) values (?, ?, 'failed', null, 0, null, null, ?, ?, ?)
        on conflict(paper_id) do update set
            source_url=excluded.source_url,
            extraction_status='failed',
            page_count=null,
            chunk_count=0,
            extracted_text=null,
            content_hash=null,
            extraction_error=excluded.extraction_error,
            updated_at=excluded.updated_at
        """,
        (paper_id, source_url, error_text[:1000], now, now),
    )


def write_indexed_rows(
    conn: sqlite3.Connection,
    paper_id: int,
    source_url: str | None,
    extracted_text: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> None:
    now = utc_now_iso()
    cur = conn.cursor()
    cur.execute("delete from paper_chunk_embeddings where chunk_id in (select id from paper_chunks where paper_id = ?)", (paper_id,))
    cur.execute("delete from paper_chunks where paper_id = ?", (paper_id,))

    chunk_ids: list[int] = []
    for chunk in chunks:
        cur.execute(
            """
            insert into paper_chunks (
                paper_id, chunk_index, page_from, page_to, chunk_text, content_hash, created_at, updated_at
            ) values (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (paper_id, chunk.chunk_index, chunk.page_from, chunk.page_to, chunk.text, chunk.content_hash, now, now),
        )
        chunk_ids.append(int(cur.lastrowid))

    for chunk_id, chunk, vector in zip(chunk_ids, chunks, vectors, strict=True):
        cur.execute(
            """
            insert into paper_chunk_embeddings (
                chunk_id, backend_key, embedding_model, dimensions, vector_json, content_hash, updated_at
            ) values (?, ?, ?, ?, ?, ?, ?)
            """,
            (chunk_id, BACKEND_KEY, EMBED_MODEL, EMBED_DIMENSIONS, json.dumps(vector), chunk.content_hash, now),
        )

    extracted_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
    cur.execute(
        """
        insert into paper_fulltexts (
            paper_id, source_url, extraction_status, page_count, chunk_count,
            extracted_text, content_hash, extraction_error, created_at, updated_at
        ) values (?, ?, 'indexed', ?, ?, ?, ?, null, ?, ?)
        on conflict(paper_id) do update set
            source_url=excluded.source_url,
            extraction_status='indexed',
            page_count=excluded.page_count,
            chunk_count=excluded.chunk_count,
            extracted_text=excluded.extracted_text,
            content_hash=excluded.content_hash,
            extraction_error=null,
            updated_at=excluded.updated_at
        """,
        (paper_id, source_url, max((chunk.page_to or 0) for chunk in chunks) if chunks else None, len(chunks), extracted_text, extracted_hash, now, now),
    )


async def process_one(
    row: sqlite3.Row,
    conn: sqlite3.Connection,
    pdf_client: httpx.AsyncClient,
    embed_client: AsyncOpenAI | None,
    db_lock: asyncio.Lock,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    paper_id = int(row["id"])
    title = str(row["title"])
    source_url = extract_pdf_url(row)
    if not source_url:
        message = "PDF URL이 없어 본문 인덱싱을 건너뜁니다."
        if not dry_run:
            async with db_lock:
                upsert_fulltext_failure(conn, paper_id, None, message)
                conn.commit()
        return {"paper_id": paper_id, "title": title, "status": "failed", "error": message}

    try:
        pdf_bytes = await download_pdf(pdf_client, source_url)
        pages = extract_pages(pdf_bytes)
        extracted_text, chunks = build_chunks(pages)
        if not pages or not extracted_text.strip():
            raise RuntimeError("PDF에서 읽을 수 있는 본문 텍스트가 없습니다.")
        if not chunks:
            raise RuntimeError("본문에서 청크를 만들지 못했습니다.")
        if embed_client is None:
            raise RuntimeError("OPENAI_API_KEY가 없어 청크 임베딩을 만들 수 없습니다.")
        vectors = await embed_chunks(embed_client, [chunk.text for chunk in chunks])
        if not dry_run:
            async with db_lock:
                write_indexed_rows(conn, paper_id, source_url, extracted_text, chunks, vectors)
                conn.commit()
        return {
            "paper_id": paper_id,
            "title": title,
            "status": "indexed",
            "page_count": len(pages),
            "chunk_count": len(chunks),
        }
    except Exception as exc:  # pragma: no cover - network/file dependent
        if not dry_run:
            async with db_lock:
                upsert_fulltext_failure(conn, paper_id, source_url, str(exc))
                conn.commit()
        return {"paper_id": paper_id, "title": title, "status": "failed", "error": str(exc)}


async def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk and index collected RAG/LoRA fulltexts.")
    parser.add_argument("--db", default=str(Path(os.environ["LOCALAPPDATA"]) / "PaperRadar" / "papers.db"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--report", default=str(Path("reports") / "rag-lora-fulltext-index-latest.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-new", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-index matching papers even when they are already indexed or failed.")
    parser.add_argument("--paper-id", action="append", type=int, default=[], help="Limit indexing to a specific paper id. Can be passed more than once.")
    args = parser.parse_args()

    db_path = Path(args.db)
    report_path = Path(args.report)
    started_at = utc_now_iso()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    where_clauses = [
        "json_extract(p.raw_json, '$.collector.tags') is not null",
        "coalesce(p.pdf_url,'') != ''",
    ]
    if not args.force:
        where_clauses.append("coalesce(f.extraction_status,'missing') not in ('indexed', 'failed')")
    if args.only_new:
        where_clauses.append("p.id >= 769")
    if args.paper_id:
        paper_ids = ", ".join(str(paper_id) for paper_id in sorted(set(args.paper_id)))
        where_clauses.append(f"p.id in ({paper_ids})")
    sql = f"""
        select p.id, p.title, p.pdf_url, p.url, p.external_ids_json, f.extraction_status
        from papers p
        left join paper_fulltexts f on f.paper_id = p.id
        where {' and '.join(where_clauses)}
        order by p.id asc
    """
    rows = conn.execute(sql).fetchall()
    if args.limit:
        rows = rows[: args.limit]

    api_key = os.environ.get("OPENAI_API_KEY")
    embed_client = AsyncOpenAI(api_key=api_key) if (api_key and AsyncOpenAI is not None) else None
    pdf_client = httpx.AsyncClient(timeout=PDF_TIMEOUT, follow_redirects=True, headers={"User-Agent": "PaperRadarFulltextIndexer/1.0"})

    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    db_lock = asyncio.Lock()
    results: list[dict[str, Any]] = []

    async def worker(target_row: sqlite3.Row) -> dict[str, Any]:
        async with semaphore:
            return await process_one(target_row, conn, pdf_client, embed_client, db_lock, dry_run=args.dry_run)

    tasks = [asyncio.create_task(worker(row)) for row in rows]
    for task in asyncio.as_completed(tasks):
        result = await task
        results.append(result)
        status = result["status"]
        if status == "indexed":
            safe_print(f"[indexed] {result['paper_id']}: {result['title']} / chunks={result['chunk_count']}")
        else:
            safe_print(f"[failed] {result['paper_id']}: {result['title']} / {result.get('error')}")

    await pdf_client.aclose()
    if embed_client is not None:
        await embed_client.close()

    summary = {
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "db_path": str(db_path),
        "target_count": len(rows),
        "indexed": sum(1 for item in results if item["status"] == "indexed"),
        "failed": sum(1 for item in results if item["status"] == "failed"),
        "dry_run": args.dry_run,
        "concurrency": args.concurrency,
        "only_new": args.only_new,
        "items": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    conn.close()

    safe_print("\n=== FULLTEXT INDEX SUMMARY ===")
    safe_print(json.dumps({k: v for k, v in summary.items() if k != "items"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
