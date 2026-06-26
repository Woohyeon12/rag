from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency at runtime
    OpenAI = None  # type: ignore[assignment]


ARXIV_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
OPENALEX_BASE = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
ARXIV_BASE = "https://export.arxiv.org/api/query"

RAG_QUERIES = [
    "retrieval augmented generation",
    "retrieval-augmented generation",
    "graph rag",
    "agentic rag",
    "self-rag",
    "multimodal rag",
    "rag",
]

LORA_QUERIES = [
    "low-rank adaptation",
    "lora",
    "qlora",
    "adalora",
    "lora fine tuning",
]

RAG_VARIANT_PATTERNS = [
    "retrieval augmented generation",
    "retrieval-augmented generation",
    "graph rag",
    "graphrag",
    "self-rag",
    "self rag",
    "agentic rag",
    "multimodal rag",
    "meg-rag",
    "xgrag",
    "light-rag",
    "lightrag",
    "hipporag",
    "medrag",
    "rag-fusion",
    "rag fusion",
]

LORA_VARIANT_PATTERNS = [
    "low-rank adaptation",
    "low rank adaptation",
    "qlora",
    "adalora",
    "rslora",
    "olora",
    "xlora",
    "lora-fa",
    "lora+",
    "lora",
]

AI_CONTEXT_PATTERNS = [
    "llm",
    "large language model",
    "language model",
    "foundation model",
    "transformer",
    "diffusion",
    "fine-tun",
    "finetun",
    "parameter-efficient",
    "parameter efficient",
    "adapter",
    "vision-language",
    "vision language",
    "multimodal",
    "reasoning model",
]


@dataclass
class PaperRecord:
    title: str
    abstract: str | None
    source_primary: str
    source_refs: list[str]
    external_ids: dict[str, Any]
    authors: list[str]
    url: str | None
    pdf_url: str | None
    venue: str | None
    published_at: str | None
    updated_at: str | None
    categories: list[str]
    topics: list[str]
    citation_count: int | None
    doi: str | None
    raw: dict[str, Any]
    collector_tags: list[str]
    matched_queries: list[str]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip().lower()
    cleaned = cleaned.removeprefix("https://doi.org/")
    cleaned = cleaned.removeprefix("http://doi.org/")
    cleaned = cleaned.removeprefix("doi:")
    return cleaned or None


def normalize_title_key(title: str) -> str:
    text = normalize_whitespace(title).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_year_key(title: str, published_at: str | None) -> tuple[str, str | None]:
    year = None
    if published_at:
        match = re.match(r"(\d{4})", published_at)
        if match:
            year = match.group(1)
    return normalize_title_key(title), year


def build_fingerprint(record: PaperRecord) -> str:
    doi = normalize_doi(record.doi)
    if doi:
        return "doi:" + re.sub(r"[^a-z0-9]+", "", doi)
    arxiv_id = record.external_ids.get("arxiv") or record.external_ids.get("ArXiv")
    if arxiv_id:
        return f"arxiv:{str(arxiv_id).strip().lower()}"
    s2_id = record.external_ids.get("semantic_scholar")
    if s2_id:
        return f"semantic_scholar:{str(s2_id).strip().lower()}"
    oa_id = record.external_ids.get("openalex")
    if oa_id:
        return f"openalex:{str(oa_id).strip()}"
    key = json.dumps(title_year_key(record.title, record.published_at), ensure_ascii=False)
    return "title:" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index:
        return None
    words: dict[int, str] = {}
    for token, positions in inverted_index.items():
        for pos in positions:
            words[pos] = token
    if not words:
        return None
    max_pos = max(words)
    return " ".join(words.get(i, "") for i in range(max_pos + 1)).strip() or None


def contains_ai_context(text: str) -> bool:
    return any(pattern in text for pattern in AI_CONTEXT_PATTERNS)


def classify_tags(title: str, abstract: str | None) -> list[str]:
    haystack = normalize_whitespace(f"{title}\n{abstract or ''}").lower()
    tags: list[str] = []

    rag_hit = False
    if any(pattern in haystack for pattern in RAG_VARIANT_PATTERNS):
        rag_hit = True
    elif re.search(r"\brag\b", haystack) and any(
        marker in haystack for marker in ["retrieval", "augmented", "generation", "grounding", "knowledge"]
    ):
        rag_hit = True
    if rag_hit:
        tags.append("rag")

    lora_hit = False
    if "low-rank adaptation" in haystack or "low rank adaptation" in haystack:
        lora_hit = True
    elif any(pattern in haystack for pattern in ["qlora", "adalora", "rslora", "olora", "xlora", "lora-fa", "lora+"]):
        lora_hit = True
    elif re.search(r"\blora\b", haystack) and contains_ai_context(haystack):
        lora_hit = True
    if lora_hit:
        tags.append("lora")

    return tags


def merge_unique_strings(*values: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for items in values:
        for item in items:
            normalized = normalize_whitespace(item)
            if normalized and normalized not in seen:
                seen.add(normalized)
                merged.append(normalized)
    return merged


def merge_unique_json_scalars(*values: list[Any]) -> list[Any]:
    seen: set[str] = set()
    merged: list[Any] = []
    for items in values:
        for item in items:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                merged.append(item)
    return merged


def choose_preferred_url(existing: str | None, new: str | None) -> str | None:
    return existing or new


def choose_max_int(existing: int | None, new: int | None) -> int | None:
    candidates = [value for value in [existing, new] if value is not None]
    return max(candidates) if candidates else None


def try_request(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_attempts: int = 5,
) -> httpx.Response:
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.request(method, url, params=params, headers=headers)
        except httpx.HTTPError:
            if attempt == max_attempts:
                raise
            time.sleep(min(30, 2 ** attempt))
            continue
        if response.status_code not in (429, 500, 502, 503, 504):
            response.raise_for_status()
            return response
        sleep_seconds = min(30, 2 ** attempt)
        time.sleep(sleep_seconds)
    response.raise_for_status()
    return response


def fetch_openalex(client: httpx.Client, query: str, max_results: int, mailto: str | None) -> list[PaperRecord]:
    collected: list[PaperRecord] = []
    cursor = "*"
    while len(collected) < max_results:
        per_page = min(200, max_results - len(collected))
        params: dict[str, Any] = {"search": query, "per-page": per_page, "cursor": cursor}
        if mailto:
            params["mailto"] = mailto
        response = try_request(client, "GET", OPENALEX_BASE, params=params)
        payload = response.json()
        results = payload.get("results", [])
        if not results:
            break
        for item in results:
            title = normalize_whitespace(item.get("display_name") or item.get("title") or "")
            abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            tags = classify_tags(title, abstract)
            if not tags:
                continue
            external_ids = {"openalex": item.get("id", "").rsplit("/", 1)[-1]}
            ids = item.get("ids") or {}
            if ids.get("doi"):
                external_ids["DOI"] = normalize_doi(ids.get("doi"))
            if ids.get("arxiv"):
                external_ids["arxiv"] = str(ids.get("arxiv")).rsplit("/", 1)[-1]
            authors = [a.get("author", {}).get("display_name", "") for a in (item.get("authorships") or [])]
            best_location = item.get("best_oa_location") or item.get("primary_location") or {}
            pdf_url = best_location.get("pdf_url") or ((item.get("open_access") or {}).get("oa_url"))
            published_at = item.get("publication_date")
            if published_at:
                published_at = f"{published_at}T00:00:00+00:00"
            topics = [
                topic.get("display_name", "")
                for topic in (item.get("topics") or [])
                if isinstance(topic, dict)
            ]
            keywords = [
                keyword.get("display_name", "")
                for keyword in (item.get("keywords") or [])
                if isinstance(keyword, dict)
            ]
            categories = [
                concept.get("display_name", "")
                for concept in (item.get("concepts") or [])
                if isinstance(concept, dict)
            ]
            record = PaperRecord(
                title=title,
                abstract=abstract,
                source_primary="openalex",
                source_refs=["openalex"],
                external_ids=external_ids,
                authors=[author for author in authors if author],
                url=item.get("id"),
                pdf_url=pdf_url,
                venue=((item.get("primary_location") or {}).get("source") or {}).get("display_name"),
                published_at=published_at,
                updated_at=item.get("updated_date"),
                categories=merge_unique_strings(categories, keywords),
                topics=merge_unique_strings(topics),
                citation_count=item.get("cited_by_count"),
                doi=normalize_doi(ids.get("doi")),
                raw={"openalex": item},
                collector_tags=tags,
                matched_queries=[query],
            )
            collected.append(record)
            if len(collected) >= max_results:
                break
        cursor = ((payload.get("meta") or {}).get("next_cursor"))
        if not cursor:
            break
    return collected


def fetch_semantic_scholar(
    client: httpx.Client,
    query: str,
    max_results: int,
    api_key: str | None,
) -> list[PaperRecord]:
    collected: list[PaperRecord] = []
    token: str | None = None
    headers = {"x-api-key": api_key} if api_key else None
    while len(collected) < max_results:
        limit = min(1000, max_results - len(collected))
        params: dict[str, Any] = {
            "query": query,
            "limit": limit,
            "fields": ",".join(
                [
                    "paperId",
                    "title",
                    "abstract",
                    "authors",
                    "url",
                    "venue",
                    "publicationDate",
                    "citationCount",
                    "externalIds",
                    "openAccessPdf",
                    "fieldsOfStudy",
                    "publicationTypes",
                ]
            ),
        }
        if token:
            params["token"] = token
        response = try_request(client, "GET", SEMANTIC_SCHOLAR_BASE, params=params, headers=headers)
        payload = response.json()
        for item in payload.get("data", []):
            title = normalize_whitespace(item.get("title") or "")
            abstract = normalize_whitespace(item.get("abstract"))
            tags = classify_tags(title, abstract)
            if not tags:
                continue
            ext_ids = item.get("externalIds") or {}
            external_ids: dict[str, Any] = {"semantic_scholar": item.get("paperId")}
            for key in ["DOI", "ArXiv", "CorpusId", "PubMed", "ACL"]:
                if ext_ids.get(key):
                    external_ids[key] = ext_ids[key]
            record = PaperRecord(
                title=title,
                abstract=abstract or None,
                source_primary="semantic_scholar",
                source_refs=["semantic_scholar"],
                external_ids=external_ids,
                authors=[author.get("name", "") for author in (item.get("authors") or []) if author.get("name")],
                url=item.get("url"),
                pdf_url=((item.get("openAccessPdf") or {}).get("url")),
                venue=item.get("venue"),
                published_at=(item.get("publicationDate") + "T00:00:00+00:00") if item.get("publicationDate") else None,
                updated_at=None,
                categories=merge_unique_strings(item.get("fieldsOfStudy") or [], item.get("publicationTypes") or []),
                topics=[],
                citation_count=item.get("citationCount"),
                doi=normalize_doi(ext_ids.get("DOI")),
                raw={"semantic_scholar": item},
                collector_tags=tags,
                matched_queries=[query],
            )
            collected.append(record)
            if len(collected) >= max_results:
                break
        token = payload.get("token")
        if not token:
            break
    return collected


def fetch_arxiv(client: httpx.Client, query: str, max_results: int) -> list[PaperRecord]:
    collected: list[PaperRecord] = []
    start = 0
    while len(collected) < max_results:
        page_size = min(100, max_results - len(collected))
        params = {
            "search_query": f'all:"{query}"',
            "start": start,
            "max_results": page_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        response = try_request(client, "GET", ARXIV_BASE, params=params)
        root = ET.fromstring(response.text)
        entries = root.findall("atom:entry", ARXIV_ATOM_NS)
        if not entries:
            break
        for entry in entries:
            title = normalize_whitespace(entry.findtext("atom:title", default="", namespaces=ARXIV_ATOM_NS))
            abstract = normalize_whitespace(entry.findtext("atom:summary", default="", namespaces=ARXIV_ATOM_NS))
            tags = classify_tags(title, abstract)
            if not tags:
                continue
            entry_id = entry.findtext("atom:id", default="", namespaces=ARXIV_ATOM_NS).strip()
            arxiv_id = entry_id.rsplit("/", 1)[-1]
            pdf_url = None
            for link in entry.findall("atom:link", ARXIV_ATOM_NS):
                if link.get("title") == "pdf":
                    pdf_url = link.get("href")
                    break
            categories = [node.get("term", "") for node in entry.findall("atom:category", ARXIV_ATOM_NS)]
            doi = None
            for node in entry.findall("{http://arxiv.org/schemas/atom}doi"):
                doi = normalize_doi(node.text)
                if doi:
                    break
            record = PaperRecord(
                title=title,
                abstract=abstract or None,
                source_primary="arxiv",
                source_refs=["arxiv"],
                external_ids={"arxiv": arxiv_id},
                authors=[
                    normalize_whitespace(author.findtext("atom:name", default="", namespaces=ARXIV_ATOM_NS))
                    for author in entry.findall("atom:author", ARXIV_ATOM_NS)
                    if normalize_whitespace(author.findtext("atom:name", default="", namespaces=ARXIV_ATOM_NS))
                ],
                url=entry_id or None,
                pdf_url=pdf_url,
                venue="arXiv",
                published_at=entry.findtext("atom:published", default=None, namespaces=ARXIV_ATOM_NS),
                updated_at=entry.findtext("atom:updated", default=None, namespaces=ARXIV_ATOM_NS),
                categories=merge_unique_strings(categories),
                topics=[],
                citation_count=None,
                doi=doi,
                raw={"arxiv": {"id": arxiv_id}},
                collector_tags=tags,
                matched_queries=[query],
            )
            collected.append(record)
            if len(collected) >= max_results:
                break
        start += len(entries)
    return collected


class IdentityIndex:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.by_fingerprint: dict[str, int] = {}
        self.by_doi: dict[str, int] = {}
        self.by_external: dict[tuple[str, str], int] = {}
        self.by_title_year: dict[tuple[str, str | None], int] = {}
        self._load(conn)

    def _load(self, conn: sqlite3.Connection) -> None:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        for row in cur.execute("select id, fingerprint, title, doi, external_ids_json, published_at from papers"):
            paper_id = int(row["id"])
            self.by_fingerprint[row["fingerprint"]] = paper_id
            if row["doi"]:
                self.by_doi[normalize_doi(row["doi"]) or ""] = paper_id
            external_ids = json.loads(row["external_ids_json"] or "{}")
            for key, value in external_ids.items():
                if value is None:
                    continue
                self.by_external[(key.lower(), str(value).strip().lower())] = paper_id
            self.by_title_year[title_year_key(row["title"], row["published_at"])] = paper_id

    def find(self, record: PaperRecord) -> int | None:
        fingerprint = build_fingerprint(record)
        if fingerprint in self.by_fingerprint:
            return self.by_fingerprint[fingerprint]
        doi = normalize_doi(record.doi)
        if doi and doi in self.by_doi:
            return self.by_doi[doi]
        for key, value in record.external_ids.items():
            if value is None:
                continue
            paper_id = self.by_external.get((key.lower(), str(value).strip().lower()))
            if paper_id:
                return paper_id
        return self.by_title_year.get(title_year_key(record.title, record.published_at))

    def register(self, paper_id: int, row: sqlite3.Row) -> None:
        self.by_fingerprint[row["fingerprint"]] = paper_id
        if row["doi"]:
            normalized = normalize_doi(row["doi"])
            if normalized:
                self.by_doi[normalized] = paper_id
        external_ids = json.loads(row["external_ids_json"] or "{}")
        for key, value in external_ids.items():
            if value is None:
                continue
            self.by_external[(key.lower(), str(value).strip().lower())] = paper_id
        self.by_title_year[title_year_key(row["title"], row["published_at"])] = paper_id


def upsert_paper(conn: sqlite3.Connection, index: IdentityIndex, record: PaperRecord, synced_at: str) -> tuple[int, str]:
    paper_id = index.find(record)
    cur = conn.cursor()
    if paper_id is None:
        fingerprint = build_fingerprint(record)
        raw_json = {"collector": {"tags": record.collector_tags, "queries": record.matched_queries}, **record.raw}
        cur.execute(
            """
            insert into papers (
                fingerprint, title, abstract, summary, source_primary, source_refs_json,
                external_ids_json, authors_json, url, pdf_url, venue, published_at,
                updated_at, categories_json, topics_json, citation_count, doi, raw_json,
                created_at, last_synced_at
            ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fingerprint,
                record.title,
                record.abstract,
                None,
                record.source_primary,
                json.dumps(record.source_refs, ensure_ascii=False),
                json.dumps(record.external_ids, ensure_ascii=False),
                json.dumps(record.authors, ensure_ascii=False),
                record.url,
                record.pdf_url,
                record.venue,
                record.published_at,
                record.updated_at,
                json.dumps(record.categories, ensure_ascii=False),
                json.dumps(record.topics, ensure_ascii=False),
                record.citation_count,
                normalize_doi(record.doi),
                json.dumps(raw_json, ensure_ascii=False),
                synced_at,
                synced_at,
            ),
        )
        paper_id = int(cur.lastrowid)
        row = cur.execute("select * from papers where id = ?", (paper_id,)).fetchone()
        assert row is not None
        index.register(paper_id, row)
        return paper_id, "inserted"

    conn.row_factory = sqlite3.Row
    row = cur.execute("select * from papers where id = ?", (paper_id,)).fetchone()
    assert row is not None
    existing_external = json.loads(row["external_ids_json"] or "{}")
    existing_authors = json.loads(row["authors_json"] or "[]")
    existing_refs = json.loads(row["source_refs_json"] or "[]")
    existing_categories = json.loads(row["categories_json"] or "[]")
    existing_topics = json.loads(row["topics_json"] or "[]")
    existing_raw = json.loads(row["raw_json"] or "{}")

    merged_external = {**existing_external, **{k: v for k, v in record.external_ids.items() if v}}
    merged_raw = existing_raw
    collector = merged_raw.setdefault("collector", {})
    collector["tags"] = sorted(set(collector.get("tags", [])) | set(record.collector_tags))
    collector["queries"] = sorted(set(collector.get("queries", [])) | set(record.matched_queries))
    for key, value in record.raw.items():
        merged_raw[key] = value

    cur.execute(
        """
        update papers
        set title = ?,
            abstract = ?,
            source_primary = ?,
            source_refs_json = ?,
            external_ids_json = ?,
            authors_json = ?,
            url = ?,
            pdf_url = ?,
            venue = ?,
            published_at = ?,
            updated_at = ?,
            categories_json = ?,
            topics_json = ?,
            citation_count = ?,
            doi = ?,
            raw_json = ?,
            last_synced_at = ?
        where id = ?
        """,
        (
            row["title"] if len(row["title"]) >= len(record.title) else record.title,
            row["abstract"] or record.abstract,
            row["source_primary"] or record.source_primary,
            json.dumps(merge_unique_strings(existing_refs, record.source_refs), ensure_ascii=False),
            json.dumps(merged_external, ensure_ascii=False),
            json.dumps(merge_unique_strings(existing_authors, record.authors), ensure_ascii=False),
            choose_preferred_url(row["url"], record.url),
            choose_preferred_url(row["pdf_url"], record.pdf_url),
            row["venue"] or record.venue,
            row["published_at"] or record.published_at,
            row["updated_at"] or record.updated_at,
            json.dumps(merge_unique_strings(existing_categories, record.categories), ensure_ascii=False),
            json.dumps(merge_unique_strings(existing_topics, record.topics), ensure_ascii=False),
            choose_max_int(row["citation_count"], record.citation_count),
            normalize_doi(row["doi"]) or normalize_doi(record.doi),
            json.dumps(merged_raw, ensure_ascii=False),
            synced_at,
            paper_id,
        ),
    )
    updated_row = cur.execute("select * from papers where id = ?", (paper_id,)).fetchone()
    assert updated_row is not None
    index.register(paper_id, updated_row)
    return paper_id, "updated"


def ensure_embeddings(conn: sqlite3.Connection, paper_ids: list[int], synced_at: str, dry_run: bool = False) -> dict[str, Any]:
    if not paper_ids:
        return {"embedded": 0, "skipped": 0, "reason": "no_new_papers"}
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return {"embedded": 0, "skipped": len(paper_ids), "reason": "openai_unavailable"}

    client = OpenAI(api_key=api_key)
    cur = conn.cursor()
    rows = cur.execute(
        "select id, title, coalesce(abstract, '') as abstract from papers where id in (%s)" % ",".join("?" * len(paper_ids)),
        paper_ids,
    ).fetchall()
    if not rows:
        return {"embedded": 0, "skipped": 0, "reason": "paper_lookup_failed"}

    payloads = []
    ordered_ids: list[int] = []
    for paper_id, title, abstract in rows:
        text = normalize_whitespace(f"{title}\n\n{abstract}")
        if not text:
            continue
        ordered_ids.append(int(paper_id))
        payloads.append(text)

    if not payloads:
        return {"embedded": 0, "skipped": len(paper_ids), "reason": "empty_text"}

    backend_key = "openai:text-embedding-3-small:1536"
    total_embedded = 0
    batch_size = 64
    for start in range(0, len(payloads), batch_size):
        batch_texts = payloads[start : start + batch_size]
        batch_ids = ordered_ids[start : start + batch_size]
        if dry_run:
            total_embedded += len(batch_ids)
            continue
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch_texts,
            dimensions=1536,
        )
        for paper_id, embedding_data, source_text in zip(batch_ids, response.data, batch_texts, strict=True):
            vector = embedding_data.embedding
            content_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
            cur.execute(
                """
                insert into paper_embeddings (paper_id, backend_key, embedding_model, dimensions, vector_json, content_hash, updated_at)
                values (?, ?, ?, ?, ?, ?, ?)
                on conflict(paper_id, backend_key) do update set
                    embedding_model=excluded.embedding_model,
                    dimensions=excluded.dimensions,
                    vector_json=excluded.vector_json,
                    content_hash=excluded.content_hash,
                    updated_at=excluded.updated_at
                """,
                (
                    paper_id,
                    backend_key,
                    "text-embedding-3-small",
                    1536,
                    json.dumps(vector),
                    content_hash,
                    synced_at,
                ),
            )
            total_embedded += 1
    return {"embedded": total_embedded, "skipped": max(0, len(paper_ids) - total_embedded), "reason": None}


def load_existing_run_count(conn: sqlite3.Connection) -> int:
    cur = conn.cursor()
    row = cur.execute("select count(*) from sync_runs").fetchone()
    return int(row[0]) if row else 0


def insert_sync_run(conn: sqlite3.Connection, started_at: str, finished_at: str | None, details: dict[str, Any], status: str) -> None:
    conn.execute(
        """
        insert into sync_runs (run_type, triggered_by, status, started_at, finished_at, details_json)
        values (?, ?, ?, ?, ?, ?)
        """,
        (
            "manual_topic_collection",
            "codex",
            status,
            started_at,
            finished_at,
            json.dumps(details, ensure_ascii=False),
        ),
    )


def collect_records(client: httpx.Client, query_limit: int, sources: set[str], mailto: str | None, s2_api_key: str | None) -> tuple[list[PaperRecord], dict[str, Any]]:
    stats: dict[str, Any] = {"per_source": defaultdict(Counter), "queries": {}, "errors": []}
    all_records: list[PaperRecord] = []

    query_map = [("rag", query) for query in RAG_QUERIES] + [("lora", query) for query in LORA_QUERIES]
    for tag, query in query_map:
        query_records: list[PaperRecord] = []
        if "openalex" in sources:
            try:
                records = fetch_openalex(client, query, query_limit, mailto)
                stats["per_source"]["openalex"][tag] += len(records)
                query_records.extend(records)
            except Exception as exc:  # pragma: no cover - network-dependent
                stats["errors"].append({"source": "openalex", "query": query, "error": repr(exc)})
        if "semantic_scholar" in sources:
            try:
                records = fetch_semantic_scholar(client, query, query_limit, s2_api_key)
                stats["per_source"]["semantic_scholar"][tag] += len(records)
                query_records.extend(records)
            except Exception as exc:  # pragma: no cover - network-dependent
                stats["errors"].append({"source": "semantic_scholar", "query": query, "error": repr(exc)})
        if "arxiv" in sources:
            try:
                records = fetch_arxiv(client, query, query_limit)
                stats["per_source"]["arxiv"][tag] += len(records)
                query_records.extend(records)
            except Exception as exc:  # pragma: no cover - network-dependent
                stats["errors"].append({"source": "arxiv", "query": query, "error": repr(exc)})
        stats["queries"][query] = len(query_records)
        all_records.extend(query_records)
    return all_records, stats


def write_report(report_path: Path, payload: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and save RAG/LoRA papers into Paper Radar DB.")
    parser.add_argument("--db", default=str(Path(os.environ["LOCALAPPDATA"]) / "PaperRadar" / "papers.db"))
    parser.add_argument("--sources", default="openalex,semantic_scholar,arxiv")
    parser.add_argument("--limit-per-query", type=int, default=250)
    parser.add_argument("--report", default=str(Path("reports") / "rag-lora-collection-latest.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    started_at = utc_now_iso()
    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)

    client = httpx.Client(
        timeout=httpx.Timeout(60.0, connect=20.0),
        follow_redirects=True,
        headers={"User-Agent": "PaperRadarCollector/1.0"},
    )
    sources = {source.strip() for source in args.sources.split(",") if source.strip()}
    mailto = os.environ.get("OPENALEX_MAILTO") or None
    s2_api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or None

    records, harvest_stats = collect_records(client, args.limit_per_query, sources, mailto, s2_api_key)

    deduped_by_identity: dict[str, PaperRecord] = {}
    query_counter = Counter()
    source_counter = Counter()
    tag_counter = Counter()
    for record in records:
        key = build_fingerprint(record)
        query_counter.update(record.matched_queries)
        source_counter.update(record.source_refs)
        tag_counter.update(record.collector_tags)
        existing = deduped_by_identity.get(key)
        if existing is None:
            deduped_by_identity[key] = record
            continue
        existing.source_refs = merge_unique_strings(existing.source_refs, record.source_refs)
        existing.authors = merge_unique_strings(existing.authors, record.authors)
        existing.categories = merge_unique_strings(existing.categories, record.categories)
        existing.topics = merge_unique_strings(existing.topics, record.topics)
        existing.collector_tags = sorted(set(existing.collector_tags) | set(record.collector_tags))
        existing.matched_queries = sorted(set(existing.matched_queries) | set(record.matched_queries))
        existing.external_ids = {**existing.external_ids, **record.external_ids}
        existing.raw.update(record.raw)
        existing.abstract = existing.abstract or record.abstract
        existing.url = existing.url or record.url
        existing.pdf_url = existing.pdf_url or record.pdf_url
        existing.venue = existing.venue or record.venue
        existing.published_at = existing.published_at or record.published_at
        existing.updated_at = existing.updated_at or record.updated_at
        existing.citation_count = choose_max_int(existing.citation_count, record.citation_count)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    run_count_before = load_existing_run_count(conn)
    index = IdentityIndex(conn)

    inserted_ids: list[int] = []
    updated_ids: list[int] = []
    status_counts = Counter()
    for record in deduped_by_identity.values():
        paper_id, status = upsert_paper(conn, index, record, started_at)
        status_counts[status] += 1
        if status == "inserted":
            inserted_ids.append(paper_id)
        else:
            updated_ids.append(paper_id)

    embedding_stats = ensure_embeddings(conn, inserted_ids, started_at, dry_run=args.dry_run)
    finished_at = utc_now_iso()

    summary_counts = {
        "harvested_raw_records": len(records),
        "deduped_candidate_records": len(deduped_by_identity),
        "inserted": status_counts["inserted"],
        "updated": status_counts["updated"],
        "embedded_new_papers": embedding_stats["embedded"],
        "embedding_skipped": embedding_stats["skipped"],
    }

    post_counts: dict[str, Any] = {}
    cur = conn.cursor()
    post_counts["papers_total"] = cur.execute("select count(*) from papers").fetchone()[0]
    post_counts["paper_embeddings_total"] = cur.execute("select count(*) from paper_embeddings").fetchone()[0]
    post_counts["sync_runs_total"] = cur.execute("select count(*) from sync_runs").fetchone()[0]

    rag_count = cur.execute(
        """
        select count(*) from papers
        where json_extract(raw_json, '$.collector.tags') like '%rag%'
        """
    ).fetchone()[0]
    lora_count = cur.execute(
        """
        select count(*) from papers
        where json_extract(raw_json, '$.collector.tags') like '%lora%'
        """
    ).fetchone()[0]
    both_count = cur.execute(
        """
        select count(*) from papers
        where json_extract(raw_json, '$.collector.tags') like '%rag%'
          and json_extract(raw_json, '$.collector.tags') like '%lora%'
        """
    ).fetchone()[0]
    post_counts["collector_tagged_rag"] = rag_count
    post_counts["collector_tagged_lora"] = lora_count
    post_counts["collector_tagged_both"] = both_count

    report_payload = {
        "started_at": started_at,
        "finished_at": finished_at,
        "db_path": str(db_path),
        "sources": sorted(sources),
        "limit_per_query": args.limit_per_query,
        "summary": summary_counts,
        "harvest_stats": {
            "per_source": {source: dict(counter) for source, counter in harvest_stats["per_source"].items()},
            "queries": harvest_stats["queries"],
            "source_counter": dict(source_counter),
            "tag_counter": dict(tag_counter),
            "matched_query_counter": dict(query_counter),
        },
        "post_counts": post_counts,
        "new_paper_ids": inserted_ids,
        "updated_paper_ids": updated_ids[:200],
        "embedding_stats": embedding_stats,
        "run_count_before": run_count_before,
        "run_count_after": post_counts["sync_runs_total"],
    }

    insert_sync_run(conn, started_at, finished_at, report_payload, "success")
    conn.commit()
    conn.close()
    write_report(report_path, report_payload)

    print(json.dumps(report_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
