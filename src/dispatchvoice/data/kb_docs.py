"""Knowledge-base documents (facility guides, detention policies, rate confirmations, SOPs)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore

KB_DIR = Path(__file__).parent / "kb"


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            for line in raw[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = raw[end + 4 :].lstrip("\n")
    return meta, body


def load_builtin_docs() -> list[dict[str, Any]]:
    docs = []
    for p in sorted(KB_DIR.glob("*.md")):
        meta, body = parse_front_matter(p.read_text())
        docs.append(
            {
                "doc_id": meta.get("doc_id", p.stem.upper()),
                "title": meta.get("title", p.stem),
                "doc_type": meta.get("doc_type", "facility_guide"),
                "facility_id": meta.get("facility_id") or None,
                "load_id": meta.get("load_id") or None,
                "text": body,
                "source": str(p.name),
            }
        )
    return docs


def store_document(store: TMSStore, doc: dict[str, Any]) -> None:
    store.execute(
        "INSERT OR REPLACE INTO kb_documents(doc_id, title, facility_id, load_id, doc_type, text, source, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (
            doc["doc_id"],
            doc["title"],
            doc.get("facility_id"),
            doc.get("load_id"),
            doc["doc_type"],
            doc["text"],
            doc.get("source", "upload"),
            datetime.now(UTC).isoformat(),
        ),
    )


def ingest_builtin_docs(store: TMSStore) -> int:
    docs = load_builtin_docs()
    for d in docs:
        store_document(store, d)
    return len(docs)
