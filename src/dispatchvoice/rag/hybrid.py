"""Hybrid RAG: BM25 (lexical) + dense vectors fused with Reciprocal Rank Fusion.

Dense vectors are local by default: TF-IDF over word unigrams + bigrams, reduced with
truncated SVD (latent semantic analysis) via numpy. Zero API keys needed, and queries run in
a few milliseconds. Chunks are markdown sections, so every result carries an exact
`source_section` citation.
"""

from __future__ import annotations

import io
import math
import re
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dispatchvoice.data.kb_docs import parse_front_matter, store_document
from dispatchvoice.models import RAGChunk

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore

_STOP = set(
    """a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those there here i you he she we they me my your our their do does did done can could should would will shall
may might must not no yes so than then too very just also any all each into over under about after before up down out
off again more most other some such only own same s t don now""".split()
)

_SYN = {
    "reefer": ["temperature", "refrigerated"],
    "temp": ["temperature"],
    "late": ["delay", "detention"],
    "waiting": ["detention", "wait"],
    "wait": ["detention", "waiting"],
    "paid": ["pay", "reimbursed"],
    "lumper": ["unloader", "unloaders"],
    "unloaders": ["lumper"],
    "drop": ["drop-trailer", "trailer"],
    "night": ["after-hours"],
    "gate": ["check-in", "guard"],
    "checkin": ["check-in"],
    "qr": ["appointment", "code"],
    "fees": ["fee"],
    "charges": ["detention"],
}


def tokenize(text: str, expand: bool = False) -> list[str]:
    text = text.lower().replace("check in", "check-in").replace("after hours", "after-hours")
    toks = re.findall(r"[a-z0-9][a-z0-9\-]*", text)
    out = []
    for t in toks:
        t = t.strip("-")
        if not t or t in _STOP:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
        if expand:
            out.extend(_SYN.get(t, []))
    bigrams = [f"{a}_{b}" for a, b in zip(out, out[1:], strict=False)]
    return out + bigrams


def _norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            for t in set(d):
                self.postings.setdefault(t, []).append(i)

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for t in set(q):
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for i in self.postings[t]:
                f = self.tf[i][t]
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / (self.avgdl or 1)))
        return s


class _LSA:
    """TF-IDF + truncated SVD dense embeddings."""

    def __init__(self, docs: list[list[str]], dim: int = 96):
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        keys = sorted(df)
        self.vocab = {t: i for i, t in enumerate(keys)}
        n = max(1, len(docs))
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in keys], dtype=np.float32)
        X = self._tfidf(docs)
        self.components = np.zeros((0, 0), dtype=np.float32)
        self.doc_vecs = np.zeros((len(docs), 1), dtype=np.float32)
        if X.shape[0] == 0 or X.shape[1] == 0:
            return
        k = int(min(dim, max(2, min(X.shape) - 1)))
        try:
            _, _, vt = np.linalg.svd(X, full_matrices=False)
            self.components = vt[:k].astype(np.float32)
        except np.linalg.LinAlgError:
            self.components = np.eye(X.shape[1], dtype=np.float32)
        self.doc_vecs = _norm(X @ self.components.T)

    def _tfidf(self, docs: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                j = self.vocab.get(t)
                if j is not None:
                    X[i, j] = (1 + math.log(c)) * self.idf[j]
        return _norm(X)

    def embed_query(self, q: list[str]) -> np.ndarray:
        if not self.vocab or self.components.size == 0:
            return np.zeros(1, dtype=np.float32)
        return _norm(self._tfidf([q]) @ self.components.T)[0]


DOC_TYPE_HINTS = {
    "detention_policy": re.compile(r"\b(detention|free time|lumper|waiting charge|reimburs\w*|paid for waiting)", re.I),
    "reefer_sop": re.compile(r"\b(reefer|temperature|temp|excursion|pulp|hazmat|alarm)", re.I),
    "rate_confirmation": re.compile(r"\b(rate con\w*|rate confirmation)", re.I),
    "facility_guide": re.compile(r"\b(check[- ]?in|gate|dock|door|drop[- ]trailer|yard|guard)", re.I),
    "rate_confirmation_settings": re.compile(
        r"\b(set ?point|set at|should .* be set|continuous or cycle|cycle or continuous|reefer be set)", re.I
    ),
}


_STEPS_RE = re.compile(r"\b(what (do|should) i do|steps?|procedure|how do i|what happens)\b", re.I)


def _doc_type_hints(query: str) -> set[str]:
    return {k for k, rx in DOC_TYPE_HINTS.items() if rx.search(query)}


# load ids (LD-5104, "load 5104") identify the load for filtering but carry no topical meaning
_ID_RE = re.compile(r"\b(?:ld|load|driver|drv)[-\s]?\d{3,5}\b|\b(?:ld|drv)-?\d+\b", re.I)
_FACILITY_INTENT_RE = re.compile(
    r"\b(check[- ]?in|guard shack|gate|show|drop|paperwork|dock door|doors|parking|where do i|after[- ]hours|after receiving)", re.I
)


def _strip_ids(query: str) -> str:
    return _ID_RE.sub(" ", query)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_title, body) by headings."""
    sections: list[tuple[str, str]] = []
    cur_title: str = "Overview"
    cur: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^#{1,3}\s+(.*)", line)
        if m:
            if "".join(cur).strip():
                sections.append((cur_title, "\n".join(cur).strip()))
            cur_title, cur = m.group(1).strip(), []
        else:
            cur.append(line)
    if "".join(cur).strip():
        sections.append((cur_title, "\n".join(cur).strip()))
    return sections


class HybridRAG:
    def __init__(self, store: TMSStore, rrf_k: int = 60):
        self.store = store
        self.rrf_k = rrf_k
        self._lock = threading.RLock()
        self.chunks: list[RAGChunk] = []
        self._bm25: _BM25 | None = None
        self._lsa: _LSA | None = None
        self.index_version = 0
        self.last_build_ms = 0.0
        self.rebuild()

    # ---- indexing ----------------------------------------------------------------
    def rebuild(self) -> None:
        t0 = time.perf_counter()
        with self._lock:
            docs = self.store.query("SELECT * FROM kb_documents ORDER BY doc_id")
            chunks: list[RAGChunk] = []
            for d in docs:
                for i, (title, body) in enumerate(split_sections(d["text"])):
                    chunks.append(
                        RAGChunk(
                            chunk_id=f"{d['doc_id']}#{i}",
                            doc_id=d["doc_id"],
                            title=d["title"],
                            facility_id=d["facility_id"],
                            load_id=d["load_id"],
                            doc_type=d["doc_type"],
                            text=body,
                            source_section=f"{d['title']} > {title}",
                        )
                    )
            toks = [tokenize(f"{c.title} {c.source_section} {c.text}") for c in chunks]
            self.chunks, self._bm25, self._lsa = chunks, _BM25(toks), _LSA(toks)
            self.index_version += 1
            self.last_build_ms = (time.perf_counter() - t0) * 1000

    # ---- ingestion -----------------------------------------------------------------
    def add_document(
        self,
        text: str,
        *,
        title: str | None = None,
        doc_type: str = "facility_guide",
        facility_id: str | None = None,
        load_id: str | None = None,
        doc_id: str | None = None,
        source: str = "upload",
    ) -> str:
        """Add a markdown/text document at runtime and reindex. Returns the doc_id."""
        meta, body = parse_front_matter(text)
        did = doc_id or meta.get("doc_id") or f"KB-UP-{uuid.uuid4().hex[:8].upper()}"
        store_document(
            self.store,
            {
                "doc_id": did,
                "title": title or meta.get("title") or did,
                "doc_type": meta.get("doc_type", doc_type),
                "facility_id": facility_id or meta.get("facility_id") or None,
                "load_id": load_id or meta.get("load_id") or None,
                "text": body,
                "source": source,
            },
        )
        self.store.audit("kb_add_document", "kb_document", did, {"title": title})
        self.rebuild()
        return did

    def add_file(self, path: str | Path, **kw: Any) -> str:
        """Ingest a .md/.txt/.pdf file at runtime."""
        p = Path(path)
        if p.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(p.read_bytes()))
            text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        else:
            text = p.read_text(errors="ignore")
        kw.setdefault("title", p.stem.replace("_", " ").title())
        kw.setdefault("source", p.name)
        return self.add_document(text, **kw)

    def list_documents(self) -> list[dict[str, Any]]:
        return self.store.query(
            "SELECT doc_id, title, facility_id, load_id, doc_type, source, created_at FROM kb_documents ORDER BY doc_id"
        )

    # ---- retrieval -----------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        facility_id: str | None = None,
        load_id: str | None = None,
        doc_type: str | list[str] | None = None,
        top_k: int = 4,
        strict_facility: bool = False,
    ) -> list[RAGChunk]:
        with self._lock:
            if not self.chunks or self._bm25 is None or self._lsa is None:
                return []
            dtypes = [doc_type] if isinstance(doc_type, str) else doc_type
            cand = []
            for i, c in enumerate(self.chunks):
                if dtypes and c.doc_type not in dtypes:
                    continue
                if strict_facility and facility_id and c.facility_id not in (facility_id, None):
                    continue
                if load_id and c.doc_type == "rate_confirmation" and c.load_id and c.load_id != load_id:
                    continue  # never cite another load's rate confirmation
                cand.append(i)
            if not cand:
                return []
            q_rank = _strip_ids(query)
            q_toks = tokenize(q_rank, expand=True)
            bm = self._bm25.scores(q_toks)
            qv = self._lsa.embed_query(q_toks)
            dense = self._lsa.doc_vecs @ qv if self._lsa.doc_vecs.shape[1] == qv.shape[0] else np.zeros(len(self.chunks))

            lex_rank = sorted((i for i in cand if bm[i] > 0), key=lambda i: -bm[i])
            den_rank = sorted((i for i in cand if dense[i] > 0.05), key=lambda i: -dense[i])
            fused: dict[int, float] = {}
            for rank, i in enumerate(lex_rank):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            for rank, i in enumerate(den_rank):
                fused[i] = fused.get(i, 0.0) + 0.8 / (self.rrf_k + rank + 1)
            hinted = _doc_type_hints(query)
            wants_steps = bool(_STEPS_RE.search(query))
            q_words = set(tokenize(q_rank))
            facility_intent = bool(_FACILITY_INTENT_RE.search(query))
            for i in fused:
                c = self.chunks[i]
                if facility_id and c.facility_id == facility_id:
                    fused[i] *= 1.35
                elif facility_id and c.facility_id and c.facility_id != facility_id:
                    fused[i] *= 0.6
                if load_id and c.load_id == load_id:
                    fused[i] *= 1.3
                title_words = set(tokenize(c.source_section.split(" > ")[-1]))
                title_uni = {w for w in title_words if "_" not in w}
                matched = q_words & title_uni
                # Reward section titles the query substantially names; a single shared word out of a
                # multi-word title (e.g. "lane" vs "Indian lanes") is too weak to re-rank on.
                if matched and len(matched) / max(1, len(title_uni)) >= 0.6:
                    overlap = len(q_words & title_words)
                    fused[i] *= 1.0 + 0.15 * overlap
                if facility_intent and c.doc_type == "facility_guide":
                    fused[i] *= 1.25
                if hinted and c.doc_type in hinted:
                    fused[i] *= 1.3
                if "rate_confirmation_settings" in hinted and c.doc_type == "rate_confirmation":
                    fused[i] *= 1.6
                if "rate_confirmation_settings" in hinted and re.search(r"continuous|cycle", c.text, re.I):
                    fused[i] *= 1.3
                if wants_steps and re.search(r"step|procedure", c.source_section, re.I):
                    fused[i] *= 1.25
                elif wants_steps and re.search(r"detect|definition", c.source_section, re.I):
                    fused[i] *= 0.85
            order = sorted(fused, key=lambda i: -fused[i])[:top_k]
            out = []
            for i in order:
                c = self.chunks[i].model_copy()
                c.score = round(float(fused[i]) * 30, 4)
                out.append(c)
            return out

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.list_documents()),
            "chunks": len(self.chunks),
            "index_version": self.index_version,
            "build_ms": round(self.last_build_ms, 2),
            "dense_backend": "local-tfidf-svd",
        }
