"""Retriever over the managed-care-operations handbook.

Embeds and ranks the ~1279-doc handbook with an offline hashing TF-IDF
vectorizer (numpy only — the eval container is Anthropic-only and Anthropic
ships no embeddings API, so no external embedding service may be called).
Cosine similarity ranks documents against a query; an optional salience map
biases ranking toward terms the memory layer flagged as important. The built
index is cached to disk and memory-mapped on reuse.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from chi_bench.experiment.agents.caseworker.interfaces import Document, Retriever

HANDBOOK_DIR = "/workspace/skills/managed-care-operations-handbook"
_DIM = 4096
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GLOBS = ("*.md", "*.txt", "*.mdx")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") % _DIM


def _embed(text: str, weights: Mapping[str, float] | None = None) -> np.ndarray:
    vec = np.zeros(_DIM, dtype=np.float32)
    for tok in _tokenize(text):
        vec[_hash(tok)] += 1.0 if weights is None else weights.get(tok, 1.0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


class HandbookRetriever(Retriever):
    """Salience-prioritized cosine retriever with a cached numpy index."""

    def __init__(
        self,
        root: str | Path = HANDBOOK_DIR,
        cache_dir: str | Path | None = None,
        chunk_chars: int = 1200,
    ) -> None:
        self._root = Path(root)
        self._cache_dir = Path(cache_dir) if cache_dir else self._root / ".actava_index"
        self._chunk_chars = chunk_chars
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._matrix: np.ndarray | None = None
        self._extra: list[Document] = []  # ad-hoc indexed docs (from ingested content)

    # -- Retriever contract ----------------------------------------------
    def index(self, doc: Document) -> None:
        """Add a document to the in-memory side channel (e.g. ingested content)."""
        self._extra.append(doc)

    def retrieve(
        self, query: str, k: int = 8, salience: Mapping[str, float] | None = None
    ) -> Sequence[Document]:
        self._ensure_loaded()
        q = _embed(query, weights=salience)
        scored: list[Document] = []
        if self._matrix is not None and len(self._ids):
            sims = self._matrix @ q
            top = np.argsort(-sims)[: max(k, 1)]
            scored.extend(
                Document(
                    id=self._ids[i],
                    text=self._texts[i],
                    score=float(sims[i]),
                    metadata={"source": "handbook"},
                )
                for i in top
            )
        for d in self._extra:
            scored.append(
                Document(
                    id=d.id, text=d.text, score=float(_embed(d.text) @ q), metadata=dict(d.metadata)
                )
            )
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:k]

    # -- index lifecycle --------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._matrix is not None:
            return
        if self._load_cache():
            return
        self._build()
        self._save_cache()

    def _iter_chunks(self):
        for path in sorted(p for g in _GLOBS for p in self._root.rglob(g)):
            if self._cache_dir in path.parents:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = path.relative_to(self._root).as_posix()
            for n, start in enumerate(range(0, len(text) or 1, self._chunk_chars)):
                chunk = text[start : start + self._chunk_chars].strip()
                if chunk:
                    yield f"{rel}#{n}", chunk

    def _build(self) -> None:
        rows: list[np.ndarray] = []
        for cid, chunk in self._iter_chunks():
            self._ids.append(cid)
            self._texts.append(chunk)
            rows.append(_embed(chunk))
        self._matrix = (
            np.vstack(rows).astype(np.float32) if rows else np.zeros((0, _DIM), np.float32)
        )

    def _cache_paths(self) -> tuple[Path, Path]:
        return self._cache_dir / "matrix.npy", self._cache_dir / "ids.json"

    def _save_cache(self) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            mat, ids = self._cache_paths()
            np.save(mat, self._matrix)
            ids.write_text(json.dumps({"ids": self._ids, "texts": self._texts}))
        except OSError:
            pass  # read-only fs is fine; index simply isn't cached

    def _load_cache(self) -> bool:
        mat, ids = self._cache_paths()
        if not (mat.exists() and ids.exists()):
            return False
        try:
            self._matrix = np.load(mat, mmap_mode="r")
            payload = json.loads(ids.read_text())
            self._ids, self._texts = payload["ids"], payload["texts"]
            return True
        except (OSError, ValueError, KeyError):
            return False
