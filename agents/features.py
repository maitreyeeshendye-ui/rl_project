"""
Feature encoding for candidate elements + text embeddings.

The environment turns each candidate DOM element into a fixed-length feature vector.
Text is embedded either with sentence-transformers (if enabled and installed) or a
deterministic hashing embedding (default) so the whole pipeline runs offline on CPU
with no model download — matching the SLR's "fast, offline, non-LLM" thesis.
"""
from __future__ import annotations

import hashlib
from typing import List, Optional

import numpy as np

from env.mutations import Element

# Tags the agent may encounter; anything else falls into the last "other" bucket.
TAGS = ["button", "input", "a", "div", "h1", "span", "select", "other"]


def _load_interactions() -> List[str]:
    """Load interaction list from config.yaml — single source of truth."""
    try:
        from common import load_config
        return list(load_config()["env"]["actions"])
    except Exception:
        return ["click", "type", "scroll", "wait", "back", "refresh"]


# Lazily populated on first access so imports work before config exists.
_INTERACTIONS_CACHE: Optional[List[str]] = None


def get_interactions() -> List[str]:
    global _INTERACTIONS_CACHE
    if _INTERACTIONS_CACHE is None:
        _INTERACTIONS_CACHE = _load_interactions()
    return _INTERACTIONS_CACHE


# Module-level alias kept for backwards compatibility with existing imports.
INTERACTIONS = get_interactions()


class Embedder:
    """Text -> vector. Deterministic hashing fallback by default."""

    def __init__(self, dim: int = 32, use_sentence_transformers: bool = False):
        self.dim = dim
        self._model = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer("all-MiniLM-L6-v2")
                self._st_dim = self._model.get_sentence_embedding_dimension()
            except Exception:
                # Fall back silently to hashing if the model can't be loaded offline.
                self._model = None

    def encode(self, text: str) -> np.ndarray:
        if self._model is not None:
            vec = self._model.encode([text or ""], normalize_embeddings=True)[0]
            # Project/trim to self.dim so the observation space stays fixed.
            if len(vec) >= self.dim:
                return vec[: self.dim].astype(np.float32)
            out = np.zeros(self.dim, dtype=np.float32)
            out[: len(vec)] = vec
            return out
        return self._hash_embed(text or "")

    def _hash_embed(self, text: str) -> np.ndarray:
        """Deterministic bag-of-char-3grams hashing embedding, L2-normalized."""
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split() or [""]
        for tok in tokens:
            padded = f"  {tok}  "
            for i in range(len(padded) - 2):
                gram = padded[i : i + 3]
                h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.encode(a), self.encode(b)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
        return float(np.dot(va, vb) / denom)


def _tag_onehot(tag: str) -> np.ndarray:
    vec = np.zeros(len(TAGS), dtype=np.float32)
    idx = TAGS.index(tag) if tag in TAGS else TAGS.index("other")
    vec[idx] = 1.0
    return vec


def _str_similarity(a: str, b: str) -> float:
    """Cheap Jaccard over character bigrams for id/class attribute matching."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    ga = {a[i : i + 2] for i in range(len(a) - 1)} or {a}
    gb = {b[i : i + 2] for i in range(len(b) - 1)} or {b}
    inter = len(ga & gb)
    union = len(ga | gb) or 1
    return inter / union


# Per-candidate feature layout:
#   [tag onehot (len TAGS)] + [embed_dim text emb] + scalar features
_SCALARS = ["attr_id_sim", "attr_class_sim", "text_sim", "tree_dist", "x", "y", "visible"]


def candidate_feature_dim(embed_dim: int) -> int:
    return len(TAGS) + embed_dim + len(_SCALARS)


def encode_candidate(
    cand: Element,
    embedder: Embedder,
    target: Optional[Element] = None,
) -> np.ndarray:
    """
    Encode one candidate. When `target` is given (the original/expected element whose
    locator broke), scalar features express similarity to it — this is exactly the signal
    the heal module needs. During navigation `target` is the current sub-goal's original.
    """
    parts: List[np.ndarray] = [_tag_onehot(cand.tag), embedder.encode(cand.text)]

    if target is not None:
        attr_id_sim = _str_similarity(cand.elem_id, target.elem_id)
        attr_class_sim = _str_similarity(cand.css_class, target.css_class)
        text_sim = embedder.similarity(cand.text, target.text)
        tree_dist = abs(cand.depth - target.depth) / 10.0
    else:
        attr_id_sim = attr_class_sim = text_sim = tree_dist = 0.0

    scalars = np.array(
        [attr_id_sim, attr_class_sim, text_sim, tree_dist, cand.x, cand.y,
         1.0 if cand.visible else 0.0],
        dtype=np.float32,
    )
    return np.concatenate([*parts, scalars]).astype(np.float32)


def encode_candidates(
    candidates: List[Element],
    embedder: Embedder,
    top_k: int,
    target: Optional[Element] = None,
) -> np.ndarray:
    """Return a (top_k, feat_dim) matrix, zero-padded/truncated to top_k rows."""
    feat_dim = candidate_feature_dim(embedder.dim)
    mat = np.zeros((top_k, feat_dim), dtype=np.float32)
    for i, cand in enumerate(candidates[:top_k]):
        mat[i] = encode_candidate(cand, embedder, target)
    return mat
