"""
Non-learning locator-healing baseline.

Implements the tree-distance + attribute/text-similarity scoring that the project's
SLR proposes as the deterministic self-healing engine. Given a broken target (the
original element whose locator no longer matches) and a list of candidates, it returns
the index of the best-matching candidate. Serves as the baseline the DQN must beat.
"""
from __future__ import annotations

from typing import List

from agents.features import Embedder, _str_similarity
from env.mutations import Element

# Weights for the composite score. Tuned to be a reasonable, defensible baseline.
W_ID = 0.30
W_CLASS = 0.20
W_TEXT = 0.30
W_TREE = 0.10
W_POS = 0.10


def score_candidate(cand: Element, target: Element, embedder: Embedder) -> float:
    id_sim = _str_similarity(cand.elem_id, target.elem_id)
    class_sim = _str_similarity(cand.css_class, target.css_class)
    text_sim = embedder.similarity(cand.text, target.text)
    tree_sim = 1.0 - min(1.0, abs(cand.depth - target.depth) / 10.0)
    pos_sim = 1.0 - min(1.0, (abs(cand.x - target.x) + abs(cand.y - target.y)) / 2.0)
    # Tag agreement is a strong, reliable signal when id/text have been mutated away,
    # so it gets a substantial bonus (and a penalty for a mismatched tag).
    tag_bonus = 0.35 if cand.tag == target.tag else -0.15
    return (
        W_ID * id_sim
        + W_CLASS * class_sim
        + W_TEXT * text_sim
        + W_TREE * tree_sim
        + W_POS * pos_sim
        + tag_bonus
    )


def heal(target: Element, candidates: List[Element], embedder: Embedder) -> int:
    """Return the index of the best-matching candidate."""
    best_idx, best_score = 0, float("-inf")
    for i, cand in enumerate(candidates):
        s = score_candidate(cand, target, embedder)
        if s > best_score:
            best_idx, best_score = i, s
    return best_idx
