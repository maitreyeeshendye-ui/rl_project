"""
UI mutation operators + a curriculum schedule.

A "page" is a list of `Element` nodes (a flattened DOM). Each element has a stable
`ref` (its ground-truth identity, invisible to the agent) plus observable attributes
(tag, text, elem_id, css_class, parent, depth, x, y). Mutations perturb the *observable*
attributes while preserving `ref`, so we always know the correct target after a change —
this is what lets us score "did the agent heal to the right element".
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Element:
    ref: str                 # ground-truth identity (never shown to the agent)
    tag: str                 # e.g. "button", "input", "a", "div"
    text: str = ""           # visible text / placeholder
    elem_id: str = ""        # DOM id attribute
    css_class: str = ""      # class attribute
    parent: str = "root"     # ref of parent (structural)
    depth: int = 1           # tree depth
    x: float = 0.0           # normalized layout position [0,1]
    y: float = 0.0
    visible: bool = True

    def clone(self) -> "Element":
        return copy.copy(self)


# ---------------------------------------------------------------------------
# Mutation operators. Each takes (elements, rng) and returns a NEW list.
# They target a random subset of elements and change observable attributes only.
# ---------------------------------------------------------------------------

_SYNONYMS = {
    "Login": ["Sign In", "Log In", "Enter", "Submit"],
    "Add": ["Create", "New", "Insert", "+ Add"],
    "Username": ["User", "Email", "Login ID", "Account"],
    "Password": ["Passcode", "Secret", "PIN", "Pass"],
    "Checkout": ["Proceed", "Buy Now", "Pay", "Continue"],
}


def _rename_text(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    out = [e.clone() for e in elements]
    for e in out:
        if e.text and rng.random() < rate:
            options = _SYNONYMS.get(e.text)
            e.text = rng.choice(options) if options else e.text + rng.choice([" ", "!", " Now"])
    return out


def _change_id(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    out = [e.clone() for e in elements]
    for e in out:
        if e.elem_id and rng.random() < rate:
            e.elem_id = e.elem_id + "-" + str(rng.randint(100, 999))
    return out


def _reparent(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    out = [e.clone() for e in elements]
    refs = [e.ref for e in out]
    for e in out:
        if rng.random() < rate:
            e.parent = rng.choice(refs + ["root"])
            e.depth = max(1, e.depth + rng.choice([-1, 1]))
    return out


def _move_position(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    out = [e.clone() for e in elements]
    for e in out:
        if rng.random() < rate:
            e.x = min(1.0, max(0.0, e.x + rng.uniform(-0.3, 0.3)))
            e.y = min(1.0, max(0.0, e.y + rng.uniform(-0.3, 0.3)))
    return out


def _add_modal(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    """Insert a distractor modal overlay that hides nothing but adds noise/candidates."""
    out = [e.clone() for e in elements]
    if rng.random() < rate:
        out.append(Element(
            ref="__modal__", tag="button", text=rng.choice(["OK", "Accept", "Got it", "Close"]),
            elem_id="modal-accept", css_class="modal-btn", parent="root", depth=1,
            x=0.5, y=0.5, visible=True,
        ))
    return out


def _add_confuser(elements: List[Element], rng: random.Random, rate: float) -> List[Element]:
    """
    Insert a plausible distractor element that adds a similar-looking but incorrect
    candidate to the page (extra noise the healer must ignore). Kept non-adversarial:
    it looks like a nearby control but shares little with any specific target, so both
    the heuristic and the learned model can still identify the true element. This raises
    the candidate count and realism without making the synthetic task unsolvable.
    """
    out = [e.clone() for e in elements]
    if rng.random() < rate:
        label = rng.choice(["Help", "Cancel", "Reset", "More", "Info"])
        out.append(Element(
            ref="__confuser__",
            tag=rng.choice(["button", "a"]),
            text=label,
            elem_id=label.lower() + "-btn",
            css_class="secondary-action",
            parent="root",
            depth=rng.choice([1, 2, 3]),
            x=rng.uniform(0.0, 1.0),
            y=rng.uniform(0.0, 1.0),
            visible=True,
        ))
    return out


OPERATORS = {
    "rename_text": _rename_text,
    "change_id": _change_id,
    "reparent": _reparent,
    "move_position": _move_position,
    "add_modal": _add_modal,
    "add_confuser": _add_confuser,
}


@dataclass
class MutationSchedule:
    """Curriculum: difficulty ramps 0 -> 1 over `curriculum_fraction` of training."""
    operator_rates: Dict[str, float]
    curriculum_fraction: float = 0.4
    total_timesteps: int = 200_000
    _fired: List[str] = field(default_factory=list)

    def difficulty(self, timestep: int) -> float:
        if self.curriculum_fraction <= 0:
            return 1.0
        span = self.curriculum_fraction * self.total_timesteps
        return min(1.0, timestep / span) if span > 0 else 1.0

    def apply(self, elements: List[Element], rng: random.Random, timestep: int) -> List[Element]:
        """Apply each operator with rate scaled by the current curriculum difficulty."""
        diff = self.difficulty(timestep)
        self._fired = []
        out = elements
        for name, base_rate in self.operator_rates.items():
            rate = base_rate * diff
            if rate <= 0:
                continue
            before = out
            out = OPERATORS[name](out, rng, rate)
            if out != before:
                self._fired.append(name)
        return out

    @property
    def last_fired(self) -> List[str]:
        return list(self._fired)
