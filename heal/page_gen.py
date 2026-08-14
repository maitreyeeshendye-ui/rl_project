"""
Random synthetic page generator for locator-healing training.

The original heal dataset only used two hard-coded task pages, so a learned model overfit
to their exact element patterns and failed to transfer to unseen real sites. This module
generates a broad *distribution* of plausible pages — varied tags, vocabularies, layouts,
depths, and distractor counts — so a DQN trained on them generalizes to pages it never saw
(e.g. TodoMVC). Every page still has exactly one designated target element with a stable
`ref`, so labels are always known after mutation.
"""
from __future__ import annotations

import random
from typing import List

from env.mutations import Element

# Vocabularies sampled to build diverse, realistic elements.
BUTTON_WORDS = [
    "Login", "Sign In", "Submit", "Continue", "Next", "Add", "Create", "Save",
    "Place Order", "Confirm", "Pay", "Add User", "Export", "Search", "Apply",
    "Delete", "Update", "Send", "Register", "Subscribe", "Checkout", "Proceed",
]
INPUT_WORDS = [
    "Username", "Email", "Password", "Search", "Card number", "Full name",
    "Address", "City", "Zip", "Phone", "Coupon", "Quantity", "Message",
]
LINK_WORDS = ["Home", "Docs", "Help", "Terms", "Forgot password?", "Back", "Cancel", "More"]
CLASSES = ["btn", "btn-primary", "form-input", "field", "action", "nav-link",
           "submit-button", "input_error", "new-todo", "primary", "secondary"]
CONTAINERS = ["form", "header", "footer", "toolbar", "sidebar", "root", "main", "modal"]


def _rand_id(rng: random.Random, word: str) -> str:
    slug = word.lower().replace(" ", "-").replace("?", "")
    style = rng.random()
    if style < 0.4:
        return slug
    elif style < 0.7:
        return slug + "-" + rng.choice(["btn", "field", "input", "el"])
    else:
        return rng.choice(["el", "cmp", "ui"]) + "-" + str(rng.randint(1, 99))


def random_page(rng: random.Random):
    """Return (elements, target_ref): a diverse page with one designated target."""
    n = rng.randint(5, 12)
    elements: List[Element] = []

    # The target: usually a button or input (the things tests interact with).
    target_tag = rng.choice(["button", "button", "input", "a"])
    if target_tag == "input":
        ttext = rng.choice(INPUT_WORDS)
    elif target_tag == "a":
        ttext = rng.choice(LINK_WORDS)
    else:
        ttext = rng.choice(BUTTON_WORDS)
    depth = rng.randint(1, 5)
    target = Element(
        ref="target", tag=target_tag, text=ttext, elem_id=_rand_id(rng, ttext),
        css_class=rng.choice(CLASSES), parent=rng.choice(CONTAINERS), depth=depth,
        x=rng.uniform(0.0, 1.0), y=rng.uniform(0.0, 1.0), visible=True,
    )
    elements.append(target)

    # Distractors: a realistic mix of other controls, some similar, some not.
    for i in range(n - 1):
        kind = rng.random()
        if kind < 0.45:
            tag = "button"; text = rng.choice(BUTTON_WORDS)
        elif kind < 0.7:
            tag = "input"; text = rng.choice(INPUT_WORDS)
        elif kind < 0.9:
            tag = "a"; text = rng.choice(LINK_WORDS)
        else:
            tag = rng.choice(["div", "span"]); text = rng.choice(BUTTON_WORDS + LINK_WORDS)
        elements.append(Element(
            ref=f"d{i}", tag=tag, text=text, elem_id=_rand_id(rng, text),
            css_class=rng.choice(CLASSES), parent=rng.choice(CONTAINERS),
            depth=rng.randint(1, 6), x=rng.uniform(0.0, 1.0), y=rng.uniform(0.0, 1.0),
            visible=rng.random() > 0.1,
        ))

    return elements, "target"
