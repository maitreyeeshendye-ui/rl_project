"""
Task definitions for the DOM simulator.

A task is an ordered sequence of sub-goals. Each sub-goal names a *target element ref*
and the *interaction type* required (click / type). The environment rewards the agent for
completing sub-goals in order and penalises wrong interactions. Because sub-goals reference
the ground-truth `ref` (stable across mutations), we can always tell whether the agent
picked the correct element even after the observable attributes changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .mutations import Element


@dataclass
class SubGoal:
    target_ref: str
    interaction: str          # "click" or "type"


@dataclass
class Task:
    name: str
    elements: List[Element]
    subgoals: List[SubGoal]

    def base_elements(self) -> List[Element]:
        return [e.clone() for e in self.elements]


def _login_page() -> List[Element]:
    return [
        Element(ref="user",   tag="input",  text="Username", elem_id="user-name",
                css_class="input_error form_input", parent="form", depth=2, x=0.5, y=0.30),
        Element(ref="pass",   tag="input",  text="Password", elem_id="password",
                css_class="input_error form_input", parent="form", depth=2, x=0.5, y=0.45),
        Element(ref="login",  tag="button", text="Login",    elem_id="login-button",
                css_class="submit-button btn_action", parent="form", depth=2, x=0.5, y=0.60),
        # distractors
        Element(ref="logo",   tag="div",    text="Swag Labs", elem_id="logo",
                css_class="app_logo", parent="root", depth=1, x=0.5, y=0.10),
        Element(ref="link1",  tag="a",      text="Forgot password?", elem_id="forgot",
                css_class="link", parent="form", depth=2, x=0.5, y=0.75),
    ]


def _todo_page() -> List[Element]:
    return [
        Element(ref="newtodo", tag="input",  text="What needs to be done?", elem_id="new-todo",
                css_class="new-todo", parent="header", depth=2, x=0.5, y=0.20),
        Element(ref="toggle",  tag="button", text="Add", elem_id="add-todo",
                css_class="add-button", parent="header", depth=2, x=0.8, y=0.20),
        # distractors
        Element(ref="title",   tag="h1",     text="todos", elem_id="title",
                css_class="title", parent="root", depth=1, x=0.5, y=0.05),
        Element(ref="filter1", tag="a",      text="All", elem_id="filter-all",
                css_class="filter", parent="footer", depth=2, x=0.3, y=0.90),
        Element(ref="filter2", tag="a",      text="Active", elem_id="filter-active",
                css_class="filter", parent="footer", depth=2, x=0.5, y=0.90),
    ]


TASKS = {
    "login": Task(
        name="login",
        elements=_login_page(),
        subgoals=[
            SubGoal("user", "type"),
            SubGoal("pass", "type"),
            SubGoal("login", "click"),
        ],
    ),
    "add_todo": Task(
        name="add_todo",
        elements=_todo_page(),
        subgoals=[
            SubGoal("newtodo", "type"),
            SubGoal("toggle", "click"),
        ],
    ),
}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; choices: {list(TASKS)}")
    return TASKS[name]
