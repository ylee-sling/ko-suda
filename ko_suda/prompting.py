# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Chat prompts for Gemma 3.

The prompts of every run are rendered by the engine itself from the GGUF file's own chat template
(``Server.apply_template``): that is what an app built on llama.cpp does, and it cannot drift from the file.
``gemma_prompt`` is an independent rendering of the same rule, kept as the reference that Stage 0 compares the
engine's rendering with (described, docs/stage0.md, Section 5.1), and ``STAND_IN_TEMPLATE`` is the template given
to the dry run's stand-ins, which have no released template of their own.

Gemma's turns: ``<start_of_turn>user\\n...<end_of_turn>\\n`` and ``<start_of_turn>model\\n...<end_of_turn>\\n``,
after one ``<bos>``. There is no system role: a system message is put at the start of the first user turn,
followed by a blank line.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

__all__ = ["STAND_IN_TEMPLATE", "chat_messages", "gemma_prompt"]

STAND_IN_TEMPLATE = (
    "{{ bos_token }}"
    "{% if messages[0]['role'] == 'system' %}{% set prefix = messages[0]['content'] + '\n\n' %}"
    "{% set rest = messages[1:] %}{% else %}{% set prefix = '' %}{% set rest = messages %}{% endif %}"
    "{% for m in rest %}{% set role = 'model' if m['role'] == 'assistant' else m['role'] %}"
    "{{ '<start_of_turn>' + role + '\n' + (prefix if loop.first else '') + (m['content'] | trim) + '<end_of_turn>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)


def chat_messages(system: str | None, turns: Sequence[tuple[str, str | None]]) -> list[dict[str, str]]:
    """Messages for a conversation: ``turns`` are (user text, reply or None); the last reply is usually None."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system}] if system else []
    for user, reply in turns:
        messages.append({"role": "user", "content": user})
        if reply is not None:
            messages.append({"role": "assistant", "content": reply})
    return messages


def gemma_prompt(messages: Sequence[Mapping[str, str]], add_generation_prompt: bool = True, bos: str = "") -> str:
    """Gemma 3's prompt for ``messages`` (module docstring), without ``<bos>`` unless ``bos`` gives its text."""
    prefix = ""
    rest = list(messages)
    if rest and rest[0]["role"] == "system":
        prefix = rest[0]["content"] + "\n\n"
        rest = rest[1:]
    out = [bos]
    for index, message in enumerate(rest):
        role = "model" if message["role"] == "assistant" else message["role"]
        out.append(f"<start_of_turn>{role}\n{prefix if index == 0 else ''}{message['content'].strip()}<end_of_turn>\n")
    if add_generation_prompt:
        out.append("<start_of_turn>model\n")
    return "".join(out)
