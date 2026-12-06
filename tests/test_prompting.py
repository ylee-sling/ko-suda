# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Gemma's prompt (ko_suda/prompting.py): the rendering against strings written out by hand, and the stand-ins'
template rendered by Jinja against the Python rendering."""

from __future__ import annotations

import pytest

from ko_suda.prompting import STAND_IN_TEMPLATE, chat_messages, gemma_prompt


def test_prompt_by_hand() -> None:
    messages = chat_messages("너는 친구야.", [("안녕", "안녕!"), ("뭐 해?", None)])
    assert messages[0] == {"role": "system", "content": "너는 친구야."} and len(messages) == 4
    assert gemma_prompt(messages) == ("<start_of_turn>user\n너는 친구야.\n\n안녕<end_of_turn>\n"
                                      "<start_of_turn>model\n안녕!<end_of_turn>\n"
                                      "<start_of_turn>user\n뭐 해?<end_of_turn>\n"
                                      "<start_of_turn>model\n")
    assert gemma_prompt(chat_messages(None, [(" 안녕 ", None)]), bos="<bos>") == \
        "<bos><start_of_turn>user\n안녕<end_of_turn>\n<start_of_turn>model\n"
    assert gemma_prompt(chat_messages(None, [("안녕", "응")]), add_generation_prompt=False) == \
        "<start_of_turn>user\n안녕<end_of_turn>\n<start_of_turn>model\n응<end_of_turn>\n"


@pytest.mark.parametrize("system", [None, "짧게 대답해."])
def test_the_stand_in_template_is_the_same_rule(system: str | None) -> None:
    jinja2 = pytest.importorskip("jinja2")
    template = jinja2.Environment().from_string(STAND_IN_TEMPLATE)
    for turns in ([("안녕", None)], [("안녕", "응 안녕"), ("뭐 해?", None)], [("a", "b"), ("c", "d"), ("e", None)]):
        messages = chat_messages(system, turns)
        rendered = template.render(messages=messages, bos_token="<bos>", add_generation_prompt=True)
        assert rendered == gemma_prompt(messages, bos="<bos>")
