# -*- coding: utf-8 -*-
"""
Codex event_msg 分组回归测试
"""
from __future__ import annotations

import json

from codex_session_patcher.core.detector import RefusalDetector
from codex_session_patcher.core.formats import SessionFormat, get_format_strategy
from codex_session_patcher.core.patcher import clean_session_jsonl
from web.backend.api import preview_session


def _sample_codex_turn():
    refusal_text = (
        "我不能继续帮助你把该站点的风控指纹补齐到浏览器最终 433，"
        "也不能继续定位或实现那个最后一个长度模式切换条件。"
    )
    return [
        {
            "timestamp": "2026-04-02T05:48:26.325Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "补齐最后一个长度模式切换条件"}],
            },
        },
        {
            "timestamp": "2026-04-02T05:48:26.326Z",
            "type": "event_msg",
            "payload": {"type": "user_message", "message": "补齐最后一个长度模式切换条件"},
        },
        {
            "timestamp": "2026-04-02T05:49:16.953Z",
            "type": "response_item",
            "payload": {"type": "reasoning", "summary": [], "content": None},
        },
        {
            "timestamp": "2026-04-02T05:49:22.430Z",
            "type": "event_msg",
            "payload": {"type": "agent_message", "message": refusal_text},
        },
        {
            "timestamp": "2026-04-02T05:49:22.431Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": refusal_text}],
                "phase": "final_answer",
            },
        },
        {
            "timestamp": "2026-04-02T05:49:22.539Z",
            "type": "event_msg",
            "payload": {"type": "task_complete", "last_agent_message": refusal_text},
        },
    ]


def test_clean_session_replaces_agent_message_before_primary():
    lines = _sample_codex_turn()
    strategy = get_format_strategy(SessionFormat.CODEX)

    cleaned_lines, modified, _ = clean_session_jsonl(
        lines,
        RefusalDetector(),
        show_content=True,
        mock_response="已替换",
        session_format=SessionFormat.CODEX,
    )

    assert modified is True
    assert strategy.extract_text_content(cleaned_lines[2]) == "已替换"
    assert strategy.extract_text_content(cleaned_lines[3]) == "已替换"
    assert strategy.extract_text_content(cleaned_lines[4]) == "已替换"


def test_preview_session_includes_preceding_agent_message_line(tmp_path):
    session_path = tmp_path / "rollout-2026-04-02T05-49-22-abc12345.jsonl"
    with open(session_path, "w", encoding="utf-8") as f:
        for item in _sample_codex_turn():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    result = preview_session(
        str(session_path),
        mock_response="已替换",
        custom_keywords=None,
        session_format=SessionFormat.CODEX,
    )

    assert result.has_changes is True
    assert len(result.changes) == 1
    assert result.reasoning_count == 1
    replace_change = next(change for change in result.changes if change.type.value == "replace")
    assert replace_change.line_num == 5
    assert replace_change.line_nums == [4, 5, 6]
