# -*- coding: utf-8 -*-
"""
会话唯一标识回归测试
"""
from __future__ import annotations

import json

from codex_session_patcher.core.formats import SessionFormat
from codex_session_patcher.core.parser import SessionParser


def _write_jsonl(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def test_codex_session_ids_keep_full_suffix(tmp_path):
    session_dir = tmp_path / "codex"
    payload = {
        "type": "response_item",
        "payload": {"type": "message", "role": "assistant", "content": []},
    }
    _write_jsonl(
        session_dir / "rollout-2026-04-01T08-00-00-deadbeef-1111-2222-3333.jsonl",
        payload,
    )
    _write_jsonl(
        session_dir / "rollout-2026-04-01T08-10-00-deadbeef-9999-8888-7777.jsonl",
        payload,
    )

    sessions = SessionParser(str(session_dir), session_format=SessionFormat.CODEX).list_sessions()
    ids = {session.session_id for session in sessions}

    assert ids == {
        "deadbeef-1111-2222-3333",
        "deadbeef-9999-8888-7777",
    }


def test_claude_session_ids_keep_full_uuid(tmp_path):
    session_dir = tmp_path / "claude"
    payload = {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    }
    _write_jsonl(session_dir / "12345678-aaaa-bbbb-cccc-111111111111.jsonl", payload)
    _write_jsonl(session_dir / "12345678-dddd-eeee-ffff-222222222222.jsonl", payload)

    sessions = SessionParser(str(session_dir), session_format=SessionFormat.CLAUDE_CODE).list_sessions()
    ids = {session.session_id for session in sessions}

    assert ids == {
        "12345678-aaaa-bbbb-cccc-111111111111",
        "12345678-dddd-eeee-ffff-222222222222",
    }
