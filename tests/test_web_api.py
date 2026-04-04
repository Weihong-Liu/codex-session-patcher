# -*- coding: utf-8 -*-
"""
Web API 回归测试
"""
from __future__ import annotations

from unittest.mock import patch

from fastapi import HTTPException

from web.backend.api import _find_session
from web.backend.schemas import Session, SessionFormatEnum


def _make_session(session_id: str) -> Session:
    return Session(
        id=session_id,
        filename=f"{session_id}.jsonl",
        path=f"/tmp/{session_id}.jsonl",
        date="2026-04-02",
        mtime="2026-04-02 12:00:00",
        size=1,
        format=SessionFormatEnum.CODEX,
    )


def test_find_session_prefers_exact_id():
    sessions = [
        _make_session("deadbeef-1111-2222-3333"),
        _make_session("deadbeef-9999-8888-7777"),
    ]

    with patch("web.backend.api._get_cached_sessions", return_value=sessions):
        matched = _find_session("deadbeef-9999-8888-7777")

    assert matched is not None
    assert matched.id == "deadbeef-9999-8888-7777"


def test_find_session_rejects_ambiguous_legacy_prefix():
    sessions = [
        _make_session("deadbeef-1111-2222-3333"),
        _make_session("deadbeef-9999-8888-7777"),
    ]

    with patch("web.backend.api._get_cached_sessions", return_value=sessions):
        try:
            _find_session("deadbeef")
        except HTTPException as exc:
            assert exc.status_code == 409
            assert "刷新页面" in exc.detail
        else:
            raise AssertionError("Expected HTTPException for ambiguous legacy prefix")
