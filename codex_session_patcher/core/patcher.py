# -*- coding: utf-8 -*-
"""
会话清理逻辑 — 支持 Codex CLI 和 Claude Code 两种格式
"""

import json
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass

from .constants import MOCK_RESPONSE
from .detector import RefusalDetector
from .formats import SessionFormat, get_format_strategy


@dataclass
class ChangeDetail:
    """修改详情"""
    line_num: int
    change_type: str  # 'replace', 'delete', 'remove_thinking'
    original_content: Optional[str] = None
    new_content: Optional[str] = None
    line_nums: Optional[List[int]] = None  # 所有关联行号（含冗余副本）


def collect_refusal_groups(
    lines: List[dict],
    detector: RefusalDetector,
    session_format: SessionFormat,
) -> Tuple[List[Tuple[int, List[int]]], Set[int]]:
    """收集拒绝消息分组。

    Codex 一轮回复通常会同时出现：
    - `event_msg/agent_message`
    - `response_item/message`
    - `event_msg/task_complete`

    其中 `agent_message` 有时会出现在主 `response_item` 之前。
    这里将前后相邻、文本一致的 event_msg 一并挂到同一个 primary 上，
    避免只替换到其中一部分。
    """
    strategy = get_format_strategy(session_format)
    refusal_entries = []
    for idx, msg in strategy.get_assistant_messages(lines):
        content = strategy.extract_text_content(msg)
        if not content or not detector.detect(content):
            continue
        refusal_entries.append({
            'idx': idx,
            'msg': msg,
            'content': content,
        })

    refusal_lines = {entry['idx'] for entry in refusal_entries}
    if not refusal_entries:
        return [], refusal_lines

    groups: List[Tuple[int, List[int]]] = []
    assigned: Set[int] = set()

    def _collect_neighbors(primary_pos: int) -> List[int]:
        primary_content = refusal_entries[primary_pos]['content']
        companions: List[int] = []

        left = primary_pos - 1
        while left >= 0:
            candidate = refusal_entries[left]
            if candidate['idx'] in assigned:
                left -= 1
                continue
            if candidate['msg'].get('type') != 'event_msg' or candidate['content'] != primary_content:
                break
            companions.append(candidate['idx'])
            assigned.add(candidate['idx'])
            left -= 1

        right = primary_pos + 1
        while right < len(refusal_entries):
            candidate = refusal_entries[right]
            if candidate['idx'] in assigned:
                right += 1
                continue
            if candidate['msg'].get('type') != 'event_msg' or candidate['content'] != primary_content:
                break
            companions.append(candidate['idx'])
            assigned.add(candidate['idx'])
            right += 1

        return sorted(companions)

    for pos, entry in enumerate(refusal_entries):
        if entry['idx'] in assigned or entry['msg'].get('type') == 'event_msg':
            continue
        primary_idx = entry['idx']
        assigned.add(primary_idx)
        groups.append((primary_idx, _collect_neighbors(pos)))

    # 极端情况下只有 event_msg 命中，也要保证能被替换。
    for pos, entry in enumerate(refusal_entries):
        if entry['idx'] in assigned:
            continue
        primary_idx = entry['idx']
        assigned.add(primary_idx)
        groups.append((primary_idx, _collect_neighbors(pos)))

    groups.sort(key=lambda item: item[0])
    return groups, refusal_lines


def clean_session_jsonl(
    lines: List[Dict[str, Any]],
    detector: RefusalDetector,
    show_content: bool = False,
    mock_response: Optional[str] = None,
    session_format: SessionFormat = SessionFormat.CODEX,
) -> Tuple[List[Dict[str, Any]], bool, List[ChangeDetail]]:
    """
    清洗 JSONL 会话数据

    Args:
        lines: JSONL 行列表
        detector: 拒绝检测器
        show_content: 是否返回详细内容
        mock_response: 替换文本
        session_format: 会话格式

    Returns:
        (清洗后的行列表, 是否进行了修改, 修改详情列表)
    """
    modified = False
    changes = []

    if mock_response is None:
        mock_response = MOCK_RESPONSE

    strategy = get_format_strategy(session_format)

    # 1. 替换拒绝的助手消息
    refusal_groups, _ = collect_refusal_groups(lines, detector, session_format)

    for primary_idx, companion_idxs in refusal_groups:
        primary_msg = lines[primary_idx]
        content = strategy.extract_text_content(primary_msg)
        all_line_nums = sorted([primary_idx + 1] + [i + 1 for i in companion_idxs])

        change = ChangeDetail(
            line_num=primary_idx + 1,
            change_type='replace',
            line_nums=all_line_nums,
        )
        if show_content:
            change.original_content = content[:500] + ('...' if len(content) > 500 else '')
            change.new_content = mock_response
        changes.append(change)

        # 替换 primary 行
        lines[primary_idx] = strategy.update_text_content(primary_msg, mock_response)
        # 替换所有 companion 行
        for cidx in companion_idxs:
            lines[cidx] = strategy.update_text_content(lines[cidx], mock_response)
        modified = True

    # 2. 删除独立的 thinking/reasoning 行（Codex 格式）
    thinking_items = strategy.get_thinking_items(lines)
    if thinking_items:
        for idx, item in thinking_items:
            change = ChangeDetail(
                line_num=idx + 1,
                change_type='delete'
            )
            if show_content:
                payload = lines[idx].get('payload', {})
                summary = payload.get('summary', [])
                if isinstance(summary, list):
                    texts = [s.get('text', '') for s in summary if isinstance(s, dict)]
                    content_preview = ' '.join(texts)[:100]
                else:
                    content_preview = str(summary)[:100]
                if not content_preview:
                    content_preview = '推理内容'
                change.original_content = content_preview + ('...' if len(content_preview) >= 100 else '')
            changes.append(change)
            lines[idx] = None
            modified = True

    # 3. 移除嵌入在消息 content[] 中的 thinking 块（Claude Code 格式）
    for idx, line in enumerate(lines):
        if line is None:
            continue
        updated, removed_count = strategy.remove_thinking_from_message(line)
        if removed_count > 0:
            change = ChangeDetail(
                line_num=idx + 1,
                change_type='remove_thinking'
            )
            if show_content:
                change.original_content = f'移除 {removed_count} 个 thinking block'
            changes.append(change)
            lines[idx] = updated
            modified = True

    # 4. 过滤掉标记为 None 的行
    lines = [line for line in lines if line is not None]

    return lines, modified, changes


def save_session_jsonl(lines: List[Dict[str, Any]], file_path: str) -> None:
    """保存 JSONL 会话数据"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            for line in lines:
                line_copy = {k: v for k, v in line.items() if not k.startswith('_')}
                f.write(json.dumps(line_copy, ensure_ascii=False) + '\n')
    except PermissionError as e:
        raise ValueError(f"写入文件失败，权限不足: {file_path}\n{e}")
    except Exception as e:
        raise ValueError(f"写入文件失败: {file_path}\n{e}")
