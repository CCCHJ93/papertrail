"""Multi-tier conversation memory with on-demand context compression & token savings tracking."""
import json
import re
from typing import Any

from .models import ProviderError


def estimate_tokens(text: str) -> int:
    """Fast bilingual token estimator (~1.5 chars/token for CJK, ~4 chars/token for Latin)."""
    if not text:
        return 0
    cjk = len(re.findall(r'[\u4e00-\u9fff]', text))
    other = max(0, len(text) - cjk)
    return max(1, int(cjk * 0.7 + other / 3.8))


def _extractive_compress(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic fallback compressor when LLM API is disabled or unavailable."""
    topics, findings, papers = [], [], []
    seen_papers = set()
    for t in turns:
        q = (t.get('question') or '').strip()
        if q:
            topics.append(q[:90])
        resp = t.get('response') or {}
        ans = (resp.get('answer') or '').strip()
        # Extract first factual sentence without long verbatim quotes
        first_line = next((ln.strip() for ln in ans.splitlines() if ln.strip() and not ln.startswith('【演示模式')), '')
        if first_line:
            findings.append(first_line[:140])
        for c in resp.get('citations') or []:
            title = c.get('title') or c.get('paper_id')
            if title and title not in seen_papers:
                seen_papers.add(title)
                papers.append(title[:60])
    return {
        'active_topics': topics[-4:],
        'key_findings': findings[-5:],
        'referenced_papers': papers[:6],
    }


def _llm_compress(turns: list[dict[str, Any]], models) -> dict[str, Any]:
    """Use DeepSeek/LLM JSON mode to compress older turns into compact structured working memory."""
    compact_turns = []
    for idx, t in enumerate(turns, 1):
        resp = t.get('response') or {}
        compact_turns.append({
            'turn': idx,
            'question': (t.get('question') or '')[:400],
            'answer_excerpt': (resp.get('answer') or '')[:800],
            'papers': list(dict.fromkeys(
                (c.get('title') or c.get('paper_id') or '') for c in (resp.get('citations') or [])
            ))[:4],
        })
    raw = models.chat([
        {
            'role': 'system',
            'content': (
                '你是科研对话记忆压缩器。将历史多轮问答压缩为极简结构化工作记忆 JSON，'
                '严格包含字段：active_topics (string[]，最多4条)、key_findings (string[]，最多5条，保留关键实体与指标)、'
                'referenced_papers (string[]，最多6条)。总字数控制在 260 字以内，不编造未提及信息。'
            ),
        },
        {'role': 'user', 'content': json.dumps(compact_turns, ensure_ascii=False)},
    ], json_mode=True, max_tokens=384)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or 'key_findings' not in parsed:
        raise ValueError('Invalid memory summary payload')
    return {
        'active_topics': [str(x)[:100] for x in (parsed.get('active_topics') or [])[:4]],
        'key_findings': [str(x)[:160] for x in (parsed.get('key_findings') or [])[:5]],
        'referenced_papers': [str(x)[:80] for x in (parsed.get('referenced_papers') or [])[:6]],
    }


class MemoryManager:
    """Two-tier session memory: Tier-1 verbatim recent turns + Tier-2 compressed working memory."""

    def __init__(self, keep_recent: int = 1, compress_after_turns: int = 2, compress_char_threshold: int = 1600):
        self.keep_recent = max(1, keep_recent)
        self.compress_after_turns = max(1, compress_after_turns)
        self.compress_char_threshold = max(200, compress_char_threshold)

    def build_context(self, history: list[dict[str, Any]], models=None, use_api: bool = False) -> dict[str, Any]:
        """Return formatted chat history messages, working memory object, and token compression metrics."""
        if not history:
            return {
                'messages': [],
                'working_memory': None,
                'stats': {
                    'total_turns': 0,
                    'compressed_turns': 0,
                    'kept_recent_turns': 0,
                    'compression_mode': 'none',
                    'raw_tokens_est': 0,
                    'compressed_tokens_est': 0,
                    'token_saved_pct': 0.0,
                },
            }

        raw_parts = []
        for t in history:
            q = (t.get('question') or '')[:1200]
            a = ((t.get('response') or {}).get('answer') or '')[:2000]
            raw_parts.append(q)
            raw_parts.append(a)
        raw_text = '\n'.join(raw_parts)
        raw_tokens = estimate_tokens(raw_text)

        needs_compression = (
            len(history) > self.compress_after_turns
            or (len(history) > self.keep_recent and len(raw_text) >= self.compress_char_threshold)
        )

        if not needs_compression:
            msgs = []
            for t in history:
                msgs.append({'role': 'user', 'content': (t.get('question') or '')[:1200]})
                msgs.append({'role': 'assistant', 'content': ((t.get('response') or {}).get('answer') or '')[:2000]})
            return {
                'messages': msgs,
                'working_memory': None,
                'stats': {
                    'total_turns': len(history),
                    'compressed_turns': 0,
                    'kept_recent_turns': len(history),
                    'compression_mode': 'none',
                    'raw_tokens_est': raw_tokens,
                    'compressed_tokens_est': raw_tokens,
                    'token_saved_pct': 0.0,
                },
            }

        older = history[:-self.keep_recent]
        recent = history[-self.keep_recent:]
        mode = 'extractive'
        if use_api and models is not None:
            try:
                summary = _llm_compress(older, models)
                mode = 'llm'
            except (ProviderError, ValueError, TypeError, KeyError):
                summary = _extractive_compress(older)
        else:
            summary = _extractive_compress(older)

        memory_text = (
            '<working_memory>\n'
            f"已讨论主题：{'; '.join(summary['active_topics']) or '无'}\n"
            f"相关文献：{', '.join(summary['referenced_papers']) or '无'}\n"
            f"历史要点：{' | '.join(summary['key_findings']) or '无'}\n"
            '</working_memory>'
        )
        msgs = [{'role': 'system', 'content': f'以下为前 {len(older)} 轮对话的压缩工作记忆（仅辅助指代与上下文连贯，非本次新证据）：\n{memory_text}'}]
        for t in recent:
            msgs.append({'role': 'user', 'content': (t.get('question') or '')[:1200]})
            msgs.append({'role': 'assistant', 'content': ((t.get('response') or {}).get('answer') or '')[:1500]})

        compressed_text = '\n'.join(m['content'] for m in msgs)
        compressed_tokens = estimate_tokens(compressed_text)
        saved_pct = round(max(0.0, (raw_tokens - compressed_tokens) / max(raw_tokens, 1)) * 100.0, 2)

        return {
            'messages': msgs,
            'working_memory': summary,
            'stats': {
                'total_turns': len(history),
                'compressed_turns': len(older),
                'kept_recent_turns': len(recent),
                'compression_mode': mode,
                'raw_tokens_est': raw_tokens,
                'compressed_tokens_est': compressed_tokens,
                'token_saved_pct': saved_pct,
            },
        }
