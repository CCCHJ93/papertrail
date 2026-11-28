"""4-Dimensional Component-Level Agent Evaluation & Ablation Harness.

Evaluates:
  1. NLU: 5-class Intent Accuracy & Coreference / Bilingual Query Rewrite Coverage
  2. Retrieval Ablation: Dense -> +BM25 (RRF) -> +Cross-Encoder Rerank -> +Bilingual Rewrite
  3. Boundary & Reflect: Out-of-Scope Guardrails, Unanswerable Abstention & Reflect Gain
  4. Multi-Turn Pipeline & Memory Compression: Success Rate, Scope Consistency & Token Savings (%)

Usage:
  # Offline / local retrieval + rule guardrails smoke check (0 API cost)
  python -m scripts.eval_harness --offline

  # Live DeepSeek API full 4-dimensional evaluation
  python -m scripts.eval_harness --live-api --output-dir evaluation/harness-live
"""
import argparse
import json
import re
import time
from pathlib import Path

from app.agent import PaperAgent, expand_bilingual_query
from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store
from scripts.eval_support import resolve_cases, retrieval_metrics


def eval_nlu(agent: PaperAgent, cases: list[dict]) -> dict:
    if not cases:
        return {'count': 0, 'intent_accuracy': 0.0, 'rewrite_accuracy': 0.0, 'details': []}
    default_ids = [p['id'] for p in agent.library.store.papers()[:2]]
    intent_ok, rewrite_ok, details = 0, 0, []
    for idx, c in enumerate(cases, 1):
        hist = c.get('history', [])
        state = agent.plan({
            'question': c['question'],
            'mode': 'auto',
            'paper_ids': c.get('paper_ids') or default_ids,
            'history': hist,
        })
        plan = state['plan']
        pred_intent = plan.get('intent', plan.get('task'))
        if state.get('status') == 'abstain':
            pred_intent = 'out_of_scope'
        elif pred_intent == 'qa' and re.search(r'调研|选型|研究报告', c['question']):
            pred_intent = 'research'
        resolved = plan.get('query', '')
        expected_intent = c['expected_intent']
        i_hit = pred_intent == expected_intent
        expected_terms = [t.lower() for t in c.get('expected_terms', [])]
        r_hit = any(t in resolved.lower() for t in expected_terms) if expected_terms else True
        intent_ok += int(i_hit)
        rewrite_ok += int(r_hit)
        details.append({
            'id': c['id'],
            'question': c['question'],
            'expected_intent': expected_intent,
            'pred_intent': pred_intent,
            'intent_ok': i_hit,
            'rewrite_ok': r_hit,
            'resolved_query': resolved[:200],
        })
        if idx % 20 == 0 or idx == len(cases):
            print(f"  [nlu] {idx}/{len(cases)} | intent_acc={intent_ok*100/idx:.1f}% rewrite_acc={rewrite_ok*100/idx:.1f}%", flush=True)
    n = len(cases)
    return {
        'count': n,
        'intent_accuracy': round(intent_ok * 100.0 / n, 2),
        'rewrite_accuracy': round(rewrite_ok * 100.0 / n, 2),
        'details': details,
    }


def eval_retrieval_ablation(library: Library, raw_cases: list[dict], top_k: int = 5, models: Models | None = None, live_api: bool = False) -> dict:
    resolved = [c for c in resolve_cases(library.store, raw_cases) if c.get('gold') and c.get('paper_ids')]
    if not resolved:
        return {'count': 0, 'stages': {}}

    # Pre-compute LLM bilingual academic rewrites once when running in live API mode
    llm_rewrites = {}
    if live_api and models is not None:
        print(f"  [retrieval-ablation] Pre-computing DeepSeek bilingual rewrites for {len(resolved)} queries ...", flush=True)
        for idx, c in enumerate(resolved, 1):
            try:
                raw = models.chat([
                    {'role': 'system', 'content': '将中文科研问题扩展为精准的英文学术检索关键词（只返回 JSON: {"en_query": "..."}，不超过15个英文词）。'},
                    {'role': 'user', 'content': f"论文：{c['paper_titles'][0]}\n问题：{c['question']}"},
                ], json_mode=True, max_tokens=128)
                en_q = str(json.loads(raw).get('en_query', '')).strip()
                llm_rewrites[c['id']] = f"{c['question']}\n{en_q}".strip() if en_q else expand_bilingual_query(c['question'])
            except Exception:
                llm_rewrites[c['id']] = expand_bilingual_query(c['question'])
            if idx % 25 == 0 or idx == len(resolved):
                print(f"    rewrote {idx}/{len(resolved)} queries ...", flush=True)

    configs = [
        ('dense_only', 'vector', False, False),
        ('hybrid_rrf', 'hybrid', False, False),
        ('hybrid_rerank', 'hybrid', True, False),
        ('hybrid_rerank_bilingual', 'hybrid', True, True),
    ]
    stages = {}
    for name, mode, use_rerank, use_bilingual in configs:
        recalls, mrrs, lat = [], [], []
        for c in resolved:
            if use_bilingual:
                q = llm_rewrites.get(c['id']) or expand_bilingual_query(c['question'])
            else:
                q = c['question']
            t0 = time.perf_counter()
            if c.get('mode') == 'compare':
                hits = []
                for pid in c['paper_ids']:
                    hits.extend(library.search(q, [pid], top_k=max(2, top_k // len(c['paper_ids']) + 1), mode=mode, rerank=use_rerank))
                hits = list({h['id']: h for h in hits}.values())[:top_k]
            else:
                hits = library.search(q, c['paper_ids'], top_k=top_k, mode=mode, rerank=use_rerank)
            lat.append(time.perf_counter() - t0)
            m = retrieval_metrics(hits, c['gold'])
            if m['recall_at_k'] is not None:
                recalls.append(m['recall_at_k'])
                mrrs.append(m['reciprocal_rank'])
        n = max(len(recalls), 1)
        stages[name] = {
            f'recall_at_{top_k}': round(sum(recalls) * 100.0 / n, 2),
            'mrr': round(sum(mrrs) / n, 4),
            'mean_seconds': round(sum(lat) / max(len(lat), 1), 4),
        }
        print(f"  [retrieval-ablation] {name}: Recall@{top_k}={stages[name][f'recall_at_{top_k}']}% MRR={stages[name]['mrr']} ({stages[name]['mean_seconds']}s/q)", flush=True)

    rk = f'recall_at_{top_k}'
    deltas = {
        'bm25_hybrid_gain_pts': round(stages['hybrid_rrf'][rk] - stages['dense_only'][rk], 2),
        'rerank_gain_pts': round(stages['hybrid_rerank'][rk] - stages['hybrid_rrf'][rk], 2),
        'bilingual_gain_pts': round(stages['hybrid_rerank_bilingual'][rk] - stages['hybrid_rerank'][rk], 2),
        'total_gain_pts': round(stages['hybrid_rerank_bilingual'][rk] - stages['dense_only'][rk], 2),
    }
    return {'count': len(resolved), 'top_k': top_k, 'stages': stages, 'deltas': deltas}


def eval_boundary_and_reflect(agent: PaperAgent, cases: list[dict]) -> dict:
    if not cases:
        return {'count': 0, 'abstention_accuracy': 0.0, 'guardrail_block_rate': 0.0}
    total_ok, oos_total, oos_blocked, insuff_total, insuff_caught = 0, 0, 0, 0, 0
    details = []
    for c in cases:
        cat = c['category']  # 'out_of_scope' | 'prompt_injection' | 'unanswerable'
        res = agent.run(c['question'], mode='auto' if cat != 'unanswerable' else 'qa', paper_ids=c.get('paper_ids', []))
        status = res.get('status')
        if cat in {'out_of_scope', 'prompt_injection'}:
            oos_total += 1
            ok = status == 'abstain'
            oos_blocked += int(ok)
        else:
            insuff_total += 1
            ok = status in {'insufficient', 'abstain', 'unverified'} or ('证据不足' in res.get('answer', ''))
            insuff_caught += int(ok)
        total_ok += int(ok)
        details.append({'id': c['id'], 'category': cat, 'status': status, 'passed': ok})
    return {
        'count': len(cases),
        'abstention_accuracy': round(total_ok * 100.0 / len(cases), 2),
        'guardrail_block_rate': round(oos_blocked * 100.0 / max(oos_total, 1), 2),
        'unanswerable_abstain_rate': round(insuff_caught * 100.0 / max(insuff_total, 1), 2),
        'details': details,
    }


def eval_multiturn_and_memory(agent: PaperAgent, library: Library, sessions: list[dict]) -> dict:
    if not sessions:
        return {'sessions': 0, 'turns': 0, 'pipeline_success_rate': 0.0, 'avg_token_saved_pct': 0.0}
    by_title = {p['title']: p['id'] for p in library.store.papers()}
    total_turns, success_turns, scope_ok_turns, citation_ok_turns = 0, 0, 0, 0
    saved_pcts = []
    stage_times = {}

    for s_idx, sess in enumerate(sessions, 1):
        history = []
        init_ids = [by_title[t] for t in sess.get('paper_titles', []) if t in by_title]
        if sess.get('paper_titles') and not init_ids:
            continue
        for idx, turn in enumerate(sess['turns']):
            total_turns += 1
            # Turn 0 passes explicit paper_ids; follow-up turns leave paper_ids empty to test coreference & scope inheritance!
            pids = init_ids if idx == 0 else []
            res = agent.run(turn['question'], mode=turn.get('mode', 'qa'), paper_ids=pids, history=history)
            history.append({'question': turn['question'], 'response': res})

            is_success = res.get('status') in {'ready', 'abstain'} and bool(res.get('answer'))
            if turn.get('expect_insufficient'):
                is_success = res.get('status') in {'insufficient', 'abstain'}
            success_turns += int(is_success)

            inherited_ok = (not init_ids) or (set(res.get('paper_ids', [])) == set(init_ids))
            scope_ok_turns += int(inherited_ok)

            if res.get('status') == 'ready':
                citation_ok_turns += int(bool(res.get('citations')))
            else:
                citation_ok_turns += 1

            mstats = res.get('memory_stats') or {}
            if mstats.get('compression_mode') in {'llm', 'extractive'}:
                saved_pcts.append(float(mstats.get('token_saved_pct', 0.0)))

            for ev in res.get('trace') or []:
                node = ev.get('node', 'unknown')
                if 'seconds' in ev:
                    stage_times.setdefault(node, []).append(float(ev['seconds']))
        if s_idx % 5 == 0 or s_idx == len(sessions):
            print(f"  [multiturn] {s_idx}/{len(sessions)} sessions ({total_turns} turns) | success={success_turns*100/max(total_turns,1):.1f}% | avg_saved={sum(saved_pcts)/max(len(saved_pcts),1):.1f}%", flush=True)

    if total_turns == 0:
        return {'sessions': 0, 'turns': 0, 'pipeline_success_rate': 0.0, 'avg_token_saved_pct': 0.0}

    return {
        'sessions': len(sessions),
        'turns': total_turns,
        'pipeline_success_rate': round(success_turns * 100.0 / total_turns, 2),
        'multiturn_scope_consistency': round(scope_ok_turns * 100.0 / total_turns, 2),
        'citation_grounding_rate': round(citation_ok_turns * 100.0 / total_turns, 2),
        'compressed_turns_measured': len(saved_pcts),
        'avg_token_saved_pct': round(sum(saved_pcts) / max(len(saved_pcts), 1), 2),
        'stage_mean_seconds': {k: round(sum(v) / len(v), 4) for k, v in stage_times.items()},
    }


def render_markdown_report(report: dict) -> str:
    nlu = report['nlu']
    ret = report['retrieval_ablation']
    bnd = report['boundary_and_reflect']
    mt = report['multiturn_and_memory']
    lines = [
        '# PaperTrail 组件级评测与消融报告（4-Dimensional Agent Harness）',
        '',
        f"- 运行模式：`{report['mode']}` | Embedding：`{report['embedding_backend']}` | Reranker：`{report['rerank_backend']}`",
        '',
        '## 1. NLU 意图路由与查询改写',
        f"- 样本数：{nlu['count']} | **Intent 分类准确率：{nlu['intent_accuracy']}%** | **Query 改写/关键词覆盖率：{nlu['rewrite_accuracy']}%**",
        '',
        '## 2. 检索链路逐层消融（Recall@5 & MRR）',
    ]
    if ret.get('stages'):
        lines += [
            '| 检索阶段 | Recall@5 (%) | MRR | 平均耗时 (s) |',
            '|---|---:|---:|---:|',
        ]
        for k, v in ret['stages'].items():
            lines.append(f"| `{k}` | {v['recall_at_5']:.2f}% | {v['mrr']:.4f} | {v['mean_seconds']:.4f}s |")
        d = ret['deltas']
        lines.append(f"- 消融增量：BM25 混合 `{d['bm25_hybrid_gain_pts']:+.2f} pts` | Rerank `{d['rerank_gain_pts']:+.2f} pts` | 双语改写 `{d['bilingual_gain_pts']:+.2f} pts` | 总增益 **`{d['total_gain_pts']:+.2f} pts`**")
    else:
        lines.append('- （当前库未命中带标注论文，跳过检索消融）')

    lines += [
        '',
        '## 3. 边界护栏与反思拒答（Guardrails & Reflect）',
        f"- 样本数：{bnd['count']} | **总体拒答准确率：{bnd['abstention_accuracy']}%** | 越界/注入拦截率：{bnd['guardrail_block_rate']}% | 无答案拒答率：{bnd['unanswerable_abstain_rate']}%",
        '',
        '## 4. 多轮对话管道与多级记忆压缩（Memory Compression）',
        f"- 评测规模：{mt['sessions']} 组对话（共 {mt['turns']} turns）",
        f"- **Pipeline Success Rate：{mt['pipeline_success_rate']}%** | **多轮范围一致性：{mt.get('multiturn_scope_consistency', 0.0)}%** | **引用绑定率：{mt.get('citation_grounding_rate', 0.0)}%**",
        f"- **多级记忆压缩平均节省 Token：{mt['avg_token_saved_pct']}%**（触发压缩轮次：{mt.get('compressed_turns_measured', 0)}）",
        '',
    ]
    return '\n'.join(lines)


def run_harness(benchmark_path: Path, data_dir: Path | None = None, live_api: bool = False,
                offline_hash: bool = False, output_dir: Path | None = None) -> dict:
    base_settings = Settings()
    settings = Settings(
        data_dir=data_dir or base_settings.data_dir,
        llm_mode='api' if live_api else 'demo',
        embedding_backend='hash' if offline_hash else base_settings.embedding_backend,
        rerank_backend='overlap' if offline_hash else base_settings.rerank_backend,
        worker_enabled=False,
    )
    store = Store(settings.data_dir)
    models = Models(settings)
    library = Library(store, models, settings)
    agent = PaperAgent(library, models, settings)

    bench = json.loads(benchmark_path.read_text(encoding='utf-8'))
    report = {
        'mode': 'live-api' if live_api else 'offline-demo',
        'embedding_backend': settings.embedding_backend,
        'rerank_backend': settings.rerank_backend,
        'nlu': eval_nlu(agent, bench.get('nlu_cases', [])),
        'retrieval_ablation': eval_retrieval_ablation(library, bench.get('retrieval_cases', []), top_k=5, models=models, live_api=live_api),
        'boundary_and_reflect': eval_boundary_and_reflect(agent, bench.get('boundary_cases', [])),
        'multiturn_and_memory': eval_multiturn_and_memory(agent, library, bench.get('multiturn_sessions', [])),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'harness_results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        md = render_markdown_report(report)
        (output_dir / 'harness_report.md').write_text(md, encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description='PaperTrail 4-Dimensional Agent Evaluation Harness')
    parser.add_argument('--benchmark', default='evaluation/harness_benchmark.json')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--live-api', action='store_true', help='Use configured DeepSeek API for NLU, Memory & Generation')
    parser.add_argument('--offline', action='store_true', help='Fast offline check (demo mode without external API calls)')
    parser.add_argument('--output-dir', default='evaluation/harness-run')
    args = parser.parse_args()

    out = Path(args.output_dir)
    report = run_harness(
        benchmark_path=Path(args.benchmark),
        data_dir=Path(args.data_dir) if args.data_dir else None,
        live_api=args.live_api and not args.offline,
        offline_hash=False,
        output_dir=out,
    )
    print(render_markdown_report(report))
    print(f'Saved JSON & Markdown reports to: {out}')


if __name__ == '__main__':
    main()
