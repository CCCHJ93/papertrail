"""Page-level retrieval evaluation. No fabricated answer accuracy or entailment scores."""
import argparse
import json
import time
from pathlib import Path

from app.agent import PaperAgent
from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store
from .eval_support import resolve_cases, retrieval_metrics, snapshot


def main():
    parser = argparse.ArgumentParser(description='页级证据召回评测与消融实验')
    parser.add_argument('--cases', default='evaluation/demo_cases.json')
    parser.add_argument('--output', default='evaluation/results.json')
    parser.add_argument('--top-k', type=int, default=6)
    parser.add_argument('--generate', action='store_true', help='额外生成回答供人工核验；API 模式会调用模型')
    args = parser.parse_args()
    if not 1 <= args.top_k <= 40:
        parser.error('--top-k 必须在 1–40 之间')
    cases = json.loads(Path(args.cases).read_text(encoding='utf-8'))
    settings = Settings()
    store = Store(settings.data_dir)
    models = Models(settings)
    library = Library(store, models, settings)
    titles = {p['title'] for p in store.papers()}
    for case in cases:
        if not case.get('question'):
            parser.error('每个用例必须包含 question。')
        case.setdefault('gold', [])
        if any(g['title'] not in titles for g in case['gold']):
            parser.error('标注文献不在知识库中，请先导入对应论文。')
    cases = list(resolve_cases(store, cases))
    report = {'snapshot': snapshot(settings, args.cases), 'unit': 'title + physical_page + optional source_text', 'top_k': args.top_k,
              'embedding_backend': settings.embedding_backend, 'rerank_backend': settings.rerank_backend,
              'warning': '合成示例仅验证评测流程；页级召回不等于片段相关性、回答正确率或引用支持率。', 'runs': []}
    for mode, rerank in [('vector', False), ('hybrid', False), ('hybrid', True)]:
        details = []
        for case in cases:
            start = time.perf_counter()
            hits = library.search(case['question'], case['paper_ids'], top_k=args.top_k, mode=mode, rerank=rerank)
            elapsed = time.perf_counter() - start
            details.append({'question': case['question'], **retrieval_metrics(hits, case['gold']), 'seconds': elapsed,
                            'hits': [{k: h[k] for k in ['id', 'paper_id', 'title', 'page']} for h in hits]})
        labeled = [d for d in details if d['recall_at_k'] is not None]
        run = {'mode': mode, 'rerank': rerank, 'cases': details,
               'mean_recall_at_k': sum(d['recall_at_k'] for d in labeled) / max(len(labeled), 1),
               'mrr': sum(d['reciprocal_rank'] for d in labeled) / max(len(labeled), 1),
               'mean_seconds': sum(d['seconds'] for d in details) / max(len(details), 1)}
        report['runs'].append(run)
        print(f"{mode}, rerank={rerank}: Recall@{args.top_k}={run['mean_recall_at_k']:.3f}, MRR={run['mrr']:.3f}")
    if args.generate:
        agent = PaperAgent(library, models, settings)
        report['manual_review'] = [{'question': c['question'], 'response': agent.run(c['question'], mode=c.get('mode', 'qa'), paper_ids=c['paper_ids']),
                                    'answer_correct': None, 'citation_supported': None, 'reviewer_notes': ''}
                                   for c in cases]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'报告已保存：{output}')


if __name__ == '__main__':
    main()
