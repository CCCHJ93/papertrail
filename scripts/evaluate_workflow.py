"""Full workflow evaluation; default is local extract-only, API is opt-in."""
import argparse
import json
import time
from pathlib import Path

from app.agent import PaperAgent
from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store
from .eval_support import resolve_cases, snapshot, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--output', default='evaluation/workflow-results.json')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--generate', action='store_true', help='明确启用配置的外部生成 API')
    args = parser.parse_args()
    settings = Settings()
    if args.data_dir:
        settings.data_dir = args.data_dir.resolve()
    if not args.generate:
        settings.llm_mode = 'demo'
    store = Store(settings.data_dir)
    models = Models(settings)
    agent = PaperAgent(Library(store, models, settings), models, settings)
    cases = list(resolve_cases(store, json.loads(Path(args.cases).read_text(encoding='utf-8'))))
    results = []
    for c in cases:
        start = time.perf_counter()
        try:
            result = agent.run(c['question'], c.get('mode', 'qa'), c['paper_ids'])
            results.append({'id': c.get('id'), 'question': c['question'], 'mode': c.get('mode', 'qa'),
                            'expected': c.get('expected'),
                            'seconds': time.perf_counter()-start, 'response': result,
                            'manual': {'answer_correct': None, 'claim_support_rate': None,
                                       'unnecessary_abstention': None, 'notes': ''}})
        except Exception as exc:
            results.append({'id': c.get('id'), 'error_type': type(exc).__name__, 'seconds': time.perf_counter()-start})
    save(args.output, {'snapshot': snapshot(settings, args.cases), 'generation_enabled': args.generate,
                       'warning': '功能运行不等于回答正确；人工字段必须独立标注。', 'cases': results})
    print(f'{len(results)} cases saved to {args.output}')
    if any('error_type' in result for result in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
