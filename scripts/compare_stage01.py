"""Local-only A/B evaluation on isolated copies. Never calls generation APIs."""
import argparse
import types
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
from dataclasses import replace

from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store
from .eval_support import resolve_cases, retrieval_metrics, snapshot, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', required=True)
    p.add_argument('--source', default='data', type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--top-k', type=int, default=6)
    p.add_argument('--no-rerank', action='store_true')
    p.add_argument('--reuse-baseline', type=Path, help='复用同用例、同文献版本、同模型配置的已保存旧版结果')
    a = p.parse_args()
    if a.output_dir.exists():
        p.error('输出目录必须是新目录，防止覆盖既有评测。')
    a.output_dir.mkdir(parents=True)
    settings = Settings(llm_mode='demo')
    if settings.embedding_backend == 'api' or settings.rerank_backend == 'api':
        p.error('该对照脚本只允许本地模型或离线演示后端。')
    cases = json.loads(Path(a.cases).read_text(encoding='utf-8'))
    baseline_path = Path('evaluation/baseline/library.py')
    baseline_source = baseline_path.read_text(encoding='utf-8')
    baseline = types.ModuleType('app.stage0_library')
    baseline.__package__ = 'app'
    # SQL column names only: archived algorithm stays unchanged, while allowing
    # the old six-column INSERT to run against the additive schema migration.
    adapted = baseline_source.replace('INSERT INTO chunks VALUES (?,?,?,?,?,?)',
        'INSERT INTO chunks(id,paper_id,page,text,vector,signature) VALUES (?,?,?,?,?,?)')
    exec(compile(adapted, str(baseline_path), 'exec'), baseline.__dict__)
    model = Models(settings)
    report = {'snapshot': snapshot(settings, a.cases), 'top_k': a.top_k,
              'baseline_sha256': hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
              'baseline_compatibility_change': 'explicit INSERT column names only',
              'rerank': not a.no_rerank, 'note': '开发集、本地检索对照；不是回答准确率。', 'runs': []}
    variants = [('baseline', baseline.Library), ('structured', Library)]
    if a.reuse_baseline:
        prior = json.loads(a.reuse_baseline.read_text(encoding='utf-8'))
        for key in ('baseline_sha256', 'top_k', 'rerank'):
            if prior[key] != report[key]: raise ValueError(f'基线不兼容：{key}')
        # Generation settings are irrelevant: this runner never generates.
        before_config = {k:v for k,v in prior['snapshot']['config'].items() if not k.startswith('llm_')}
        now_config = {k:v for k,v in report['snapshot']['config'].items() if not k.startswith('llm_')}
        if before_config != now_config:
            raise ValueError('基线不兼容：检索模型或分块配置')
        if prior['snapshot']['cases_sha256'] != report['snapshot']['cases_sha256']:
            raise ValueError('基线不兼容：用例文件')
        with sqlite3.connect(a.source/'library.sqlite3') as db:
            versions = {(t, sha) for t, sha in db.execute('SELECT title,sha FROM papers WHERE archived=0')}
        if versions != {(p['title'],p['sha256']) for p in prior['document_versions']}:
            raise ValueError('文献版本不同，不能复用基线。')
        report['runs'] = [r for r in prior['runs'] if r['name'] == 'baseline']
        if len(report['runs']) != 1: raise ValueError('缺少基线结果。')
        report['baseline_reused_from'] = str(a.reuse_baseline)
        variants = [('structured', Library)]
    for name, cls in variants:
        target = a.output_dir/name
        target.mkdir()
        with sqlite3.connect(a.source/'library.sqlite3') as src, sqlite3.connect(target/'library.sqlite3') as dst:
            src.backup(dst)
        shutil.copytree(a.source/'uploads', target/'uploads')
        config = replace(settings, data_dir=target.resolve())
        store = Store(config.data_dir)
        report.setdefault('document_versions', [{'title': p['title'], 'sha256': p['sha']} for p in store.papers()])
        library = cls(store, model, config)
        job = store.new_job(); started = time.perf_counter(); library.rebuild(job)
        if store.job(job)['status'] != 'done':
            raise RuntimeError(store.job(job))
        build_seconds = time.perf_counter()-started
        details = []
        for c in resolve_cases(store, cases):
            started = time.perf_counter()
            hits = library.search(c['question'], c['paper_ids'], a.top_k, rerank=not a.no_rerank)
            details.append({'id': c.get('id'), 'question': c['question'],
                            **retrieval_metrics(hits, c.get('gold', [])),
                            'seconds': time.perf_counter()-started,
                            'hits': hits})
            print(name, c.get('id'), details[-1]['recall_at_k'], flush=True)
        labeled = [d for d in details if d['recall_at_k'] is not None]
        # Measure index preparation separately from model inference.
        timing = {}
        if name == 'structured':
            from app.indexes import IndexCache
            cache = IndexCache(store)
            t = time.perf_counter(); cache.get(None, config.embedding_signature); timing['cold_index_seconds'] = time.perf_counter()-t
            t = time.perf_counter(); cache.get(None, config.embedding_signature); timing['warm_index_seconds'] = time.perf_counter()-t
        run = {'name': name, 'build_seconds': build_seconds, 'chunks': len(store.chunks()),
               'recall_at_k': sum(d['recall_at_k'] for d in labeled)/max(1,len(labeled)),
               'mrr': sum(d['reciprocal_rank'] for d in labeled)/max(1,len(labeled)),
               'mean_seconds': sum(d['seconds'] for d in details)/max(1,len(details)),
               **timing, 'cases': details}
        report['runs'].append(run)
        save(a.output_dir/'results.json', report)
    print(json.dumps([{k:v for k,v in r.items() if k!='cases'} for r in report['runs']], indent=2))


if __name__ == '__main__': main()
