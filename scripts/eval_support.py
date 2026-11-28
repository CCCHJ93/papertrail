"""Shared evaluation contracts. Gold is source text/page, never transient IDs."""
import hashlib
import json
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def resolve_cases(store, cases):
    papers = store.papers()
    by_title = {}
    for p in papers:
        by_title.setdefault(p['title'], []).append(p['id'])
    for case in cases:
        if not case.get('question'):
            raise ValueError('评测问题不能为空。')
        titles = case.get('paper_titles', [])
        if any(len(by_title.get(t, [])) != 1 for t in titles):
            raise ValueError('文献标题不存在或不唯一，请修正评测范围。')
        yield dict(case, paper_ids=[by_title[t][0] for t in titles])


def retrieval_metrics(hits, gold):
    if not gold:
        return {'recall_at_k': None, 'reciprocal_rank': None}
    def matches(hit, item):
        return (hit['title'] == item['title'] and hit['page'] == item['page'] and
                (not item.get('text') or item['text'].casefold() in hit['text'].casefold()))
    found = [any(matches(h, g) for h in hits) for g in gold]
    first = next((i+1 for i, h in enumerate(hits) if any(matches(h, g) for g in gold)), None)
    return {'recall_at_k': sum(found)/len(gold), 'reciprocal_rank': 1/first if first else 0}


def snapshot(settings, cases_path):
    # Explicit allowlist: never include keys, tokens, endpoints or whole .env.
    names = ('llm_mode', 'llm_model', 'llm_max_tokens', 'llm_thinking', 'embedding_backend', 'local_embedding_model',
             'embedding_model', 'rerank_backend', 'local_rerank_model', 'rerank_model',
             'chunk_tokens', 'chunk_token_overlap', 'chunk_size', 'chunk_overlap')
    root = Path(__file__).resolve().parents[1]
    sources = ('app/agent.py', 'app/library.py', 'app/models.py', 'app/parsing.py')
    packages = {}
    for name in ('pypdf', 'numpy', 'faiss-cpu', 'rank-bm25', 'langgraph', 'sentence-transformers'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {'python': sys.version, 'packages': packages,
            'config': {k: str(getattr(settings, k)) for k in names},
            'source_sha256': {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources},
            'cases_sha256': hashlib.sha256(Path(cases_path).read_bytes()).hexdigest()}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
