"""Real model smoke test with synthetic data isolated from the user's library."""
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from app.config import ROOT, Settings
from app.library import Library
from app.models import Models
from app.store import Store


def main():
    settings = Settings(llm_mode='demo', embedding_backend='local', rerank_backend='local',
                        local_embedding_model=str(ROOT / 'models/multilingual-e5-small'),
                        local_rerank_model=str(ROOT / 'models/bge-reranker-base'),
                        embedding_query_prefix='query: ', embedding_document_prefix='passage: ')
    models = Models(settings)
    docs = ['检索增强生成利用知识库证据辅助语言模型，减少幻觉。',
            '卷积神经网络用于图像分类。', '数据库事务支持原子性与一致性。']
    query = '如何借助外部文献降低大模型编造事实的风险？'
    started = time.perf_counter()
    vectors = models.embeddings(docs)
    query_vector = models.embeddings([query], is_query=True)
    scores = (vectors @ query_vector.T).reshape(-1)
    assert vectors.shape == (3, 384) and np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert int(np.argmax(scores)) == 0
    ranked = models.rerank(query, [{'id': str(i), 'text': doc, 'score': 1.0} for i, doc in enumerate(docs)])
    assert ranked[0]['id'] == '0'
    # Token-aware chunks must cover the end of a long page without silent truncation.
    long_page = ('检索增强生成将外部证据提供给模型。' * 100) + '最终结束标记'
    pieces = models.chunk_page(long_page)
    assert len(pieces) > 1 and '最终结束标记' in pieces[-1]
    lengths = [len(models._embed.tokenizer(settings.embedding_document_prefix + p)['input_ids']) for p in pieces]
    assert max(lengths) <= settings.local_max_length
    with tempfile.TemporaryDirectory(prefix='real-model-test-', dir=ROOT / 'data') as temp:
        store = Store(Path(temp))
        library = Library(store, models, settings)
        ids = []
        for i, doc in enumerate(docs):
            source = Path(temp) / f'doc{i}.txt'; source.write_text(doc, encoding='utf-8')
            job_id = store.new_job(); library.ingest(source, f'Synthetic-{i}.txt', job_id)
            job = store.job(job_id); assert job['status'] == 'done', job
            ids.append(job['paper_id'])
        for mode in ['vector', 'hybrid']:
            hits = library.search(query, mode=mode, rerank=True)
            assert hits[0]['paper_id'] == ids[0]
    report = {'status': 'passed', 'embedding_model': 'intfloat/multilingual-e5-small',
              'reranker_model': 'BAAI/bge-reranker-base', 'dimension': 384,
              'embedding_scores': scores.tolist(),
              'rerank_scores': [{'id': r['id'], 'score': r['rerank_score']} for r in ranked],
              'long_page_chunks': len(pieces), 'max_tokens_in_chunk': max(lengths),
              'seconds_including_first_load': time.perf_counter() - started,
              'note': 'Synthetic smoke test; does not establish academic benchmark accuracy.'}
    destination = ROOT / 'evaluation/local-model-smoke.json'
    destination.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
