import json
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.library import Library
from app.main import create_app
from app.models import Models, ProviderError
from app.parsing import make_chunks, is_heading, parse_pages
from app.store import Store
from scripts.eval_support import retrieval_metrics, resolve_cases, snapshot


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, llm_mode='demo', embedding_backend='hash',
                        rerank_backend='overlap', access_token='', chunk_size=100, chunk_overlap=20)
    with TestClient(create_app(settings)) as c:
        yield c


def add(client, name, text):
    r = client.post('/api/papers', files={'file': (name, text.encode(), 'text/plain')})
    job = client.get('/api/jobs/'+r.json()['job_id']).json()
    assert job['status'] == 'done', job
    return job['paper_id']


def test_structure_offsets_stable_ids_and_references(client):
    text = '# Introduction\nWe propose a graph model.\n\n# Method\nOur method aligns domains.\n\n# References\nGraph alignment. Author 2020.'
    pid = add(client, 'Paper.md', text)
    lib = client.app.state.library
    before = lib.store.chunks([pid])
    assert {c['metadata']['section_path'] for c in before} == {'Introduction', 'Method', 'References'}
    assert before[-1]['metadata']['content_type'] == 'reference'
    for c in before:
        m = c['metadata']
        assert m['locator_exact']
        assert text[m['source_start']:m['source_end']] == c['text']
    j = client.post('/api/index/rebuild').json()['job_id']
    assert client.get('/api/jobs/'+j).json()['status'] == 'done'
    assert [c['id'] for c in before] == [c['id'] for c in lib.store.chunks([pid])]


def test_reference_priority_and_explicit_reference_search(client):
    pid = add(client, 'Doc.md', '# Method\nalignment uses learned graph features.\n\n# References\nalignment alignment alignment alignment')
    lib = client.app.state.library
    assert lib.search('alignment', [pid])[0]['metadata']['content_type'] != 'reference'
    assert any(h['metadata']['content_type'] == 'reference' for h in lib.search('references alignment', [pid]))


def test_cache_scope_invalidation_and_capacity(client):
    a = add(client, 'A.md', 'alignment graph method')
    b = add(client, 'B.md', 'alignment node method')
    lib = client.app.state.library
    lib.search('alignment', [a]); n = lib.indexes.builds
    lib.search('alignment', [a]); assert lib.indexes.builds == n
    assert all(h['paper_id'] == b for h in lib.search('alignment', [b]))
    client.delete('/api/papers/'+a)
    assert lib.search('alignment', [a]) == []
    client.post('/api/papers/'+a+'/restore')
    assert lib.search('alignment', [a])
    c = add(client, 'C.md', 'alignment new evidence')
    assert any(h['paper_id'] == c for h in lib.search('alignment'))
    lib.indexes.capacity = 2
    for ids in ([a], [b], [c], [a, b]): lib.search('alignment', ids)
    assert len(lib.indexes.entries) <= 2


def test_context_scope_bounds_and_section(client):
    a = add(client, 'A.md', '# Method\n' + 'alignment graph. ' * 30 + '\n\n# Results\nAccuracy improved.')
    b = add(client, 'B.md', '# Method\nprivate different document')
    lib = client.app.state.library
    chunk = lib.store.chunks([a])[0]
    context = lib.read_section(chunk['id'], [a], max_chars=40)
    assert context['truncated'] and context['characters'] == 40
    assert all(c['paper_id'] == a for c in context['chunks'])
    assert client.get(f'/api/papers/{a}/chunks/{chunk["id"]}/context?section=true').status_code == 200
    assert client.get(f'/api/papers/{b}/chunks/{chunk["id"]}/context').status_code == 400
    client.delete('/api/papers/'+a)
    with pytest.raises(ValueError): lib.read_neighbors(chunk['id'], [a])


def test_failed_rebuild_preserves_metadata_and_cache(client, monkeypatch):
    a = add(client, 'A.md', '# Method\ngraph alignment')
    lib = client.app.state.library
    lib.search('alignment', [a]); before = lib.store.chunks([a]); rev = lib.store.revision()
    def fail(*args, **kwargs): raise ProviderError('failed')
    monkeypatch.setattr(lib.models, 'embeddings', fail)
    job = client.post('/api/index/rebuild').json()['job_id']
    assert client.get('/api/jobs/'+job).json()['status'] == 'failed'
    assert lib.store.chunks([a]) == before and lib.store.revision() == rev


def test_old_database_additive_migration(tmp_path):
    db = sqlite3.connect(tmp_path/'library.sqlite3')
    db.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY,paper_id TEXT,page INTEGER,text TEXT,vector BLOB,signature TEXT)')
    db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?)', ('old', 'p', 1, 'original', np.ones(3,dtype='float32').tobytes(), 'old'))
    db.commit(); db.close()
    store = Store(tmp_path)
    with store.db() as db:
        assert db.execute('SELECT text,metadata FROM chunks').fetchone()['text'] == 'original'
    Store(tmp_path)  # Repeat migration is idempotent.


def test_raw_table_and_cross_page_section():
    chunks = make_chunks(['# Method\nOur method.', 'Continuation.\n\nTable 1: Accuracy\nA 90\nB 80'], 'p', 'v', lambda t:[t.strip()])
    assert chunks[0]['metadata']['section_id'] == chunks[1]['metadata']['section_id']
    assert chunks[-1]['metadata']['content_type'] == 'table_raw'
    assert chunks[-1]['page'] == 2


def test_eval_contracts(client, tmp_path):
    a = add(client, 'A.md', 'evidence gold')
    hits = client.app.state.library.search('evidence', [a])
    assert retrieval_metrics(hits, [{'title':'A','page':1,'text':'gold'}])['recall_at_k'] == 1
    assert retrieval_metrics(hits, [{'title':'A','page':1,'text':'absent'}])['recall_at_k'] == 0
    assert retrieval_metrics(hits, [])['recall_at_k'] is None
    cases = list(resolve_cases(client.app.state.library.store, [{'question':'test','paper_titles':['A'],'mode':'compare'}]))
    assert cases[0]['paper_ids'] == [a]
    path = tmp_path/'cases.json'; path.write_text('[]')
    data = json.dumps(snapshot(Settings(), path))
    assert 'api_key' not in data and 'access_token' not in data


def test_heading_does_not_capture_years_or_pseudocode():
    assert not is_heading('2024. GraphControl: Adding Conditional Control')
    assert not is_heading('6 end')
    assert not is_heading('# Way             5-way          3-way')
    assert is_heading('3.2 DOMAIN-CONDITIONED ALIGNMENT')
    assert is_heading('A EXPERIMENT DETAILS')


def test_standalone_heading_is_not_evidence():
    chunks = make_chunks(['# Abstract\n\nWe propose graph alignment.\n\n# Method\n\nLearn a shared space.'],
                         'paper', 'version', lambda t: [t.strip()])
    assert [c['text'] for c in chunks] == ['We propose graph alignment.', 'Learn a shared space.']
    assert [c['metadata']['section_path'] for c in chunks] == ['Abstract', 'Method']


def test_reranker_uses_section_without_mutating_source(tmp_path):
    models = Models(Settings(data_dir=tmp_path, rerank_backend='overlap'))
    h = {'id':'a','text':'We propose an alignment.','title':'Paper','score':1,
         'metadata':{'section_path':'Method'}}
    results = models.rerank('Method', [h])
    assert results[0]['rerank_score'] > 0
    assert results[0]['text'] == h['text'] and h['text'] == 'We propose an alignment.'


@pytest.mark.parametrize('first,expected', [('Abstract          Keywords', 'stream'), ('ABSTRACT\n          body', 'layout')])
def test_column_fallback_does_not_cross_newlines(monkeypatch, tmp_path, first, expected):
    class Page:
        def extract_text(self, **kwargs):
            return first if kwargs else 'stream'
    class Reader:
        is_encrypted = False
        pages = [Page()]
        metadata = {}
    monkeypatch.setattr('app.parsing.PdfReader', lambda path: Reader())
    pages, _ = parse_pages(tmp_path/'paper.pdf', 'paper.pdf')
    assert pages == ['stream' if expected == 'stream' else first]


def test_context_expansion_preserves_seeds_and_provenance(client):
    pid = add(client, 'A.md', '# Method\n' + 'Graph alignment. '*40)
    lib = client.app.state.library
    seeds = lib.search('alignment', [pid], top_k=1)
    expanded = lib.expand_evidence(seeds)
    assert expanded[0]['id'] == seeds[0]['id']
    assert len({h['id'] for h in expanded}) == len(expanded)
    assert sum(len(h['text']) for h in expanded) <= 18000
    assert all(h['paper_id'] == pid and h['page'] == 1 for h in expanded)


def test_empty_rebuild_clears_archived_and_legacy_index(client):
    store = client.app.state.library.store
    job = client.post('/api/index/rebuild').json()['job_id']
    assert client.get('/api/jobs/'+job).json()['status'] == 'done'
    assert store.chunks() == []


def test_local_embedding_refuses_silent_document_truncation(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, embedding_backend='local')
    models = Models(settings)
    class Encoder:
        def tokenizer(self, inputs, **kwargs):
            return {'input_ids': [[1] * (settings.local_max_length+1) for _ in inputs]}
        def encode(self, *args, **kwargs):
            raise AssertionError('overlong document must not reach encoder')
    models._embed = Encoder()
    monkeypatch.setattr(models, '_load_embedding', lambda: None)
    with pytest.raises(ProviderError, match='标题/章节超过'):
        models.embeddings(['overlong input'])
