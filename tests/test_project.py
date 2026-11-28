import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from app.agent import validate_citations
from app.config import Settings
from app.main import create_app
from app.models import Models, ProviderError


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, llm_mode='demo', embedding_backend='hash',
                        rerank_backend='overlap', access_token='')
    with TestClient(create_app(settings)) as client:
        yield client


def add(client, name, text):
    result = client.post('/api/papers', files={'file': (name, text.encode('utf-8'), 'text/plain')})
    assert result.status_code == 202
    job = client.get('/api/jobs/' + result.json()['job_id']).json()
    assert job['status'] == 'done', job
    return job['paper_id']


def test_full_flow_and_restart(client, tmp_path):
    paper_id = add(client, 'RAG.md', '检索增强生成使用外部知识。向量检索通过 Embedding 提取候选证据。')
    response = client.post('/api/chat', json={'question': '检索增强生成使用什么知识？', 'mode': 'qa', 'paper_ids': [paper_id]})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer['llm_mode'] == 'demo' and '演示模式' in answer['answer']
    assert answer['citations'][0]['paper_id'] == paper_id
    assert answer['citations'][0]['page'] == 1
    assert [t['node'] for t in answer['trace']] == ['plan', 'retrieve', 'check', 'generate', 'validate']
    source = client.get(f'/api/papers/{paper_id}/file')
    assert '外部知识' in source.text
    with TestClient(create_app(Settings(data_dir=tmp_path, llm_mode='demo', embedding_backend='hash', rerank_backend='overlap', access_token=''))) as restarted:
        turns = restarted.get('/api/sessions/' + answer['session_id']).json()
        assert turns[0]['response']['answer'] == answer['answer']
        assert restarted.get('/api/health').json()['papers'] == 1


def test_deduplication_and_filter(client):
    a = add(client, 'A.txt', 'RAG 检索增强生成通过外部知识回答问题。')
    duplicate = add(client, 'duplicate.txt', 'RAG 检索增强生成通过外部知识回答问题。')
    b = add(client, 'B.txt', 'BM25 使用关键词进行检索。')
    assert a == duplicate and len(client.get('/api/papers').json()) == 2
    hits = client.post('/api/search', json={'query': '检索', 'paper_ids': [b]}).json()
    assert hits and all(h['paper_id'] == b for h in hits)
    assert client.post('/api/search', json={'query': '检索', 'paper_ids': ['missing']}).status_code == 400


def test_unknown_question_bounded_retry(client):
    add(client, 'A.md', 'RAG 通过检索增强生成。')
    result = client.post('/api/chat', json={'question': 'zzzxxyyquantumfoobar', 'mode': 'qa'}).json()
    assert result['status'] == 'insufficient'
    assert result['citations'] == []
    assert len([t for t in result['trace'] if t['node'] == 'retrieve']) == 2


def test_compare_requires_selection_and_balances_sources(client):
    a = add(client, 'A.md', '检索方法使用向量。实验数据尚未提供。局限是成本。')
    b = add(client, 'B.md', '检索方法使用 BM25。实验数据尚未提供。局限是术语匹配。')
    assert client.post('/api/chat', json={'question': '对比方法', 'mode': 'compare'}).status_code == 400
    result = client.post('/api/chat', json={'question': '对比检索方法和局限', 'mode': 'compare', 'paper_ids': [a, b]}).json()
    assert {h['paper_id'] for h in result['citations']} == {a, b}
    assert '演示模式' in result['answer']


def test_follow_up_inherits_selected_papers(client):
    a = add(client, 'A.md', '检索方法使用向量，局限是成本。')
    add(client, 'B.md', 'BM25 关键词检索的局限是同义词匹配。')
    first = client.post('/api/chat', json={'question': '检索方法是什么', 'mode': 'qa', 'paper_ids': [a]}).json()
    second = client.post('/api/chat', json={'question': '它的局限呢？', 'mode': 'qa', 'session_id': first['session_id']}).json()
    assert second['paper_ids'] == [a]
    assert all(c['paper_id'] == a for c in second['citations'])


def test_invalid_and_empty_uploads(client):
    assert client.post('/api/papers', files={'file': ('bad.exe', b'bad')}).status_code == 400
    assert client.post('/api/papers', files={'file': ('fake.pdf', b'not a pdf')}).status_code == 400
    assert client.post('/api/papers', files={'file': ('empty.txt', b'')}).status_code == 400
    job_id = client.post('/api/papers', files={'file': ('blank.md', b'   ')}).json()['job_id']
    assert client.get('/api/jobs/' + job_id).json()['status'] == 'failed'
    assert client.post('/api/chat', json={'question': '   '}).status_code == 400


def test_pdf_pages_preserved(client):
    writer = PdfWriter()
    for text in ['First page: retrieval external evidence', 'Second page: BM25 keyword ranking']:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        content = DecodedStreamObject()
        content.set_data(f'BT /F1 12 Tf 50 700 Td ({text}) Tj ET'.encode())
        page[NameObject('/Contents')] = writer._add_object(content)
    stream = io.BytesIO(); writer.write(stream)
    result = client.post('/api/papers', files={'file': ('paper.pdf', stream.getvalue(), 'application/pdf')})
    job = client.get('/api/jobs/' + result.json()['job_id']).json()
    assert job['status'] == 'done', job
    hits = client.post('/api/search', json={'query': 'BM25', 'mode': 'bm25'}).json()
    assert hits[0]['page'] == 2
    assert client.get(f"/api/papers/{job['paper_id']}/file").headers['content-type'] == 'application/pdf'


def test_access_control(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, access_token='secret'))) as protected:
        assert protected.get('/api/papers').status_code == 401
        assert protected.post('/api/chat', json={'question': 'hi'}).status_code == 401
        assert protected.get('/api/health', headers={'Authorization': 'Bearer secret'}).status_code == 200
        assert protected.get('/docs').status_code == 404


def test_citation_ids():
    answer, refs, warnings = validate_citations('一个结论[1]。错误引用[99]。', [{'id': 'a', 'text': 'evidence'}])
    assert '[99]' not in answer and '[引用无效]' in answer
    assert refs[0]['label'] == 1 and warnings


def test_model_switch_requires_rebuild(client):
    add(client, 'A.md', '向量检索使用 Embedding。')
    library = client.app.state.library
    original = library.s.embedding_signature
    library.s.embedding_backend = 'api'
    library.s.embedding_model = 'new-model'
    assert client.get('/api/health').json()['needs_rebuild']
    assert client.post('/api/search', json={'query': '向量'}).status_code == 400
    library.s.embedding_backend = 'hash'
    job = client.post('/api/index/rebuild').json()
    assert client.get('/api/jobs/' + job['job_id']).json()['status'] == 'done'
    assert library.s.embedding_signature == original


def test_rebuild_failure_preserves_vectors(client, monkeypatch):
    add(client, 'A.md', '检索证据保持一致。')
    library = client.app.state.library
    before = library.store.chunks()[0]['vector']
    def fail(texts):
        raise ProviderError('测试失败')
    monkeypatch.setattr(library.models, 'embeddings', fail)
    job = client.post('/api/index/rebuild').json()
    assert client.get('/api/jobs/' + job['job_id']).json()['status'] == 'failed'
    assert library.store.chunks()[0]['vector'] == before


def test_api_generation_mock_and_no_citation_fallback(client, monkeypatch):
    add(client, 'A.md', 'RAG 使用外部知识。')
    agent = client.app.state.agent
    agent.s.llm_mode = 'api'
    monkeypatch.setattr(agent.models, 'chat', lambda messages, json_mode=False: 'RAG 使用外部知识[1]。')
    result = client.post('/api/chat', json={'question': 'RAG 使用什么', 'mode': 'qa'}).json()
    assert result['status'] == 'ready' and len(result['citations']) == 1
    monkeypatch.setattr(agent.models, 'chat', lambda messages, json_mode=False: '没有引用的结论。')
    result = client.post('/api/chat', json={'question': 'RAG 使用什么', 'mode': 'qa'}).json()
    assert result['status'] == 'unverified' and result['warnings']


def test_embedding_api_ordering_and_rerank(monkeypatch, tmp_path):
    models = Models(Settings(data_dir=tmp_path, embedding_backend='api', rerank_backend='api'))
    def post(base, path, key, payload):
        if path == 'embeddings':
            return {'data': [{'index': 1, 'embedding': [0, 2]}, {'index': 0, 'embedding': [3, 0]}]}
        return {'results': [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.1}]}
    monkeypatch.setattr(models, 'post', post)
    np.testing.assert_allclose(models.embeddings(['a', 'b']), [[1, 0], [0, 1]])
    hits = models.rerank('q', [{'text': 'a', 'score': 1}, {'text': 'b', 'score': 1}])
    assert hits[0]['text'] == 'b'


def test_failed_job_is_marked_on_restart(client, tmp_path):
    store = client.app.state.store
    job_id = store.new_job()
    store.update_job(job_id, 'running', 'test')
    with TestClient(create_app(Settings(data_dir=tmp_path, access_token=''))) as restarted:
        assert restarted.get('/api/jobs/' + job_id).json()['status'] == 'failed'


def test_auto_planner_fallback(client, monkeypatch):
    add(client, 'A.md', 'RAG 使用外部知识。')
    agent = client.app.state.agent
    agent.s.llm_mode = 'api'
    def mock(messages, json_mode=False):
        if json_mode: raise ProviderError('JSON mode not supported')
        return 'RAG 使用外部知识[1]。'
    monkeypatch.setattr(agent.models, 'chat', mock)
    result = client.post('/api/chat', json={'question': 'RAG 是什么'}).json()
    assert result['mode'] == 'qa' and result['warnings']


def test_deepseek_cost_controls_and_usage(monkeypatch, tmp_path):
    settings = Settings(data_dir=tmp_path, llm_api_key='test-key', llm_model='deepseek-flash',
                        llm_max_tokens=1024, llm_thinking='disabled')
    models = Models(settings)
    payloads = []
    def post(base, path, key, payload):
        payloads.append(payload)
        return {'choices': [{'message': {'content': '{"task":"qa"}'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}
    monkeypatch.setattr(models, 'post', post)
    marker = models.calls.set([])
    try:
        models.chat([{'role': 'user', 'content': 'JSON'}], json_mode=True)
        assert payloads[0]['max_tokens'] == 384
        assert payloads[0]['thinking'] == {'type': 'disabled'}
        assert models.calls.get()[0]['total_tokens'] == 15
    finally:
        models.calls.reset(marker)


@pytest.mark.parametrize('second_finish', ['stop', 'length'])
def test_truncated_answer_retries_once(monkeypatch, tmp_path, second_finish):
    models = Models(Settings(data_dir=tmp_path, llm_api_key='test-key', llm_model='test',
                             llm_max_tokens=4096))
    messages = [{'role': 'system', 'content': '必须标注引用。'},
                {'role': 'user', 'content': '对比这几篇文献'}]
    payloads = []
    def post(base, path, key, payload):
        payloads.append(dict(payload))
        return {'choices': [{'finish_reason': 'length' if len(payloads) == 1 else second_finish,
                             'message': {'content': '被截断的回答' if len(payloads) == 1 else '完整对比[1]。'}}],
                'usage': {'total_tokens': 20}}
    monkeypatch.setattr(models, 'post', post)
    marker = models.calls.set([])
    try:
        if second_finish == 'length':
            with pytest.raises(ProviderError, match='仍达到长度上限'):
                models.chat(messages)
        else:
            assert models.chat(messages) == '完整对比[1]。'
        assert len(payloads) == 2
        assert all(p['max_tokens'] == 4096 for p in payloads)
        assert payloads[1]['messages'][:-1] == messages
        assert '引用规则' in payloads[1]['messages'][-1]['content']
        assert len(messages) == 2  # Retry must not mutate caller history.
        assert len(models.calls.get()) == 2
    finally:
        models.calls.reset(marker)


def test_truncated_route_does_not_retry(monkeypatch, tmp_path):
    models = Models(Settings(data_dir=tmp_path, llm_api_key='test-key', llm_model='test'))
    payloads = []
    def post(base, path, key, payload):
        payloads.append(payload)
        return {'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]}
    monkeypatch.setattr(models, 'post', post)
    with pytest.raises(ProviderError, match='任务路由输出达到长度上限'):
        models.chat([{'role': 'user', 'content': '路由'}], json_mode=True)
    assert len(payloads) == 1 and payloads[0]['max_tokens'] == 384


def test_archive_excludes_search_and_preserves_history(client):
    paper_id = add(client, 'A.md', 'RAG 使用外部知识。')
    first = client.post('/api/chat', json={'question': 'RAG 使用什么', 'mode': 'qa'}).json()
    assert client.delete(f'/api/papers/{paper_id}').status_code == 200
    assert client.get('/api/papers').json() == []
    assert client.get('/api/health').json()['chunks'] == 0
    assert client.post('/api/search', json={'query': 'RAG'}).json() == []
    assert client.post('/api/search', json={'query': 'RAG', 'paper_ids': [paper_id]}).status_code == 400
    assert client.get('/api/papers?archived=true').json()[0]['id'] == paper_id
    assert client.get(f'/api/papers/{paper_id}/file').status_code == 200
    assert client.get('/api/sessions/' + first['session_id']).json()[0]['response']['citations']
    assert client.post(f'/api/papers/{paper_id}/restore').status_code == 200
    assert client.post('/api/search', json={'query': 'RAG'}).json()[0]['paper_id'] == paper_id
    assert client.delete('/api/papers/missing').status_code == 404
    assert client.post('/api/papers/missing/restore').status_code == 404


def test_reupload_restores_without_duplicate(client):
    paper_id = add(client, 'A.md', 'BM25 使用关键词检索。')
    client.delete(f'/api/papers/{paper_id}')
    restored = add(client, 'A.md', 'BM25 使用关键词检索。')
    assert restored == paper_id
    assert len(client.get('/api/papers').json()) == 1
    assert client.get('/api/papers?archived=true').json() == []


def test_chinese_limitations_retrieves_english_future_work(client):
    paper_id = add(client, 'MF-GIA.md', 'Future Directions. Future work includes interpretable domain descriptions and automated domain discovery.')
    result = client.post('/api/chat', json={'question': '这篇文章的局限在哪', 'mode': 'qa', 'paper_ids': [paper_id]}).json()
    assert result['status'] == 'ready'
    assert 'Future Directions' in result['citations'][0]['text']


def test_limitations_checks_topic_not_just_hit_count(client, monkeypatch):
    paper_id = add(client, 'Paper.md', 'Table 1. Experimental results. Accuracy 90.2.')
    library = client.app.state.library
    original = library.search
    def wrong_candidates(*args, **kwargs):
        return [{'id': 'table', 'paper_id': paper_id, 'title': 'Paper', 'page': 1,
                 'text': 'Table 1. Experimental results. Accuracy 90.2.', 'score': 1}]
    monkeypatch.setattr(library, 'search', wrong_candidates)
    result = client.post('/api/chat', json={'question': '这篇文章的局限在哪', 'mode': 'qa', 'paper_ids': [paper_id]}).json()
    assert result['status'] == 'insufficient'
    assert len([t for t in result['trace'] if t['node'] == 'retrieve']) == 2


def test_chinese_overview_retrieves_english_proposed_method(client):
    paper_id = add(client, 'Research.md', 'ABSTRACT. In this work we propose a framework for cross-domain graph learning. Our method aligns features and labels.')
    result = client.post('/api/chat', json={'question': '这篇论文解决什么问题？采用什么方法？', 'mode': 'qa', 'paper_ids': [paper_id]}).json()
    assert result['status'] == 'ready'
    assert 'we propose' in result['citations'][0]['text']
