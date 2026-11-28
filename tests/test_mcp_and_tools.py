"""Tests for MCP JSON-RPC 2.0 Server, Native Parallel Function Calling, and Verifier Routing."""
import json
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.mcp_server import MCPServer


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        llm_mode='demo',
        embedding_backend='hash',
        rerank_backend='overlap',
        access_token='',
        worker_enabled=False,
    )
    with TestClient(create_app(settings)) as c:
        yield c


def add_paper(c, name, text):
    r = c.post('/api/papers', files={'file': (name, text.encode('utf-8'), 'text/markdown')})
    assert r.status_code == 202
    job = c.get('/api/jobs/' + r.json()['job_id']).json()
    assert job['status'] == 'done', job
    return job['paper_id']


def test_mcp_http_lifecycle_and_tools(client, monkeypatch):
    pid = add_paper(
        client,
        'SAMGPT.md',
        '# Abstract\nWe propose SAMGPT for cross-domain graphs.\n\n'
        '# Method\nOur dual prompts align structure tokens.\n\n'
        '# Results\nTable 2: One-shot accuracy reaches 91.4%.\n',
    )

    # 1. MCP initialize
    init_resp = client.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}})
    assert init_resp.status_code == 200
    init_data = init_resp.json()
    assert init_data['result']['serverInfo']['name'] == 'papertrail-mcp'
    assert 'tools' in init_data['result']['capabilities']

    # 2. MCP notification (no id -> 202 Accepted)
    notif_resp = client.post('/mcp', json={'jsonrpc': '2.0', 'method': 'notifications/initialized'})
    assert notif_resp.status_code == 202

    # 3. MCP tools/list
    list_resp = client.post('/mcp', json={'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
    tool_names = {t['name'] for t in list_resp.json()['result']['tools']}
    assert {'list_library_papers', 'get_paper_outline', 'search_passages', 'read_section', 'read_table', 'search_arxiv'} <= tool_names

    # 4. MCP tools/call: list_library_papers & get_paper_outline
    papers_call = client.post('/mcp', json={
        'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
        'params': {'name': 'list_library_papers', 'arguments': {}},
    }).json()['result']
    assert not papers_call['isError']
    papers_list = json.loads(papers_call['content'][0]['text'])
    assert len(papers_list) == 1 and papers_list[0]['paper_id'] == pid

    outline_call = client.post('/mcp', json={
        'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
        'params': {'name': 'get_paper_outline', 'arguments': {'paper_id': pid}},
    }).json()['result']
    assert not outline_call['isError']
    outline = json.loads(outline_call['content'][0]['text'])
    assert {s['section_path'] for s in outline} == {'Abstract', 'Method', 'Results'}
    results_sec = next(s for s in outline if s['section_path'] == 'Results')
    assert results_sec['has_table'] is True

    # 5. MCP tools/call: bilingual search_passages & read_table
    search_call = client.post('/mcp', json={
        'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call',
        'params': {
            'name': 'search_passages',
            'arguments': {'paper_id': pid, 'query': '跨域提示方法', 'english_keywords': 'dual prompts structure tokens'},
        },
    }).json()['result']
    hits = json.loads(search_call['content'][0]['text'])
    assert hits and 'dual prompts' in hits[0]['text']

    table_call = client.post('/mcp', json={
        'jsonrpc': '2.0', 'id': 6, 'method': 'tools/call',
        'params': {'name': 'read_table', 'arguments': {'paper_id': pid, 'chunk_id': results_sec['anchor_chunk_id']}},
    }).json()['result']
    tables = json.loads(table_call['content'][0]['text'])
    assert tables and '91.4%' in tables[0]['text']

    # 6. MCP tools/call: mocked search_arxiv
    monkeypatch.setattr(
        'app.mcp_server.search_arxiv_api',
        lambda q, max_results=5: [{'id': 'arxiv:2501.00001', 'arxiv_id': '2501.00001', 'title': 'Graph Foundation Survey',
                                   'authors': ['Alice'], 'published': '2025-01-01', 'summary': 'A survey.', 'pdf_url': '', 'source': 'arxiv_external'}],
    )
    arxiv_call = client.post('/mcp', json={
        'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call',
        'params': {'name': 'search_arxiv', 'arguments': {'query': 'graph foundation model'}},
    }).json()['result']
    assert not arxiv_call['isError']
    assert json.loads(arxiv_call['content'][0]['text'])[0]['arxiv_id'] == '2501.00001'


def test_mcp_endpoint_respects_auth(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, worker_enabled=False, access_token='top-secret'))) as c:
        assert c.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'}).status_code == 401
        ok = c.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'},
                    headers={'Authorization': 'Bearer top-secret'})
        assert ok.status_code == 200 and ok.json()['result'] == {}


def test_native_parallel_function_calling_and_local_verifier_routing(tmp_path, monkeypatch):
    settings = Settings(
        data_dir=tmp_path,
        llm_mode='api',
        llm_base_url='https://cloud-llm.example/v1',
        llm_api_key='cloud-key',
        llm_model='deepseek-chat',
        verifier_base_url='http://127.0.0.1:8001/v1',
        verifier_model='qwen2.5-7b-grounded-dpo',
        embedding_backend='hash',
        rerank_backend='overlap',
        worker_enabled=False,
    )
    with TestClient(create_app(settings)) as c:
        p1 = add_paper(c, 'PaperA.md', '# Method\nPaperA proposes hierarchical graph prompts.\n\n# Results\nAccuracy is 88.5%.')
        p2 = add_paper(c, 'PaperB.md', '# Method\nPaperB proposes spectral alignment.\n\n# Results\nAccuracy is 84.0%.')

        worker = c.app.state.worker
        calls_log = []
        tool_round = {'count': 0}

        def fake_post(base, path, key, payload):
            calls_log.append((base, payload.get('model'), bool(payload.get('tools'))))
            # Native Function Calling turns
            if payload.get('tools'):
                tool_round['count'] += 1
                if tool_round['count'] == 1:
                    # Emit TWO parallel tool_calls in a single LLM turn!
                    return {
                        'choices': [{
                            'finish_reason': 'tool_calls',
                            'message': {
                                'content': '',
                                'tool_calls': [
                                    {
                                        'id': 'call_p1',
                                        'type': 'function',
                                        'function': {
                                            'name': 'search_passages',
                                            'arguments': json.dumps({
                                                'paper_id': p1,
                                                'query': '方法与准确率',
                                                'english_keywords': 'hierarchical graph prompts accuracy',
                                            }),
                                        },
                                    },
                                    {
                                        'id': 'call_p2',
                                        'type': 'function',
                                        'function': {
                                            'name': 'search_passages',
                                            'arguments': json.dumps({
                                                'paper_id': p2,
                                                'query': '方法与准确率',
                                                'english_keywords': 'spectral alignment accuracy',
                                            }),
                                        },
                                    },
                                ],
                            },
                        }],
                        'usage': {'prompt_tokens': 120, 'completion_tokens': 40, 'total_tokens': 160, 'prompt_cache_hit_tokens': 96},
                    }
                return {
                    'choices': [{
                        'finish_reason': 'tool_calls',
                        'message': {
                            'content': '',
                            'tool_calls': [{
                                'id': 'call_done',
                                'type': 'function',
                                'function': {'name': 'finish_collection', 'arguments': '{"summary_note": "both papers covered"}'},
                            }],
                        },
                    }],
                    'usage': {'prompt_tokens': 180, 'completion_tokens': 20, 'total_tokens': 200, 'prompt_cache_hit_tokens': 140},
                }

            schema_prompt = payload['messages'][0]['content']
            if '"title": "PlanOutput"' in schema_prompt:
                val = {'goal': 'compare methods', 'aspects': ['method'], 'assumptions': []}
            elif '"title": "ReportDraft"' in schema_prompt:
                pkt = json.loads(payload['messages'][-1]['content'])
                eids = [e['id'] for e in pkt['evidence'][:2]]
                val = {
                    'title': 'Parallel Tool-Calling Report',
                    'summary': 'Compared PaperA and PaperB.',
                    'claims': [{
                        'aspect': 'method',
                        'statement': 'PaperA uses hierarchical graph prompts while PaperB uses spectral alignment.',
                        'evidence_ids': eids,
                        'kind': 'fact',
                    }],
                    'open_questions': [],
                    'next_steps': [],
                }
            elif '"title": "VerificationOutput"' in schema_prompt:
                val = {'verdicts': [{'claim_id': 'claim-001', 'status': 'supported', 'reason': 'Verified by local DPO judge.'}]}
            else:
                raise AssertionError(f'Unexpected prompt: {schema_prompt}')
            return {
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(val)}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150},
            }

        monkeypatch.setattr(worker.models, 'post', fake_post)
        res = c.post('/api/research', json={
            'question': '对比两篇论文的核心方法',
            'mode': 'compare',
            'paper_ids': [p1, p2],
            'budget': {'max_tools': 8, 'max_model_calls': 8, 'max_seconds': 60},
        })
        assert res.status_code == 202
        run_id = res.json()['run_id']
        assert worker.process_one(run_id)
        final = c.get(f'/api/runs/{run_id}').json()['result']

        assert final['pipeline_version'] == 'research-v2-mcp'
        assert final['budget_usage']['tool_calls'] == 2
        assert final['claims'][0]['status'] == 'supported'
        # Verify cloud LLM handled planning/tools/compose while local 3090 DPO model handled verification!
        assert ('https://cloud-llm.example/v1', 'deepseek-chat', True) in calls_log
        assert ('http://127.0.0.1:8001/v1', 'qwen2.5-7b-grounded-dpo', False) in calls_log
