import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import BudgetExceeded, TaskCancelled
from app.research import ResearchAgent
from app.run_store import LostLease, Runs
from app.schemas import VerificationOutput, Verdict
from app.tools import ResearchTools
from app.verification import verify_claims


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, llm_mode='demo', embedding_backend='hash',
                        rerank_backend='overlap', access_token='', worker_enabled=False)
    with TestClient(create_app(settings)) as c:
        yield c


def add(c, name, text=None):
    text = text or '# Abstract\nWe propose graph alignment.\n\n# Method\nOur method uses domain prompts.\n\n# Results\nAccuracy is 90%.\n\n# Limitations\nFuture work studies larger domains.'
    job = c.post('/api/papers',files={'file':(name+'.md',text.encode(),'text/markdown')}).json()['job_id']
    status = c.get('/api/jobs/'+job).json()
    assert status['status']=='done', status
    return status['paper_id']


def submit(c, ids, **extra):
    value = dict(question='比较方法并给出调研报告',mode='compare',paper_ids=ids,
                 budget={'max_tools':6,'max_model_calls':0,'max_seconds':60})
    value.update(extra)
    response = c.post('/api/research',json=value)
    assert response.status_code==202,response.text
    return response.json()


def finish(c, task):
    assert c.app.state.worker.process_one(task['run_id'])
    result = c.get('/api/runs/'+task['run_id']).json()
    assert result['status']=='done',result
    return result


def docs(c):
    return [add(c,'A'),add(c,'B','# Abstract\nWe propose a graph model.\n\n# Method\nOur method aligns node features.\n\n# Results\nAccuracy is 80%.')]


def test_durable_report_flow_export_events_and_session(client):
    ids = docs(client); task = submit(client,ids)
    assert client.get('/api/runs/'+task['run_id']).json()['status']=='queued'
    run = finish(client,task)
    result = run['result']
    assert result['report_id']==task['run_id'] and result['claims']
    assert result['budget_usage']['model_calls']==0
    assert result['budget_usage']['tool_calls']<=6
    assert {h['paper_id'] for h in result['citations']}==set(ids)
    assert run['events'] and client.get('/api/runs/'+task['run_id']+'/events?after=2').json()[0]['seq']==3
    assert all(c['status']=='supported' for c in result['claims']) # exact quotes only
    report = client.get('/api/reports/'+task['run_id']).json()
    assert report['revision']==1 and not report['needs_review']
    export = client.get('/api/reports/'+task['run_id']+'/export')
    assert export.status_code==200 and 'text/markdown' in export.headers['content-type']
    assert '证据来源' in export.text
    turns = client.get('/api/sessions/'+task['session_id']).json()
    assert len(turns)==1 and turns[0]['response']['report_id']==task['run_id']
    assert not client.app.state.worker.process_one(task['run_id'])


def test_idempotency_serial_conflict_and_concurrent(client):
    ids = docs(client)
    request = dict(question='调研方法',paper_ids=ids,idempotency_key='same-request-key',budget={'max_model_calls':0})
    def post():
        r = client.post('/api/research',json=request)
        assert r.status_code==202,r.text
        return r.json()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _:post(),range(3)))
    assert len({r['run_id'] for r in results})==1
    assert len({r['session_id'] for r in results})==1
    assert client.post('/api/research',json=dict(request,question='different')).status_code==409


def test_plan_tools_cover_all_papers_before_repairs(client):
    ids = docs(client)
    result = finish(client,submit(client,ids))['result']
    actions = [e for e in result['trace'] if e['node']=='tool']
    assert {a['parameters']['paper_id'] for a in actions[:2]}==set(ids)
    assert all(a['tool'] in ResearchTools.names for a in actions)
    assert result['coverage'] and result['stop_reason']=='tool_budget'


def test_tool_scope_is_enforced(client):
    a,b = docs(client)
    tools = ResearchTools(client.app.state.library,[a])
    for args in [dict(name='search_passages',paper_id=b,query='method'),
                 dict(name='shell',paper_id=a,query='anything')]:
        with pytest.raises(ValueError):tools.call(args)
    chunk = client.app.state.library.store.chunks([b])[0]
    with pytest.raises(ValueError):tools.call(dict(name='read_section',paper_id=a,chunk_id=chunk['id']))


def test_checkpoint_resume_does_not_repeat_completed_tool(client, monkeypatch):
    ids = docs(client); worker=client.app.state.worker
    engine=ResearchAgent(worker.library,worker.models,worker.s)
    saved={}; calls=[]; original=worker.library.search
    def search(*args,**kwargs):calls.append(args);return original(*args,**kwargs)
    monkeypatch.setattr(worker.library,'search',search)
    class Crash(RuntimeError):pass
    def checkpoint(s):
        saved.clear();saved.update(copy.deepcopy(s))
        if s['phase']=='assess' and s['tool_calls']==1:raise Crash()
    with pytest.raises(Crash):engine.run('调研方法',paper_ids=ids,budget={'max_tools':2,'max_model_calls':0},on_checkpoint=checkpoint)
    assert saved['phase']=='assess' and len(calls)==1
    result=engine.run('调研方法',paper_ids=ids,budget={'max_tools':2,'max_model_calls':0},checkpoint=saved)
    assert len(calls)==2 and result['budget_usage']['tool_calls']==2


def test_leases_reclaim_and_reject_old_owner(client):
    runs=client.app.state.worker.runs
    identity=runs.submit('research',{'question':'test'})
    first=runs.claim(identity);assert first
    assert runs.claim(identity) is None
    runs.checkpoint(identity,first['owner'],{'phase':'compose','trace':[{'node':'test','message':'saved'}]})
    with runs.store.db() as db:db.execute('UPDATE runs SET lease_until=? WHERE id=?',(time.time()-1,identity))
    second=runs.claim(identity)
    assert second['attempts']==2 and second['checkpoint']['phase']=='compose'
    with pytest.raises(LostLease):runs.checkpoint(identity,first['owner'],{})
    assert len(runs.events(identity))==1


def test_queued_cancellation_retry_and_running_cancel(client,monkeypatch):
    ids=docs(client);worker=client.app.state.worker
    task=submit(client,ids)
    assert client.post('/api/runs/'+task['run_id']+'/cancel').status_code==200
    assert worker.process_one(task['run_id']) is False
    assert client.get('/api/runs/'+task['run_id']).json()['status']=='cancelled'
    assert client.post('/api/runs/'+task['run_id']+'/retry').status_code==200
    original=worker.library.search
    def cancel_search(*args,**kwargs):
        worker.runs.cancel(task['run_id']);return original(*args,**kwargs)
    monkeypatch.setattr(worker.library,'search',cancel_search)
    assert worker.process_one(task['run_id'])
    assert worker.runs.get(task['run_id'])['status']=='cancelled'
    assert client.get('/api/reports/'+task['run_id']).status_code==404


def test_exhausted_lease_retries_stop(client):
    runs=client.app.state.worker.runs;identity=runs.submit('research',{'question':'test'})
    for attempt in range(3):
        run=runs.claim(identity);assert run['attempts']==attempt+1
        with runs.store.db() as db:db.execute('UPDATE runs SET lease_until=0 WHERE id=?',(identity,))
    assert runs.claim(identity) is None and runs.get(identity)['status']=='failed'


def test_runtime_error_resumes_from_checkpoint(client,monkeypatch):
    ids=docs(client);worker=client.app.state.worker;task=submit(client,ids)
    original=worker.library.search;calls=[]
    def flaky(*args,**kwargs):
        calls.append(True)
        if len(calls)==1:raise RuntimeError('temporary failure')
        return original(*args,**kwargs)
    monkeypatch.setattr(worker.library,'search',flaky)
    worker.process_one(task['run_id']);run=worker.runs.get(task['run_id'])
    assert run['status']=='queued' and run['checkpoint']['phase']=='execute'
    with worker.store.db() as db:db.execute('UPDATE runs SET available_at=0 WHERE id=?',(task['run_id'],))
    result=finish(client,task)
    assert result['attempts']==2


def test_edited_report_revision_and_reverification(client):
    ids=docs(client);task=submit(client,ids);finish(client,task)
    path='/api/reports/'+task['run_id']; report=client.get(path).json();claim=report['content']['claims'][0]
    payload=dict(revision=report['revision'],claim_id=claim['id'],statement='Edited factual conclusion.')
    changed=client.patch(path,json=payload)
    assert changed.status_code==200
    assert changed.json()['content']['claims'][0]['status']=='unverified'
    assert client.patch(path,json=payload).status_code==409
    refresh=client.post(path+'/reverify').json();new=finish(client,refresh)
    assert new['result']['claims'][0]['statement']=='Edited factual conclusion.'
    assert new['result']['claims'][0]['status']=='unverified' # demo cannot verify a new factual assertion
    assert client.get('/api/reports/'+refresh['run_id']).json()['parent_id']==task['run_id']


def test_new_version_invalidates_dependencies_but_preserves_history(client):
    ids=docs(client);task=submit(client,ids);finish(client,task)
    old=client.get('/api/reports/'+task['run_id']).json()['content']
    version=client.post('/api/papers/'+ids[0]+'/versions',files={'file':('A-v2.md',b'# Method\nWe propose a revised graph method.','text/markdown')})
    assert version.status_code==202,version.text
    job=client.get('/api/jobs/'+version.json()['job_id']).json()
    assert job['status']=='done',job
    new_id=job['paper_id']; assert new_id!=ids[0]
    versions=client.get('/api/papers/'+new_id+'/versions').json()
    assert [v['version_number'] for v in versions]==[2,1]
    assert versions[0]['is_current']==1 and versions[1]['is_current']==0
    report=client.get('/api/reports/'+task['run_id']).json()
    assert report['needs_review'] and report['content']==old
    assert any(s['status']=='superseded' for s in report['sources'])
    assert client.get('/api/papers/'+ids[0]+'/file').status_code==200
    assert client.post('/api/search',json={'query':'method','paper_ids':[ids[0]]}).status_code==400
    assert client.post('/api/reports/'+task['run_id']+'/reverify').status_code==409
    newer=client.post('/api/reports/'+task['run_id']+'/refresh').json()
    assert new_id in client.app.state.worker.runs.get(newer['run_id'])['payload']['paper_ids']
    assert '需要复核' in client.get('/api/reports/'+task['run_id']+'/export').text
    assert ids[0] not in {p['id'] for p in client.get('/api/papers?archived=true').json()}


def test_failed_version_keeps_current_and_report_valid(client,monkeypatch):
    ids=docs(client);task=submit(client,ids);finish(client,task)
    from app.models import ProviderError
    def fail(*args,**kwargs):raise ProviderError('embedding failed')
    monkeypatch.setattr(client.app.state.library.models,'embeddings',fail)
    result=client.post('/api/papers/'+ids[0]+'/versions',files={'file':('v2.md',b'revised method')}).json()
    assert client.get('/api/jobs/'+result['job_id']).json()['status']=='failed'
    assert client.app.state.library.store.paper(ids[0])
    assert not client.get('/api/reports/'+task['run_id']).json()['needs_review']


def test_archiving_source_marks_report_for_review(client):
    ids=docs(client);task=submit(client,ids);finish(client,task)
    client.delete('/api/papers/'+ids[0])
    assert client.get('/api/reports/'+task['run_id']).json()['needs_review']
    assert client.post('/api/reports/'+task['run_id']+'/refresh').status_code==400


def test_claim_verification_guards_and_model_failure(client,monkeypatch):
    models=client.app.state.library.models
    evidence=[dict(id='a',paper_id='p1',text='Accuracy is 90%.'),dict(id='b',paper_id='p2',text='Accuracy is 80%.')]
    claims=[dict(id='1',statement='Accuracy is 95%.',evidence_ids=['a'],kind='fact'),
            dict(id='2',statement='A 优于 B。',evidence_ids=['a','b'],kind='fact'),
            dict(id='3',statement='some conclusion',evidence_ids=['missing'],kind='fact'),
            dict(id='4',statement='Accuracy is 90%.',evidence_ids=['a'],kind='quote'),
            dict(id='5',statement='some conclusion',evidence_ids=['a'],kind='fact')]
    from app.models import ProviderError
    def fail(*args,**kwargs):raise ProviderError('offline')
    monkeypatch.setattr(models,'structured',fail)
    result=verify_claims(claims,evidence,models,api=True)
    assert [c['status'] for c in result]==['insufficient','insufficient','insufficient','supported','unverified']
    assert claims[0].get('status') is None # input not mutated


def mock_provider(worker,monkeypatch):
    worker.s.llm_mode='api';worker.s.llm_model='mock';worker.s.llm_api_key='test-key'
    payloads=[]
    def post(base,path,key,payload):
        payloads.append(payload)
        schema=payload['messages'][0]['content']
        if '"title": "PlanOutput"' in schema:
            value={'goal':'compare methods','aspects':['method'],'assumptions':[]}
        elif '"title": "ReportDraft"' in schema:
            packet=json.loads(payload['messages'][-1]['content']);source=packet['evidence'][0]
            value={'title':'Mock report','summary':'','claims':[{'aspect':'method','statement':'The method uses graph alignment.',
                   'evidence_ids':[source['id']],'kind':'fact'}],'open_questions':[],'next_steps':[]}
        elif '"title": "VerificationOutput"' in schema:
            value={'verdicts':[{'claim_id':'claim-001','status':'supported','reason':'The cited paragraph describes alignment.'}]}
        else:raise AssertionError(schema)
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}],
                'usage':{'prompt_tokens':100,'completion_tokens':50,'total_tokens':150}}
    monkeypatch.setattr(worker.models,'post',post)
    return payloads


def test_structured_plan_report_and_semantic_verification(client,monkeypatch):
    ids=docs(client);worker=client.app.state.worker;payloads=mock_provider(worker,monkeypatch)
    task=submit(client,ids,budget={'max_tools':8,'max_model_calls':4,'max_seconds':60})
    result=finish(client,task)['result']
    assert len(payloads)==3 and result['claims'][0]['status']=='supported'
    assert result['budget_usage']=={'tool_calls':2,'model_calls':3,'tokens':450}
    assert payloads[0]['max_tokens']==1024 # planner no longer limited to route's 384
    assert payloads[1]['max_tokens']==4096


def test_model_quota_and_invalid_json_fallback(client,monkeypatch):
    ids=docs(client);worker=client.app.state.worker;payloads=mock_provider(worker,monkeypatch)
    task=submit(client,ids,budget={'max_tools':4,'max_model_calls':1,'max_seconds':60})
    result=finish(client,task)['result']
    assert len(payloads)==1 and result['budget_usage']['model_calls']==1
    assert all(c['kind']=='quote' for c in result['claims'])
    def bad(*args,**kwargs):return {'choices':[{'finish_reason':'stop','message':{'content':'not json'}}]}
    monkeypatch.setattr(worker.models,'post',bad)
    task=submit(client,ids,budget={'max_tools':4,'max_model_calls':2,'max_seconds':60})
    result=finish(client,task)['result']
    assert result['claims'] and all(c['kind']=='quote' for c in result['claims'])


def test_checkpoint_time_budget_returns_partial_report(client):
    ids=docs(client);worker=client.app.state.worker
    checkpoint=dict(workflow_version='research-v1',phase='choose',plan={'aspects':['method'],'assumptions':[]},
                    requirements=[],evidence=[],elapsed_seconds=10)
    result=ResearchAgent(worker.library,worker.models,worker.s).run('test',paper_ids=ids,
        budget={'max_seconds':5,'max_model_calls':0},checkpoint=checkpoint)
    assert result['stop_reason']=='time_budget' and result['status']=='insufficient'


def test_new_routes_are_access_protected(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path,worker_enabled=False,access_token='secret'))) as c:
        for path in ('/api/reports','/api/runs','/api/reports/missing/export'):
            assert c.get(path).status_code==401
        assert c.post('/api/research',json={'question':'test'}).status_code==401
        assert c.get('/api/reports',headers={'Authorization':'Bearer secret'}).status_code==200


def test_restart_resumes_research_and_import(client):
    ids=docs(client);worker=client.app.state.worker;task=submit(client,ids)
    claimed=worker.runs.claim(task['run_id'])
    engine=ResearchAgent(worker.library,worker.models,worker.s)
    class Crash(BaseException):pass
    def checkpoint(state):
        worker.runs.checkpoint(task['run_id'],claimed['owner'],state)
        if state['phase']=='assess':raise Crash()
    with pytest.raises(Crash):
        engine.run('比较方法并给出调研报告',mode='compare',paper_ids=ids,
                   budget={'max_tools':6,'max_model_calls':0},on_checkpoint=checkpoint,run_id=task['run_id'])
    pending=worker.store.root/'uploads'/'recover.pending';pending.write_text('recoverable graph evidence')
    import_id=worker.store.new_job()
    worker.runs.submit('ingest',{'path':str(pending),'filename':'Recovered.md'},run_id=import_id)
    with worker.store.db() as db:db.execute('UPDATE runs SET lease_until=0 WHERE id=?',(task['run_id'],))
    settings=Settings(data_dir=worker.store.root,llm_mode='demo',embedding_backend='hash',
                      rerank_backend='overlap',worker_enabled=False,access_token='')
    with TestClient(create_app(settings)) as restarted:
        assert restarted.get('/api/jobs/'+import_id).json()['status']=='queued'
        assert restarted.app.state.worker.process_one(import_id)
        assert restarted.get('/api/jobs/'+import_id).json()['status']=='done'
        assert not pending.exists()
        result=finish(restarted,task)
        assert result['attempts']==2 and result['result']['claims']
        assert len(restarted.get('/api/sessions/'+task['session_id']).json())==1


def test_recovery_cannot_exceed_tool_budget(client):
    ids=docs(client);worker=client.app.state.worker
    checkpoint=dict(workflow_version='research-v1',phase='execute',tool_calls=1,
                    plan={'aspects':['method'],'assumptions':[]},requirements=[],evidence=[])
    result=ResearchAgent(worker.library,worker.models,worker.s).run('test',paper_ids=ids,
        budget={'max_tools':1,'max_model_calls':0},checkpoint=checkpoint)
    assert result['budget_usage']['tool_calls']==1 and result['stop_reason']=='tool_budget'


def test_report_completion_replay_is_idempotent(client):
    ids=docs(client);task=submit(client,ids);finish(client,task)
    worker=client.app.state.worker
    with worker.store.db() as db:
        db.execute("UPDATE runs SET status='running',owner='lost',lease_until=0 WHERE id=?",(task['run_id'],))
    again=finish(client,task)
    assert again['status']=='done'
    assert len(client.get('/api/sessions/'+task['session_id']).json())==1
    assert len(client.get('/api/reports').json())==1
