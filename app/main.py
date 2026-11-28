import logging
import secrets
import threading
import json
import hashlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import PaperAgent
from .config import ROOT, Settings
from .library import Library
from .mcp_server import MCPServer
from .models import Models, ProviderError
from .store import Store
from .jobs import JobWorker
from .schemas import ResearchRequest, ReportEdit, Budget
from .reports_store import RevisionConflict


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal['auto', 'qa', 'search', 'compare', 'research'] = 'auto'
    paper_ids: list[str] = Field(default_factory=list, max_length=5)
    session_id: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    paper_ids: list[str] = Field(default_factory=list, max_length=5)
    mode: Literal['hybrid', 'bm25', 'vector'] = 'hybrid'
    rerank: bool = True
    top_k: int = Field(default=6, ge=1, le=40)


def create_app(settings=None):
    settings = settings or Settings()
    store = Store(settings.data_dir)
    store.recover_jobs()
    models = Models(settings)
    library = Library(store, models, settings)
    agent = PaperAgent(library, models, settings)
    mcp_server = MCPServer(library, settings)
    worker = JobWorker(library, models, settings)
    @asynccontextmanager
    async def lifespan(app):
        if settings.worker_enabled: worker.start()
        try:
            yield
        finally:
            worker.stop()
    app = FastAPI(title='PaperTrail · 科研文献 Agent', version='0.1.0',
                  lifespan=lifespan, docs_url=None if settings.access_token else '/docs', redoc_url=None,
                  openapi_url=None if settings.access_token else '/openapi.json')
    app.state.store, app.state.library, app.state.agent = store, library, agent
    app.state.worker = worker
    # A single worker is deliberate: session locking and background jobs are process-local.
    session_locks = {}
    locks_guard = threading.Lock()

    def auth(request: Request):
        if settings.access_token:
            token = request.headers.get('Authorization', '').removeprefix('Bearer ')
            if not secrets.compare_digest(token.encode(), settings.access_token.encode()):
                raise HTTPException(401, '访问令牌无效。')

    @app.exception_handler(ProviderError)
    async def provider_error(request, exc):
        return JSONResponse(status_code=502, content={'detail': str(exc)})

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse(status_code=400, content={'detail': str(exc)})

    @app.exception_handler(RevisionConflict)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={'detail': str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logging.getLogger(__name__).error('Request failed', exc_info=exc)
        return JSONResponse(status_code=500, content={'detail': '服务内部错误，请查看后端日志。'})

    protected = [Depends(auth)]

    @app.get('/api/health', dependencies=protected)
    def health():
        chunks = store.chunks()
        return {'status': 'ok', 'llm_mode': settings.llm_mode,
                'llm_model': settings.llm_model if settings.llm_mode == 'api' else None,
                'embedding_backend': settings.embedding_backend, 'rerank_backend': settings.rerank_backend,
                'embedding_model': Path(settings.local_embedding_model).name if settings.embedding_backend == 'local' else settings.embedding_model,
                'rerank_model': Path(settings.local_rerank_model).name if settings.rerank_backend == 'local' else settings.rerank_model,
                'papers': len(store.papers()), 'chunks': len(chunks),
                'features': ['research', 'reports', 'verification', 'durable_jobs', 'document_versions', 'mcp', 'function_calling'],
                'worker_enabled': settings.worker_enabled,
                'needs_rebuild': any(c['signature'] != settings.embedding_signature for c in chunks)}

    @app.post('/mcp', dependencies=protected)
    async def mcp_endpoint(request: Request):
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={'jsonrpc': '2.0', 'id': None,
                                                          'error': {'code': -32700, 'message': 'Parse error'}})
        resp = mcp_server.handle_rpc(payload)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(content=resp)

    @app.get('/api/papers', dependencies=protected)
    def papers(archived: bool = False):
        return store.papers(archived=archived)

    @app.delete('/api/papers/{paper_id}', dependencies=protected)
    def remove_paper(paper_id: str):
        if not store.set_archived(paper_id, True):
            raise HTTPException(404, '文献不存在。')
        return {'status': 'archived', 'paper_id': paper_id}

    @app.post('/api/papers/{paper_id}/restore', dependencies=protected)
    def restore_paper(paper_id: str):
        if not store.set_archived(paper_id, False):
            raise HTTPException(404, '文献不存在。')
        return {'status': 'restored', 'paper_id': paper_id}

    @app.post('/api/papers', status_code=202, dependencies=protected)
    async def upload(background_tasks: BackgroundTasks, file: UploadFile = File(...), version_of: str | None = None):
        if version_of and not store.paper(version_of):
            raise HTTPException(400, '请为当前有效文献上传新版本。')
        filename = (file.filename or '').replace('\\', '/').split('/')[-1]
        if Path(filename).suffix.lower() not in {'.pdf', '.txt', '.md'}:
            raise HTTPException(400, '仅支持 PDF、UTF-8 TXT 和 Markdown。')
        path = store.root / 'uploads' / f'{uuid4().hex}.pending'
        size = 0
        try:
            with path.open('wb') as stream:
                while block := await file.read(1024 * 1024):
                    size += len(block)
                    if size > settings.max_upload_mb * 1024 * 1024:
                        raise HTTPException(413, f'文件不能超过 {settings.max_upload_mb} MB。')
                    stream.write(block)
            if size == 0:
                raise HTTPException(400, '文件为空。')
            if filename.lower().endswith('.pdf'):
                with path.open('rb') as stream:
                    if not stream.read(1024).lstrip().startswith(b'%PDF-'):
                        raise HTTPException(400, '文件不是有效 PDF。')
            job_id = store.new_job()
            worker.runs.submit('ingest', {'path':str(path), 'filename':filename, 'version_of':version_of}, run_id=job_id)
            background_tasks.add_task(worker.process_specific, job_id)
            return {'job_id': job_id, 'run_id':job_id}
        except Exception:
            path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.post('/api/papers/{paper_id}/versions', status_code=202, dependencies=protected)
    async def upload_version(paper_id: str, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
        return await upload(background_tasks, file, version_of=paper_id)

    @app.get('/api/papers/{paper_id}/versions', dependencies=protected)
    def versions(paper_id: str):
        return store.versions(paper_id)

    @app.get('/api/jobs/{job_id}', dependencies=protected)
    def job(job_id: str):
        result = store.job(job_id)
        if not result:
            raise HTTPException(404, '任务不存在。')
        run = worker.runs.get(job_id)
        if run and run['status'] in {'cancelled','failed'}:
            result.update(status=run['status'], message=run['error'] or '任务已取消。')
        return result

    @app.post('/api/index/rebuild', status_code=202, dependencies=protected)
    def rebuild(background_tasks: BackgroundTasks):
        job_id = store.new_job()
        worker.runs.submit('rebuild', {}, run_id=job_id)
        background_tasks.add_task(worker.process_specific, job_id)
        return {'job_id': job_id, 'run_id':job_id}

    @app.get('/api/papers/{paper_id}/file', dependencies=protected)
    def paper_file(paper_id: str):
        paper = store.paper(paper_id, include_archived=True)
        if not paper:
            raise HTTPException(404, '文献不存在。')
        extension = '.pdf' if paper['filename'].lower().endswith('.pdf') else '.txt'
        return FileResponse(store.root / 'uploads' / f'{paper_id}{extension}',
                            media_type='application/pdf' if extension == '.pdf' else 'text/plain',
                            filename=paper['filename'], content_disposition_type='inline')

    def check_ids(ids):
        if any(not store.paper(paper_id) for paper_id in ids):
            raise HTTPException(400, '所选文献不存在。')

    @app.post('/api/search', dependencies=protected)
    def search(payload: SearchRequest):
        check_ids(payload.paper_ids)
        return library.search(payload.query, payload.paper_ids, payload.top_k, payload.mode, payload.rerank)

    @app.get('/api/papers/{paper_id}/chunks/{chunk_id}/context', dependencies=protected)
    def context(paper_id: str, chunk_id: str, section: bool = False):
        check_ids([paper_id])
        return (library.read_section(chunk_id, [paper_id]) if section else
                library.read_neighbors(chunk_id, [paper_id]))

    @app.post('/api/sessions', dependencies=protected)
    def session():
        return {'session_id': store.new_session()}

    @app.get('/api/sessions/{session_id}', dependencies=protected)
    def history(session_id: str):
        return store.history(session_id)

    @app.get('/api/sessions/{session_id}/memory', dependencies=protected)
    def session_memory(session_id: str):
        turns = store.history(session_id)
        ctx = agent.memory.build_context(turns, models, use_api=False)
        return {'session_id': session_id, 'working_memory': ctx['working_memory'], 'stats': ctx['stats']}

    @app.post('/api/research', status_code=202, dependencies=protected)
    def research(payload: ResearchRequest):
        if not payload.question.strip(): raise ValueError('问题不能为空。')
        original = payload.model_dump(exclude={'idempotency_key'})
        fingerprint = hashlib.sha256(json.dumps(original,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        existing = worker.runs.by_key(payload.idempotency_key)
        if existing:
            if existing['payload'].get('request_fingerprint') != fingerprint:
                raise RevisionConflict('幂等键已经用于不同请求。')
            return {'run_id':existing['id'], 'session_id':existing['payload'].get('session_id')}
        session_id = payload.session_id or store.new_session()
        old = store.history(session_id)
        ids = payload.paper_ids or (old[-1]['response'].get('paper_ids',[]) if old else [])
        if payload.mode=='compare' and len(ids)<2: raise ValueError('文献对比需要明确选择至少两篇论文。')
        ids = ids or [p['id'] for p in store.papers()]
        ids = list(dict.fromkeys(ids))
        if not ids or len(ids)>5: raise ValueError('调研请选择 1–5 篇文献。')
        check_ids(ids)
        request = payload.model_dump(exclude={'idempotency_key'})
        request.update(question=payload.question.strip(), paper_ids=ids, session_id=session_id,
                       request_fingerprint=fingerprint)
        identity = worker.runs.submit('research',request,payload.idempotency_key)
        return {'run_id':identity,'session_id':worker.runs.get(identity)['payload']['session_id']}

    @app.get('/api/runs', dependencies=protected)
    def runs():
        with store.db() as db:
            rows = db.execute('SELECT id,kind,status,error,attempts,created_at FROM runs ORDER BY created_at DESC LIMIT 30').fetchall()
            return [dict(r) for r in rows]

    @app.get('/api/runs/{run_id}', dependencies=protected)
    def run(run_id: str):
        result = worker.runs.public(run_id)
        if not result: raise HTTPException(404,'任务不存在。')
        return result

    @app.get('/api/runs/{run_id}/events', dependencies=protected)
    def run_events(run_id: str, after: int = 0):
        if not worker.runs.get(run_id): raise HTTPException(404,'任务不存在。')
        return worker.runs.events(run_id,max(0,after))

    @app.post('/api/runs/{run_id}/cancel', dependencies=protected)
    def cancel_run(run_id: str):
        if not worker.runs.cancel(run_id): raise HTTPException(409,'任务不存在或已结束。')
        return {'status':'cancellation_requested'}

    @app.post('/api/runs/{run_id}/retry', dependencies=protected)
    def retry_run(run_id: str, reset: bool = False):
        if not worker.runs.retry(run_id,reset): raise HTTPException(409,'只能重试失败或已取消任务。')
        return {'run_id':run_id,'status':'queued'}

    @app.get('/api/reports', dependencies=protected)
    def reports(): return worker.reports.list()

    @app.get('/api/reports/{report_id}', dependencies=protected)
    def report(report_id: str):
        result = worker.reports.get(report_id)
        if not result: raise HTTPException(404,'报告不存在。')
        return result

    @app.patch('/api/reports/{report_id}', dependencies=protected)
    def edit_report(report_id: str, payload: ReportEdit):
        return worker.reports.edit(report_id,payload.revision,payload.claim_id,payload.statement)

    @app.get('/api/reports/{report_id}/export', dependencies=protected)
    def export_report(report_id: str):
        result = worker.reports.get(report_id)
        if not result: raise HTTPException(404,'报告不存在。')
        text = result['content']['answer']
        if result['needs_review']: text = '> 来源已更新或删除，报告需要复核。\n\n'+text
        return Response(text,media_type='text/markdown; charset=utf-8',
                        headers={'Content-Disposition':f'attachment; filename="report-{report_id}.md"'})

    def report_task(report_id, verification_only):
        previous = worker.reports.get(report_id)
        if not previous: raise HTTPException(404,'报告不存在。')
        if verification_only and any(s['status']!='current' for s in previous['sources']):
            raise HTTPException(409,'来源已改变，请重新调研当前版本。')
        ids = worker.reports.current_scope(report_id)
        content = previous['content']
        request = dict(question=content['question'],mode=content['mode'],paper_ids=ids,
                       session_id=store.new_session(),budget=Budget().model_dump(),parent_report_id=report_id)
        if verification_only: request['review_report_id'] = report_id
        identity = worker.runs.submit('research',request)
        return {'run_id':identity,'session_id':request['session_id']}

    @app.post('/api/reports/{report_id}/refresh', status_code=202, dependencies=protected)
    def refresh_report(report_id: str): return report_task(report_id,False)

    @app.post('/api/reports/{report_id}/reverify', status_code=202, dependencies=protected)
    def reverify_report(report_id: str): return report_task(report_id,True)

    @app.post('/api/chat', dependencies=protected)
    def chat(payload: Question):
        if not payload.question.strip():
            raise HTTPException(400, '问题不能为空。')
        check_ids(payload.paper_ids)
        session_id = payload.session_id or store.new_session()
        with locks_guard:
            lock = session_locks.setdefault(session_id, threading.Lock())
        if not lock.acquire(blocking=False):
            raise HTTPException(409, '该会话正在执行另一任务。')
        try:
            history = store.history(session_id)
            result = agent.run(payload.question.strip(), payload.mode, payload.paper_ids, history)
            result['session_id'] = session_id
            store.save_turn(session_id, payload.question.strip(), result)
            return result
        finally:
            lock.release()

    app.mount('/static', StaticFiles(directory=ROOT / 'app' / 'static'), name='static')

    @app.get('/')
    def index():
        return FileResponse(ROOT / 'app' / 'static' / 'index.html')

    return app


app = create_app()
