"""Single-worker durable SQLite queue with renewable leases and checkpoints."""
import logging
from pathlib import Path
import shutil
import threading
import time
from uuid import uuid4

from .models import ProviderError, TaskCancelled
from .research import ResearchAgent
from .reports_store import Reports
from .run_store import Runs, LostLease


class WorkerStopping(RuntimeError): pass


class JobWorker:
    def __init__(self, library, models, settings):
        self.library, self.models, self.s = library, models, settings
        self.store = library.store
        self.runs, self.reports = Runs(self.store), Reports(self.store)
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.loop, name='papertrail-worker', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=2)

    def loop(self):
        while not self.stop_event.is_set():
            try:
                if not self.process_one(): self.stop_event.wait(0.5)
            except Exception:
                logging.getLogger(__name__).exception('Queue polling failed')
                self.stop_event.wait(1)

    def process_specific(self, run_id):
        # BackgroundTasks is only a fast kick; the persisted queue is authoritative.
        if not (self.thread and self.thread.is_alive()):
            if self.process_one(run_id): return
        # TestClient waits for BackgroundTasks, while the live response is already
        # sent. If the worker won the claim race, wait for this short import.
        limit = time.monotonic()+60
        while time.monotonic()<limit:
            run = self.runs.get(run_id)
            if not run or run['status'] not in {'queued','running'}: return
            if self.stop_event.wait(0.05): return

    def process_one(self, run_id=None):
        run = self.runs.claim(run_id)
        if not run: return False
        identity, owner, payload = run['id'], run['owner'], run['payload']
        heart_stop = threading.Event()
        def heartbeat():
            while not heart_stop.wait(10):
                try:
                    if not self.runs.heartbeat(identity, owner): return
                except Exception: logging.getLogger(__name__).exception('Lease heartbeat failed')
        heart = threading.Thread(target=heartbeat, daemon=True); heart.start()
        def check():
            if self.stop_event.is_set(): raise WorkerStopping()
            self.runs.check(identity,owner)
        try:
            check()
            if run['kind']=='research':
                checkpoint = run['checkpoint']
                if not checkpoint and payload.get('review_report_id'):
                    previous = self.reports.get(payload['review_report_id'])
                    if not previous or any(s['status']!='current' for s in previous['sources']):
                        raise ValueError('来源已改变，请重新调研，不能仅核验旧证据。')
                    content = previous['content']
                    checkpoint = dict(workflow_version='research-v1',phase='verify',
                                      evidence=content['citations'], plan=content['plan'],
                                      requirements=content['coverage'],
                                      draft={k:content.get(k, [] if k in {'claims','open_questions','next_steps'} else '')
                                             for k in ('title','summary','claims','open_questions','next_steps')})
                result = ResearchAgent(self.library,self.models,self.s).run(
                    payload['question'],payload['mode'],payload['paper_ids'],payload.get('budget'),
                    checkpoint=checkpoint, on_checkpoint=lambda state:self.runs.checkpoint(identity,owner,state),
                    check_cancel=check, run_id=identity)
                check()
                result['session_id'] = payload.get('session_id')
                report = self.reports.save(identity,result,payload.get('parent_report_id'))
                result = report['content']
                if payload.get('session_id'):
                    self.store.save_turn(payload['session_id'],payload['question'],result,run_id=identity)
                self.runs.finish(identity,owner,'done',result)
            elif run['kind'] in {'ingest','rebuild'}:
                old = self.store.job(identity)
                if not old or old['status']!='done':
                    if run['kind']=='ingest':
                        root = (self.store.root/'uploads').resolve()
                        original = Path(payload['path']).resolve()
                        if original.parent!=root or not original.is_file(): raise ValueError('导入暂存文件不存在或路径非法。')
                        attempt = root/(uuid4().hex+'.attempt.pending')
                        shutil.copyfile(original,attempt)
                        self.library.ingest(attempt,payload['filename'],identity,payload.get('version_of'))
                    else:
                        self.library.rebuild(identity)
                job = self.store.job(identity)
                if not job or job['status']!='done':
                    self.runs.finish(identity,owner,'failed',error=job['message'] if job else '任务记录不存在。')
                else:
                    check()
                    self.runs.finish(identity,owner,'done',job)
                    if run['kind']=='ingest': Path(payload['path']).unlink(missing_ok=True)
            else: raise ValueError('未知任务类型。')
        except TaskCancelled:
            self.runs.finish(identity,owner,'cancelled',error='任务已取消，在途调用可能已经产生用量。')
        except WorkerStopping:
            self.runs.reschedule(identity,owner,'服务停止，等待恢复。',immediate=True)
        except LostLease:
            pass
        except ProviderError as exc:
            self.runs.reschedule(identity,owner,str(exc))
        except ValueError as exc:
            self.runs.finish(identity,owner,'failed',error=str(exc))
        except Exception:
            logging.getLogger(__name__).exception('Job failed: %s',identity)
            self.runs.reschedule(identity,owner,'执行异常，已保存可用检查点。')
        finally:
            heart_stop.set(); heart.join(timeout=1)
        return True
