import json
import time
from uuid import uuid4
from .store import now
from .models import TaskCancelled


class LostLease(RuntimeError):
    pass


class Runs:
    def __init__(self, store): self.store = store

    def by_key(self, key):
        if not key: return None
        with self.store.db() as db:
            row = db.execute('SELECT id FROM runs WHERE idempotency_key=?', (key,)).fetchone()
        return self.get(row['id']) if row else None

    def submit(self, kind, payload, key=None, run_id=None):
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if key:
                old = db.execute('SELECT * FROM runs WHERE idempotency_key=?', (key,)).fetchone()
                if old:
                    old_payload = json.loads(old['payload'])
                    same_request = (payload.get('request_fingerprint') and
                                    payload.get('request_fingerprint') == old_payload.get('request_fingerprint'))
                    if old['kind'] != kind or (old['payload'] != text and not same_request):
                        raise ValueError('幂等键已被不同请求使用。')
                    return old['id']
            identity = run_id or uuid4().hex
            db.execute('INSERT INTO runs(id,kind,payload,idempotency_key,created_at,updated_at) VALUES (?,?,?,?,?,?)',
                       (identity,kind,text,key,now(),now()))
        return identity

    def get(self, run_id):
        with self.store.db() as db:
            row = db.execute('SELECT * FROM runs WHERE id=?', (run_id,)).fetchone()
        if not row: return None
        result = dict(row)
        for field in ('payload','checkpoint','result'):
            result[field] = json.loads(result[field]) if result[field] else None
        return result

    def public(self, run_id):
        run = self.get(run_id)
        if not run: return None
        return {k:run[k] for k in ('id','kind','status','error','attempts','max_attempts',
                                   'created_at','updated_at','cancel_requested','result')} | {
            'question':run['payload'].get('question'), 'session_id':run['payload'].get('session_id'),
            'events':self.events(run_id),
            'phase':(run['checkpoint'] or {}).get('phase', 'queued')}

    def events(self, run_id, after=0):
        with self.store.db() as db:
            return [dict(seq=r['seq'], **json.loads(r['event'])) for r in db.execute(
                'SELECT * FROM run_events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 500', (run_id,after))]

    def claim(self, run_id=None, lease_seconds=60):
        stamp, owner = time.time(), uuid4().hex
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("""UPDATE runs SET status=CASE WHEN cancel_requested=1 THEN 'cancelled'
                       WHEN attempts>=max_attempts THEN 'failed' ELSE 'queued' END,
                       owner=NULL,lease_until=NULL,error='执行租约过期，已恢复检查点或终止重试',updated_at=?
                       WHERE status='running' AND lease_until<?""", (now(),stamp))
            sql = "SELECT id FROM runs WHERE status='queued' AND cancel_requested=0 AND available_at<=? AND attempts<max_attempts"
            params = [stamp]
            if run_id: sql += ' AND id=?'; params.append(run_id)
            row = db.execute(sql+' ORDER BY created_at LIMIT 1', params).fetchone()
            if not row: return None
            db.execute("UPDATE runs SET status='running',owner=?,lease_until=?,attempts=attempts+1,updated_at=?,error=NULL WHERE id=?",
                       (owner,stamp+lease_seconds,now(),row['id']))
            identity = row['id']
        return self.get(identity)

    def heartbeat(self, run_id, owner):
        with self.store.db() as db:
            return bool(db.execute("UPDATE runs SET lease_until=?,updated_at=? WHERE id=? AND owner=? AND status='running'",
                                   (time.time()+60,now(),run_id,owner)).rowcount)

    def check(self, run_id, owner):
        run = self.get(run_id)
        if not run or run['status']!='running' or run['owner']!=owner: raise LostLease('任务执行权已变更。')
        if run['cancel_requested']: raise TaskCancelled('任务已取消。')

    def checkpoint(self, run_id, owner, state):
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            count = db.execute("UPDATE runs SET checkpoint=?,lease_until=?,updated_at=? WHERE id=? AND owner=? AND status='running'",
                               (json.dumps(state,ensure_ascii=False),time.time()+60,now(),run_id,owner)).rowcount
            if not count: raise LostLease('任务执行权已变更。')
            for seq, event in enumerate(state.get('trace',[]),1):
                db.execute('INSERT OR IGNORE INTO run_events VALUES (?,?,?)',
                           (run_id,seq,json.dumps(event,ensure_ascii=False)))

    def finish(self, run_id, owner, status, result=None, error=None):
        with self.store.db() as db:
            return bool(db.execute("UPDATE runs SET status=?,result=?,error=?,owner=NULL,lease_until=NULL,updated_at=? WHERE id=? AND owner=? AND status='running'",
                                   (status,json.dumps(result,ensure_ascii=False) if result is not None else None,
                                    error,now(),run_id,owner)).rowcount)

    def reschedule(self, run_id, owner, error, immediate=False):
        run = self.get(run_id)
        if not run: return
        status = 'queued' if immediate or run['attempts']<run['max_attempts'] else 'failed'
        with self.store.db() as db:
            db.execute("UPDATE runs SET status=?,error=?,available_at=?,owner=NULL,lease_until=NULL,updated_at=? WHERE id=? AND owner=? AND status='running'",
                       (status,error,time.time()+(0 if immediate else min(30,2**run['attempts'])),now(),run_id,owner))

    def cancel(self, run_id):
        with self.store.db() as db:
            return bool(db.execute("UPDATE runs SET cancel_requested=1,status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,updated_at=? WHERE id=? AND status IN ('queued','running')",
                                   (now(),run_id)).rowcount)

    def retry(self, run_id, reset=False):
        with self.store.db() as db:
            return bool(db.execute("UPDATE runs SET status='queued',attempts=0,cancel_requested=0,error=NULL,owner=NULL,lease_until=NULL,available_at=0,checkpoint=CASE WHEN ? THEN '{}' ELSE checkpoint END,updated_at=? WHERE id=? AND status IN ('failed','cancelled')",
                                   (int(reset),now(),run_id)).rowcount)
