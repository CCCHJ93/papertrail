import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
from .migrations import migrate


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        (root / 'uploads').mkdir(exist_ok=True)
        self.path = root / 'library.sqlite3'
        self.write_lock = threading.RLock()
        with self.db() as db:
            db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY, title TEXT, filename TEXT, sha TEXT UNIQUE,
                pages INTEGER, created_at TEXT);
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, paper_id TEXT REFERENCES papers(id) ON DELETE CASCADE,
                page INTEGER, text TEXT, vector BLOB, signature TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT, message TEXT, paper_id TEXT,
                created_at TEXT, updated_at TEXT);
            CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created_at TEXT);
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT REFERENCES sessions(id),
                question TEXT, response TEXT, created_at TEXT);
            CREATE INDEX IF NOT EXISTS chunks_paper ON chunks(paper_id);
            ''')
            columns = {row['name'] for row in db.execute('PRAGMA table_info(papers)')}
            if 'archived' not in columns:
                db.execute('ALTER TABLE papers ADD COLUMN archived INTEGER NOT NULL DEFAULT 0')
            migrate(db)

    def recover_jobs(self):
        with self.db() as db:
            db.execute("UPDATE jobs SET status='failed', message='服务重启中断了旧版任务，请重新上传。', updated_at=? WHERE status IN ('queued','running') AND NOT EXISTS (SELECT 1 FROM runs WHERE runs.id=jobs.id)", (now(),))

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def papers(self, archived=False):
        with self.db() as db:
            return [dict(row) for row in db.execute('''SELECT p.*, COUNT(c.id) AS chunks
                FROM papers p LEFT JOIN chunks c ON p.id=c.paper_id
                WHERE p.archived=? AND p.is_current=1 GROUP BY p.id ORDER BY p.created_at DESC''', (int(archived),))]

    def paper(self, paper_id, include_archived=False):
        with self.db() as db:
            sql = 'SELECT * FROM papers WHERE id=?'
            if not include_archived:
                sql += ' AND archived=0 AND is_current=1'
            row = db.execute(sql, (paper_id,)).fetchone()
            return dict(row) if row else None

    def set_archived(self, paper_id, archived):
        with self.write_lock, self.db() as db:
            result = db.execute('UPDATE papers SET archived=? WHERE id=? AND is_current=1', (int(archived), paper_id))
            if result.rowcount and archived:
                self.flag_reports(db, paper_id, 'source_archived')
            return result.rowcount > 0

    def by_sha(self, sha):
        with self.db() as db:
            row = db.execute('SELECT id FROM papers WHERE sha=?', (sha,)).fetchone()
            return row['id'] if row else None

    def chunks(self, paper_ids=None, include_archived=False, connection=None):
        sql = '''SELECT c.*, p.title FROM chunks c JOIN papers p ON c.paper_id=p.id'''
        params = []
        conditions = [] if include_archived else ['p.archived=0', 'p.is_current=1']
        if paper_ids:
            conditions.append('c.paper_id IN (' + ','.join('?' for _ in paper_ids) + ')')
            params = paper_ids
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        sql += ' ORDER BY c.paper_id,c.page,c.rowid'
        def read(db):
            return [dict(row, metadata=json.loads(row['metadata'])) for row in db.execute(sql, params)]
        if connection is not None:
            return read(connection)
        with self.db() as db:
            return read(db)

    def revision(self):
        with self.db() as db:
            return db.execute('SELECT revision FROM index_state WHERE id=1').fetchone()[0]

    def snapshot(self, paper_ids=None):
        with self.db() as db:
            db.execute('BEGIN')
            revision = db.execute('SELECT revision FROM index_state WHERE id=1').fetchone()[0]
            return revision, self.chunks(paper_ids, connection=db)

    @staticmethod
    def insert_chunks(db, chunks, vectors, signature):
        db.executemany('INSERT INTO chunks(id,paper_id,page,text,vector,signature,metadata) VALUES (?,?,?,?,?,?,?)',
                       [(c['id'], c['paper_id'], c['page'], c['text'],
                         np.asarray(v, dtype='float32').tobytes(), signature,
                         json.dumps(c.get('metadata', {}), ensure_ascii=False)) for c, v in zip(chunks, vectors)])

    def add_paper(self, paper, chunks, vectors, signature, version_of=None):
        with self.write_lock, self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            family, number = paper['id'], 1
            if version_of:
                old = db.execute('SELECT * FROM papers WHERE id=? AND archived=0 AND is_current=1', (version_of,)).fetchone()
                if not old:
                    raise ValueError('旧版本已变更，请刷新文献列表后重试。')
                family, number = old['family_id'], old['version_number']+1
                db.execute('UPDATE papers SET is_current=0,archived=1 WHERE id=?', (version_of,))
                self.flag_reports(db, version_of, 'new_document_version')
            db.execute('INSERT INTO papers(id,title,filename,sha,pages,created_at) VALUES (?,?,?,?,?,?)',
                       (paper['id'], paper['title'], paper['filename'], paper['sha'], paper['pages'], now()))
            db.execute('UPDATE papers SET family_id=?,version_number=?,supersedes=? WHERE id=?',
                       (family, number, version_of, paper['id']))
            self.insert_chunks(db, chunks, vectors, signature)

    def all_papers(self):
        with self.db() as db:
            return [dict(r) for r in db.execute('SELECT * FROM papers ORDER BY created_at')]

    def versions(self, paper_id):
        p = self.paper(paper_id, include_archived=True)
        if not p:
            raise ValueError('文献不存在。')
        with self.db() as db:
            return [dict(r) for r in db.execute('SELECT * FROM papers WHERE family_id=? ORDER BY version_number DESC', (p['family_id'],))]

    @staticmethod
    def flag_reports(db, paper_id, reason):
        for row in db.execute('SELECT DISTINCT r.id,r.review_reasons FROM reports r JOIN report_sources s ON r.id=s.report_id WHERE s.paper_id=?', (paper_id,)).fetchall():
            reasons = json.loads(row['review_reasons'])
            item = {'paper_id': paper_id, 'reason': reason}
            if item not in reasons: reasons.append(item)
            db.execute('UPDATE reports SET needs_review=1,review_reasons=?,updated_at=? WHERE id=?',
                       (json.dumps(reasons), now(), row['id']))

    def job(self, job_id):
        with self.db() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            return dict(row) if row else None

    def new_job(self):
        job_id = uuid4().hex
        with self.db() as db:
            db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?)', (job_id, 'queued', '等待解析', None, now(), now()))
        return job_id

    def update_job(self, job_id, status, message, paper_id=None):
        with self.db() as db:
            db.execute('UPDATE jobs SET status=?,message=?,paper_id=?,updated_at=? WHERE id=?',
                       (status, message, paper_id, now(), job_id))

    def new_session(self):
        session_id = uuid4().hex
        with self.db() as db:
            db.execute('INSERT INTO sessions VALUES (?,?)', (session_id, now()))
        return session_id

    def history(self, session_id):
        with self.db() as db:
            if not db.execute('SELECT id FROM sessions WHERE id=?', (session_id,)).fetchone():
                raise ValueError('会话不存在。')
            rows = db.execute('SELECT * FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 20', (session_id,)).fetchall()
        return [dict(r, response=json.loads(r['response'])) for r in reversed(rows)]

    def save_turn(self, session_id, question, response, run_id=None):
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO turns(session_id,question,response,created_at,run_id) VALUES (?,?,?,?,?)',
                       (session_id, question, json.dumps(response, ensure_ascii=False), now(), run_id))
