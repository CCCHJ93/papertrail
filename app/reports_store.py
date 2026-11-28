import json
from .store import now
from .reporting import render


class RevisionConflict(ValueError):
    pass


class Reports:
    def __init__(self, store):
        self.store = store

    def save(self, run_id, content, parent_id=None):
        # One report per run, even after retrying a completed compose/verify step.
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO reports(id,run_id,content,parent_id,created_at,updated_at) VALUES (?,?,?,?,?,?)',
                       (run_id, run_id, json.dumps(content, ensure_ascii=False), parent_id, now(), now()))
            for source in content.get('citations', []):
                paper = db.execute('SELECT sha,archived,is_current FROM papers WHERE id=?', (source['paper_id'],)).fetchone()
                sha = source.get('metadata', {}).get('document_version_id') or (paper['sha'] if paper else 'unknown')
                db.execute('INSERT OR IGNORE INTO report_sources VALUES (?,?,?,?,?)',
                           (run_id, source['paper_id'], sha, source['id'], json.dumps(source, ensure_ascii=False)))
                # Source may have changed while the model was generating.
                if not paper or paper['archived'] or not paper['is_current']:
                    self.store.flag_reports(db, source['paper_id'], 'source_changed_during_run')
        return self.get(run_id)

    def get(self, report_id):
        with self.store.db() as db:
            row = db.execute('SELECT * FROM reports WHERE id=?', (report_id,)).fetchone()
            if not row: return None
            content = json.loads(row['content'])
            sources = []
            for source in db.execute('SELECT * FROM report_sources WHERE report_id=?', (report_id,)):
                paper = db.execute('SELECT archived,is_current FROM papers WHERE id=?', (source['paper_id'],)).fetchone()
                status = ('missing' if not paper else 'superseded' if not paper['is_current']
                          else 'archived' if paper['archived'] else 'current')
                sources.append({'paper_id':source['paper_id'], 'chunk_id':source['chunk_id'],
                                'version_sha':source['version_sha'], 'status':status})
            return dict(id=row['id'], revision=row['revision'], needs_review=bool(row['needs_review']),
                        review_reasons=json.loads(row['review_reasons']), parent_id=row['parent_id'],
                        created_at=row['created_at'], updated_at=row['updated_at'], content=content, sources=sources)

    def list(self, limit=30):
        with self.store.db() as db:
            return [{'id':r['id'], 'title':json.loads(r['content']).get('title', '调研报告'),
                     'revision':r['revision'], 'needs_review':bool(r['needs_review']),
                     'created_at':r['created_at'], 'parent_id':r['parent_id']}
                    for r in db.execute('SELECT * FROM reports ORDER BY updated_at DESC LIMIT ?', (limit,))]

    def edit(self, report_id, revision, claim_id, statement):
        if not statement.strip(): raise ValueError('结论不能为空。')
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT content,revision FROM reports WHERE id=?', (report_id,)).fetchone()
            if not row: raise ValueError('报告不存在。')
            if row['revision'] != revision: raise RevisionConflict('报告已被修改，请重新载入。')
            content = json.loads(row['content'])
            claim = next((c for c in content.get('claims', []) if c['id'] == claim_id), None)
            if claim is None: raise ValueError('结论不存在。')
            claim.update(statement=statement.strip(), status='unverified', kind='fact',
                         verification_reason='人工修改后需重新核验。')
            content['answer'] = render(content)
            db.execute('UPDATE reports SET content=?,revision=revision+1,updated_at=? WHERE id=? AND revision=?',
                       (json.dumps(content, ensure_ascii=False), now(), report_id, revision))
        return self.get(report_id)

    def current_scope(self, report_id):
        report = self.get(report_id)
        if not report: raise ValueError('报告不存在。')
        ids = report['content'].get('paper_ids', [])
        result = []
        for paper_id in ids:
            versions = self.store.versions(paper_id)
            current = next((p for p in versions if p['is_current'] and not p['archived']), None)
            if current is None: raise ValueError('报告来源已删除，请恢复文献或重新选择调研范围。')
            if current['id'] not in result: result.append(current['id'])
        return result
