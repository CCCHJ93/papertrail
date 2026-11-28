"""Additive migrations keep old documents and embedded history snapshots intact."""
def migrate(db):
    columns = {r['name'] for r in db.execute('PRAGMA table_info(chunks)')}
    if 'metadata' not in columns:
        db.execute("ALTER TABLE chunks ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
    db.execute('CREATE TABLE IF NOT EXISTS index_state (id INTEGER PRIMARY KEY, revision INTEGER NOT NULL)')
    db.execute('INSERT OR IGNORE INTO index_state VALUES (1, 0)')
    for table in ('chunks', 'papers'):
        for action in ('INSERT', 'UPDATE', 'DELETE'):
            db.execute(f'''CREATE TRIGGER IF NOT EXISTS revision_{table}_{action}
                AFTER {action} ON {table} BEGIN
                UPDATE index_state SET revision=revision+1 WHERE id=1; END''')
    paper_columns = {r['name'] for r in db.execute('PRAGMA table_info(papers)')}
    for name, declaration in {
        'family_id': 'TEXT', 'version_number': 'INTEGER NOT NULL DEFAULT 1',
        'supersedes': 'TEXT', 'is_current': 'INTEGER NOT NULL DEFAULT 1'}.items():
        if name not in paper_columns:
            db.execute(f'ALTER TABLE papers ADD COLUMN {name} {declaration}')
    db.execute('UPDATE papers SET family_id=id WHERE family_id IS NULL')
    db.execute('CREATE UNIQUE INDEX IF NOT EXISTS paper_current_family ON papers(family_id) WHERE is_current=1')
    db.execute('CREATE UNIQUE INDEX IF NOT EXISTS paper_family_version ON papers(family_id,version_number)')
    turn_columns = {r['name'] for r in db.execute('PRAGMA table_info(turns)')}
    if 'run_id' not in turn_columns:
        db.execute('ALTER TABLE turns ADD COLUMN run_id TEXT')
    db.execute('CREATE UNIQUE INDEX IF NOT EXISTS turns_run ON turns(run_id) WHERE run_id IS NOT NULL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS runs (
          id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'queued', checkpoint TEXT NOT NULL DEFAULT '{}',
          result TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0,
          max_attempts INTEGER NOT NULL DEFAULT 3, owner TEXT, lease_until REAL,
          available_at REAL NOT NULL DEFAULT 0, cancel_requested INTEGER NOT NULL DEFAULT 0,
          idempotency_key TEXT UNIQUE, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS runs_queue ON runs(status,available_at);
        CREATE TABLE IF NOT EXISTS run_events (
          run_id TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL,
          event TEXT NOT NULL, PRIMARY KEY(run_id,seq));
        CREATE TABLE IF NOT EXISTS reports (
          id TEXT PRIMARY KEY, run_id TEXT NOT NULL UNIQUE, content TEXT NOT NULL,
          revision INTEGER NOT NULL DEFAULT 1, needs_review INTEGER NOT NULL DEFAULT 0,
          review_reasons TEXT NOT NULL DEFAULT '[]', parent_id TEXT,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS report_sources (
          report_id TEXT NOT NULL REFERENCES reports(id), paper_id TEXT NOT NULL,
          version_sha TEXT NOT NULL, chunk_id TEXT NOT NULL, source TEXT NOT NULL,
          PRIMARY KEY(report_id,chunk_id));
        CREATE INDEX IF NOT EXISTS report_source_paper ON report_sources(paper_id);
    ''')
