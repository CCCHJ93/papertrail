"""Back up SQLite before the additive migration and atomic local rebuild.

Stop the API first. Never enables model downloads or external embeddings.
"""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store


def main():
    settings = Settings()
    if settings.embedding_backend == 'api':
        raise SystemExit('升级脚本仅允许本地向量模型；API 向量请通过服务中的重建任务处理。')
    root = settings.data_dir
    backup = root/'backups'/datetime.now(timezone.utc).strftime('before-structure-%Y%m%dT%H%M%S%f.sqlite3')
    backup.parent.mkdir(parents=True, exist_ok=True)
    if (root/'library.sqlite3').exists():
        with sqlite3.connect(root/'library.sqlite3') as src, sqlite3.connect(backup) as dst:
            src.backup(dst)
        print(f'Backup: {backup}', flush=True)
    store = Store(root)
    library = Library(store, Models(settings), settings)
    job = store.new_job()
    library.rebuild(job)
    result = store.job(job)
    print(result, flush=True)
    if result['status'] != 'done':
        raise SystemExit(1)


if __name__ == '__main__': main()
