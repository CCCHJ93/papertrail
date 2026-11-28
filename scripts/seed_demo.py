"""Load explicitly synthetic examples, without downloading papers."""
from app.config import ROOT, Settings
from app.library import Library
from app.models import Models
from app.store import Store


def main():
    settings = Settings()
    store = Store(settings.data_dir)
    library = Library(store, Models(settings), settings)
    for source in (ROOT / 'app/static/examples').glob('*.md'):
        temp = settings.data_dir / 'uploads' / (source.stem + '.pending')
        temp.write_bytes(source.read_bytes())
        job_id = store.new_job()
        library.ingest(temp, source.name, job_id)
        job = store.job(job_id)
        print(f"{source.name}: {job['status']} - {job['message']}")
        if job['status'] != 'done':
            raise SystemExit(1)


if __name__ == '__main__':
    main()
