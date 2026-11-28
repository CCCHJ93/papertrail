"""Deterministic synthetic workflow fixture, isolated from the real library."""
import json
from pathlib import Path

from app.config import Settings
from app.library import Library
from app.models import Models
from app.store import Store


def main():
    root = Path('evaluation/workflow-fixture').resolve()
    settings = Settings(data_dir=root, llm_mode='demo', embedding_backend='hash', rerank_backend='overlap')
    store = Store(root)
    library = Library(store, Models(settings), settings)
    for name, text in [
        ('Fixture-A', '# Method\nGraph alignment uses shared node embeddings.\n\n# Limitations\nThe method requires labeled support examples.'),
        ('Fixture-B', '# Method\nGraph alignment uses domain prompts.\n\n# Limitations\nThe method requires domain-specific feature preprocessing.')]:
        path = root/(name+'.pending')
        path.write_text(text, encoding='utf-8')
        job = store.new_job(); library.ingest(path, name+'.md', job)
        if store.job(job)['status'] != 'done': raise RuntimeError(store.job(job))
    cases = [
        dict(id='synthetic-qa', question='Graph alignment uses what?', mode='qa', paper_titles=['Fixture-A'], gold=[dict(title='Fixture-A',page=1,text='shared node embeddings')]),
        dict(id='synthetic-compare', question='Compare graph alignment methods', mode='compare', paper_titles=['Fixture-A','Fixture-B'], gold=[]),
        dict(id='synthetic-search', question='domain prompts', mode='search', paper_titles=['Fixture-B'], gold=[]),
        dict(id='synthetic-negative', question='zzzxxyquantumfoo', mode='qa', paper_titles=['Fixture-A'], gold=[], expected='abstain')]
    Path('evaluation/stage01-synthetic.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')
    print(f'Synthetic fixture ready: {root}')


if __name__ == '__main__': main()
