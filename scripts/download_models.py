"""Download pinned model data only; no remote Python code or API keys."""
import hashlib
import json
from pathlib import Path

import requests

from app.config import ROOT

MODELS = [
    ('intfloat/multilingual-e5-small', '614241f622f53c4eeff9890bdc4f31cfecc418b3', 'multilingual-e5-small'),
    ('BAAI/bge-reranker-base', '2cfc18c9415c912f9d8155881c133215df768a70', 'bge-reranker-base'),
]


def main():
    manifest = []
    for repo, revision, folder in MODELS:
        response = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}', timeout=60)
        response.raise_for_status()
        files = [f['rfilename'] for f in response.json()['siblings']
                 if (f['rfilename'].endswith(('.json', '.txt', '.model', '.safetensors')) and
                     (('/' not in f['rfilename']) or f['rfilename'].startswith('1_Pooling/')))]
        target = ROOT / 'models' / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.stat().st_size:
                print(f'Cached: {folder}/{name}', flush=True)
                continue
            print(f'Downloading: {folder}/{name}', flush=True)
            with requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', stream=True,
                              timeout=(30, 120)) as download:
                download.raise_for_status()
                partial = destination.with_name(destination.name + '.part')
                with partial.open('wb') as output:
                    for block in download.iter_content(1024 * 1024):
                        output.write(block)
                partial.replace(destination)
        checksums = {}
        for name in files:
            with (target / name).open('rb') as stream:
                checksums[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest.append({'repo': repo, 'revision': revision, 'directory': folder, 'sha256': checksums})
    (ROOT / 'models/manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Pinned model snapshots downloaded.', flush=True)


if __name__ == '__main__':
    main()
