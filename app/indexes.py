"""Bounded, revision-aware indexes. Scope is part of every cache key."""
from collections import OrderedDict
import threading

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .parsing import index_text
from .text import tokens


class IndexCache:
    def __init__(self, store, capacity=8):
        self.store, self.capacity = store, capacity
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.builds = 0
        self.hits = 0

    def get(self, paper_ids, signature):
        scope = tuple(sorted(set(paper_ids or [])))
        with self.lock:
            revision = self.store.revision()
            key = (revision, scope, signature)
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key]
            revision, chunks = self.store.snapshot(list(scope))
            key = (revision, scope, signature)
            # Drop old generations, also releasing their vector matrices.
            self.entries = OrderedDict((k, v) for k, v in self.entries.items() if k[0] == revision)
            texts = [index_text(c) for c in chunks]
            corpus = [tokens(t) or ['__empty__'] for t in texts]
            index = None
            if chunks:
                matrix = np.stack([np.frombuffer(c['vector'], dtype='float32') for c in chunks])
                index = faiss.IndexFlatIP(matrix.shape[1])
                index.add(np.ascontiguousarray(matrix))
            entry = dict(chunks=chunks, corpus=corpus, index=index,
                         bm25=BM25Okapi(corpus, epsilon=0.25) if chunks else None)
            self.entries[key] = entry
            self.builds += 1
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
            return entry
