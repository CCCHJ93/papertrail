import hashlib
import logging
from pathlib import Path
from uuid import uuid4

import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from .models import ProviderError
from .text import split_page, tokens

log = logging.getLogger(__name__)


class Library:
    def __init__(self, store, models, settings):
        self.store, self.models, self.s = store, models, settings

    @staticmethod
    def parse_pages(path, filename):
        if filename.lower().endswith('.pdf'):
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise ValueError('暂不支持加密 PDF，请先解密。')
            if len(reader.pages) > 500:
                raise ValueError('单篇文献最多支持 500 页。')
            pages = [p.extract_text(extraction_mode='layout') or '' for p in reader.pages]
            metadata_title = str((reader.metadata or {}).get('/Title', '')).strip()
            title = metadata_title[:200] if metadata_title else Path(filename).stem[:200]
        else:
            pages = [path.read_text(encoding='utf-8-sig')]
            title = Path(filename).stem[:200]
        return pages, title

    def ingest(self, path: Path, filename: str, job_id: str):
        saved_path = None
        try:
            self.store.update_job(job_id, 'running', '解析文献并构建索引')
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            # One writer prevents duplicate imports and an ingestion/rebuild race.
            with self.store.write_lock:
                existing = self.store.by_sha(sha)
                if existing:
                    archived = self.store.paper(existing, include_archived=True)['archived']
                    self.store.set_archived(existing, False)
                    self.store.update_job(job_id, 'done', '已恢复该文献' if archived else '该文献已存在', existing)
                    return
                paper_id = uuid4().hex
                pages, title = self.parse_pages(path, filename)
                chunks = [{'id': uuid4().hex, 'paper_id': paper_id, 'page': i + 1, 'text': text}
                          for i, page in enumerate(pages)
                          for text in self.models.chunk_page(page)]
                if not chunks:
                    raise ValueError('没有提取到正文。扫描 PDF 需要 OCR，本版暂未集成。')
                if len(chunks) > 6000:
                    raise ValueError('文献分块过多，请拆分后导入。')
                self.store.update_job(job_id, 'running', f'生成 {len(chunks)} 个片段的向量')
                existing_chunks = self.store.chunks()
                if any(c['signature'] != self.s.embedding_signature for c in existing_chunks):
                    raise ValueError('向量模型配置已变化，请先重建索引。')
                vectors = self.models.embeddings([c['text'] for c in chunks])
                if existing_chunks and len(existing_chunks[0]['vector']) // 4 != vectors.shape[1]:
                    raise ValueError('向量维度变化，请检查模型配置并重建索引。')
                extension = '.pdf' if filename.lower().endswith('.pdf') else '.txt'
                saved_path = self.store.root / 'uploads' / f'{paper_id}{extension}'
                path.replace(saved_path)
                self.store.add_paper({'id': paper_id, 'title': title, 'filename': filename,
                                      'sha': sha, 'pages': len(pages)}, chunks, vectors, self.s.embedding_signature)
                self.store.update_job(job_id, 'done', f'完成：{len(pages)} 页，{len(chunks)} 个片段', paper_id)
        except (ValueError, ProviderError) as exc:
            if saved_path:
                saved_path.unlink(missing_ok=True)
            self.store.update_job(job_id, 'failed', str(exc))
        except Exception:
            if saved_path:
                saved_path.unlink(missing_ok=True)
            log.exception('Document ingestion failed')
            self.store.update_job(job_id, 'failed', '文献解析失败，请检查文件格式，详细信息见服务日志。')
        finally:
            path.unlink(missing_ok=True)

    def rebuild(self, job_id):
        try:
            self.store.update_job(job_id, 'running', '重建向量索引')
            with self.store.write_lock:
                chunks = []
                papers = self.store.papers() + self.store.papers(archived=True)
                for paper in papers:
                    extension = '.pdf' if paper['filename'].lower().endswith('.pdf') else '.txt'
                    pages, _ = self.parse_pages(self.store.root / 'uploads' / (paper['id'] + extension), paper['filename'])
                    chunks.extend({'id': uuid4().hex, 'paper_id': paper['id'], 'page': i + 1, 'text': text}
                                  for i, page in enumerate(pages) for text in self.models.chunk_page(page))
                if chunks:
                    vectors = self.models.embeddings([c['text'] for c in chunks])
                    with self.store.db() as db:
                        db.execute('DELETE FROM chunks')
                        db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?)',
                                       [(c['id'], c['paper_id'], c['page'], c['text'], v.tobytes(), self.s.embedding_signature)
                                        for c, v in zip(chunks, vectors)])
            self.store.update_job(job_id, 'done', f'完成：{len(chunks)} 个片段')
        except ProviderError as exc:
            self.store.update_job(job_id, 'failed', str(exc))
        except Exception:
            log.exception('Rebuild failed')
            self.store.update_job(job_id, 'failed', '重建失败，原索引已保留，请检查服务日志。')

    def search(self, query, paper_ids=None, top_k=6, mode='hybrid', rerank=True):
        if mode not in {'bm25', 'vector', 'hybrid'}:
            raise ValueError('未知检索模式。')
        chunks = self.store.chunks(paper_ids)
        if not chunks:
            return []
        query_tokens = tokens(query)
        if not query_tokens:
            return []
        corpus_tokens = [tokens(c['text']) or ['__empty__'] for c in chunks]
        ranks = []
        if mode in {'bm25', 'hybrid'}:
            scores = BM25Okapi(corpus_tokens, epsilon=0.25).get_scores(query_tokens)
            # BM25 can score every match as zero/negative in tiny corpora. Retain
            # matching candidates, but exclude documents with no lexical evidence.
            candidates = [i for i, ts in enumerate(corpus_tokens) if set(ts) & set(query_tokens)]
            ranks.append(sorted(candidates, key=lambda i: float(scores[i]), reverse=True)[:20])
        if mode in {'vector', 'hybrid'}:
            if any(c['signature'] != self.s.embedding_signature for c in chunks):
                raise ValueError('向量模型配置已变化，请点击重建索引。')
            matrix = np.stack([np.frombuffer(c['vector'], dtype='float32') for c in chunks])
            query_vector = self.models.embeddings([query], is_query=True)
            if matrix.shape[1] != query_vector.shape[1]:
                raise ValueError('查询向量与索引维度不一致，请重建索引。')
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(np.ascontiguousarray(matrix))
            distances, indices = index.search(query_vector, min(20, len(chunks)))
            vector_rank = [int(i) for i, distance in zip(indices[0], distances[0])
                           if i >= 0 and (self.s.embedding_backend != 'hash' or
                                          (distance > 0 and set(corpus_tokens[i]) & set(query_tokens)))]
            ranks.append(vector_rank)
        fused = {}
        for rank in ranks:
            for position, i in enumerate(rank):
                fused[i] = fused.get(i, 0.) + 1 / (60 + position + 1)
        hits = [{k: v for k, v in chunks[i].items() if k not in {'vector', 'signature'}} |
                {'score': score} for i, score in sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:40]]
        if rerank:
            hits = self.models.rerank(query, hits)
        return hits[:top_k]
