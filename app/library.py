import hashlib
import logging
import re
from pathlib import Path
from uuid import uuid4


from .models import ProviderError
from .text import tokens
from .parsing import parse_pages, make_chunks, index_text
from .indexes import IndexCache

log = logging.getLogger(__name__)


class Library:
    def __init__(self, store, models, settings):
        self.store, self.models, self.s = store, models, settings
        self.indexes = IndexCache(store)

    parse_pages = staticmethod(parse_pages)

    def build_chunks(self, pages, paper_id, version):
        return make_chunks(pages, paper_id, version, self.models.chunk_page)

    def ingest(self, path: Path, filename: str, job_id: str, version_of=None):
        saved_path = None
        try:
            self.store.update_job(job_id, 'running', '解析文献并构建索引')
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            # One writer prevents duplicate imports and an ingestion/rebuild race.
            with self.store.write_lock:
                existing = self.store.by_sha(sha)
                if existing:
                    if version_of and existing != version_of:
                        raise ValueError('该内容已存在于其他文献或历史版本，不能重复创建版本。')
                    if not self.store.paper(existing, include_archived=True)['is_current']:
                        raise ValueError('该内容是已被替代的历史版本，请上传新内容或查看版本历史。')
                    archived = self.store.paper(existing, include_archived=True)['archived']
                    self.store.set_archived(existing, False)
                    self.store.update_job(job_id, 'done', '已恢复该文献' if archived else '该文献已存在', existing)
                    return
                paper_id = uuid4().hex
                pages, title = self.parse_pages(path, filename)
                chunks = self.build_chunks(pages, paper_id, sha)
                if not chunks:
                    raise ValueError('没有提取到正文。扫描 PDF 需要 OCR，本版暂未集成。')
                if len(chunks) > 6000:
                    raise ValueError('文献分块过多，请拆分后导入。')
                self.store.update_job(job_id, 'running', f'生成 {len(chunks)} 个片段的向量')
                existing_chunks = self.store.chunks()
                if any(c['signature'] != self.s.embedding_signature for c in existing_chunks):
                    raise ValueError('向量模型配置已变化，请先重建索引。')
                vectors = self.models.embeddings([index_text(c, title) for c in chunks])
                if existing_chunks and len(existing_chunks[0]['vector']) // 4 != vectors.shape[1]:
                    raise ValueError('向量维度变化，请检查模型配置并重建索引。')
                extension = '.pdf' if filename.lower().endswith('.pdf') else '.txt'
                saved_path = self.store.root / 'uploads' / f'{paper_id}{extension}'
                path.replace(saved_path)
                self.store.add_paper({'id': paper_id, 'title': title, 'filename': filename,
                                      'sha': sha, 'pages': len(pages)}, chunks, vectors, self.s.embedding_signature, version_of)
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
                papers = self.store.all_papers()
                for paper in papers:
                    extension = '.pdf' if paper['filename'].lower().endswith('.pdf') else '.txt'
                    pages, _ = self.parse_pages(self.store.root / 'uploads' / (paper['id'] + extension), paper['filename'])
                    built = self.build_chunks(pages, paper['id'], paper['sha'])
                    for c in built:
                        c['title'] = paper['title']
                    chunks.extend(built)
                vectors = (self.models.embeddings([index_text(c) for c in chunks])
                           if chunks else [])
                with self.store.db() as db:
                    db.execute('DELETE FROM chunks')
                    self.store.insert_chunks(db, chunks, vectors, self.s.embedding_signature)
            self.store.update_job(job_id, 'done', f'完成：{len(chunks)} 个片段')
        except ProviderError as exc:
            self.store.update_job(job_id, 'failed', str(exc))
        except Exception:
            log.exception('Rebuild failed')
            self.store.update_job(job_id, 'failed', '重建失败，原索引已保留，请检查服务日志。')

    def search(self, query, paper_ids=None, top_k=6, mode='hybrid', rerank=True):
        if mode not in {'bm25', 'vector', 'hybrid'}:
            raise ValueError('未知检索模式。')
        cached = self.indexes.get(paper_ids, self.s.embedding_signature)
        chunks = cached['chunks']
        if not chunks:
            return []
        query_tokens = tokens(query)
        if not query_tokens:
            return []
        corpus_tokens = cached['corpus']
        ranks = []
        if mode in {'bm25', 'hybrid'}:
            scores = cached['bm25'].get_scores(query_tokens)
            # BM25 can score every match as zero/negative in tiny corpora. Retain
            # matching candidates, but exclude documents with no lexical evidence.
            candidates = [i for i, ts in enumerate(corpus_tokens) if set(ts) & set(query_tokens)]
            ranks.append(sorted(candidates, key=lambda i: float(scores[i]), reverse=True)[:20])
        if mode in {'vector', 'hybrid'}:
            if any(c['signature'] != self.s.embedding_signature for c in chunks):
                raise ValueError('向量模型配置已变化，请点击重建索引。')
            query_vector = self.models.embeddings([query], is_query=True)
            index = cached['index']
            if index.d != query_vector.shape[1]:
                raise ValueError('查询向量与索引维度不一致，请重建索引。')
            distances, indices = index.search(query_vector, min(20, len(chunks)))
            vector_rank = [int(i) for i, distance in zip(indices[0], distances[0])
                           if i >= 0 and (self.s.embedding_backend != 'hash' or
                                          (distance > 0 and set(corpus_tokens[i]) & set(query_tokens)))]
            ranks.append(vector_rank)
        fused = {}
        for rank in ranks:
            for position, i in enumerate(rank):
                fused[i] = fused.get(i, 0.) + 1 / (60 + position + 1)
        rerank_pool = 16 if (rerank and self.s.rerank_backend == 'local') else 40
        hits = [{k: v for k, v in chunks[i].items() if k not in {'vector', 'signature'}} |
                {'score': score} for i, score in sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:rerank_pool]]
        if rerank:
            hits = self.models.rerank(query, hits)
        # References remain searchable; demote them only for content questions.
        if not re.search(r'参考文献|引用了|references?|bibliography|cited', query, re.I):
            hits.sort(key=lambda h: h.get('metadata', {}).get('content_type') == 'reference')
        return hits[:top_k]

    def read_neighbors(self, chunk_id, paper_ids=None, radius=1, max_chars=6000):
        if not 0 <= radius <= 2 or not 1 <= max_chars <= 16000:
            raise ValueError('上下文参数超出范围。')
        chunks = self.store.chunks(paper_ids)
        target = next((c for c in chunks if c['id'] == chunk_id), None)
        if target is None:
            raise ValueError('片段不存在或不在当前文献范围。')
        same = [c for c in chunks if c['paper_id'] == target['paper_id']]
        pos = next(i for i, c in enumerate(same) if c['id'] == chunk_id)
        selected = same[max(0, pos-radius):pos+radius+1]
        return self._context(selected, max_chars)

    def read_section(self, chunk_id, paper_ids=None, max_chars=12000):
        if not 1 <= max_chars <= 16000:
            raise ValueError('上下文参数超出范围。')
        chunks = self.store.chunks(paper_ids)
        target = next((c for c in chunks if c['id'] == chunk_id), None)
        if target is None:
            raise ValueError('片段不存在或不在当前文献范围。')
        section = target['metadata'].get('section_id')
        selected = [c for c in chunks if c['paper_id'] == target['paper_id'] and
                    (c['metadata'].get('section_id') == section if section else c['id'] == chunk_id)]
        return self._context(selected, max_chars)

    @staticmethod
    def _context(chunks, max_chars):
        output, used, seen = [], 0, set()
        truncated = False
        for c in chunks:
            text = c['text']
            if text in seen:
                continue
            seen.add(text)
            if used >= max_chars:
                truncated = True
                break
            item = {k: v for k, v in c.items() if k not in {'vector', 'signature'}}
            item['text'] = text[:max_chars-used]
            truncated |= len(item['text']) < len(text)
            # Keep source metadata, but explicitly identify a shortened excerpt.
            item['excerpt_truncated'] = len(item['text']) < len(text)
            used += len(item['text'])
            output.append(item)
        return {'chunks': output, 'truncated': truncated, 'characters': used}

    def expand_evidence(self, hits, max_chars=18000):
        # Seed evidence keeps priority. Add bounded context after all seeds.
        output, seen, used = [], set(), 0
        candidates = list(hits)
        for hit in hits:
            if not hit.get('metadata'):
                continue
            context = self.read_neighbors(hit['id'], [hit['paper_id']])
            for c in context['chunks']:
                if (c['metadata'].get('section_id') == hit.get('metadata', {}).get('section_id')
                        and c['metadata'].get('content_type') != 'reference'):
                    candidates.append(c)
        for hit in candidates:
            if hit['id'] in seen:
                continue
            if used + len(hit['text']) > max_chars:
                continue
            seen.add(hit['id'])
            output.append(hit)
            used += len(hit['text'])
        return output
