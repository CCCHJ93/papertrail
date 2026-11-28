import hashlib
import threading
import time
from contextvars import ContextVar

import httpx
import numpy as np

from .text import tokens


class ProviderError(RuntimeError):
    pass


class BudgetExceeded(ProviderError):
    pass


class TaskCancelled(RuntimeError):
    pass


class Models:
    def __init__(self, settings):
        self.s = settings
        self._embed = None
        self._rerank = None
        self._lock = threading.Lock()
        self.calls = ContextVar('llm_calls', default=None)
        self.request_budget = ContextVar('request_budget', default=None)

    def post(self, base, path, key, payload):
        if not base or 'YOUR-' in base:
            raise ProviderError('请先在 .env 配置服务地址、模型和 API Key。')
        headers = {'Authorization': f'Bearer {key}'} if key else {}
        try:
            budget = self.request_budget.get()
            timeout = self.s.api_timeout
            if budget is not None:
                timeout = max(0.1, min(timeout, budget['deadline']-time.monotonic()))
            with httpx.Client(timeout=timeout) as client:
                response = client.post(f'{base}/{path}', headers=headers, json=payload)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            # Never return provider response bodies: they may contain secrets.
            raise ProviderError(f'模型服务返回 HTTP {exc.response.status_code}，请检查配置和额度。') from None
        except (httpx.RequestError, ValueError):
            raise ProviderError('模型服务连接失败或响应格式错误，请检查网络和服务配置。') from None

    def _load_embedding(self):
        if self._embed is None:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(self.s.model_threads)
            self._embed = SentenceTransformer(self.s.local_embedding_model, device=self.s.model_device,
                                             trust_remote_code=False)
            self._embed.max_seq_length = self.s.local_max_length

    def chunk_page(self, text):
        if self.s.embedding_backend != 'local':
            from .text import split_page
            return split_page(text, self.s.chunk_size, self.s.chunk_overlap)
        text = text.strip()
        if not text:
            return []
        with self._lock:
            self._load_embedding()
            offsets = self._embed.tokenizer(text, add_special_tokens=False,
                                            return_offsets_mapping=True, verbose=False)['offset_mapping']
        chunks = []
        step = self.s.chunk_tokens - self.s.chunk_token_overlap
        for start in range(0, len(offsets), step):
            end = min(start + self.s.chunk_tokens, len(offsets))
            piece = text[offsets[start][0]:offsets[end - 1][1]].strip()
            if piece:
                chunks.append(piece)
            if end == len(offsets):
                break
        return chunks

    def embeddings(self, texts, is_query=False):
        if not texts:
            return np.empty((0, 512), dtype='float32')
        if self.s.embedding_backend == 'hash':
            vectors = np.zeros((len(texts), 512), dtype='float32')
            for i, text in enumerate(texts):
                for token in tokens(text):
                    digest = hashlib.sha256(token.encode()).digest()
                    vectors[i, int.from_bytes(digest[:4], 'big') % 512] += 1 if digest[4] % 2 else -1
        elif self.s.embedding_backend == 'api':
            batches = []
            for start in range(0, len(texts), 16):
                batch = texts[start:start + 16]
                result = self.post(self.s.embedding_base_url, 'embeddings', self.s.embedding_api_key,
                                   {'model': self.s.embedding_model, 'input': batch})
                try:
                    rows = sorted(result['data'], key=lambda row: row['index'])
                    if [r['index'] for r in rows] != list(range(len(batch))):
                        raise ValueError()
                    batches.extend(row['embedding'] for row in rows)
                except (KeyError, TypeError, ValueError):
                    raise ProviderError('Embedding API 格式应为 data[{index, embedding}]。') from None
            vectors = np.asarray(batches, dtype='float32')
        else:
            with self._lock:
                self._load_embedding()
                prefix = self.s.embedding_query_prefix if is_query else self.s.embedding_document_prefix
                inputs = [prefix + text for text in texts]
                if not is_query:
                    ids = self._embed.tokenizer(inputs, truncation=False, verbose=False)['input_ids']
                    if any(len(row) > self.s.local_max_length for row in ids):
                        raise ProviderError('文献片段及标题/章节超过向量模型输入上限，请减小 CHUNK_TOKENS 后重建索引。')
                vectors = self._embed.encode(inputs, normalize_embeddings=True,
                                             batch_size=16, show_progress_bar=False, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype='float32')
        if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
            raise ProviderError('Embedding 返回的向量数量、维度或数值无效。')
        return np.ascontiguousarray(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12))

    def rerank(self, query, hits):
        if not hits:
            return []
        documents = [f"{h['metadata'].get('section_path', '')}\n{h['text']}".strip()
                     if h.get('metadata') else h['text'] for h in hits]
        if self.s.rerank_backend == 'overlap':
            q = set(tokens(query))
            scores = [len(q & set(tokens(text))) / max(len(q), 1) for text in documents]
        elif self.s.rerank_backend == 'api':
            result = self.post(self.s.rerank_base_url, 'rerank', self.s.rerank_api_key,
                               {'model': self.s.rerank_model, 'query': query,
                                'documents': documents, 'top_n': len(hits)})
            try:
                rows = result['results']
                if sorted(r['index'] for r in rows) != list(range(len(hits))):
                    raise ValueError()
                scores = [0.] * len(hits)
                for row in rows:
                    scores[row['index']] = float(row['relevance_score'])
            except (KeyError, TypeError, ValueError):
                raise ProviderError('Rerank API 格式应为 results[{index, relevance_score}]，包含全部输入。') from None
        else:
            with self._lock:
                if self._rerank is None:
                    import torch
                    from sentence_transformers import CrossEncoder
                    torch.set_num_threads(self.s.model_threads)
                    self._rerank = CrossEncoder(self.s.local_rerank_model, device=self.s.model_device,
                                               max_length=self.s.local_max_length, trust_remote_code=False)
                scores = self._rerank.predict([(query, text) for text in documents], batch_size=8,
                                             show_progress_bar=False, convert_to_numpy=True)
        if not np.isfinite(scores).all():
            raise ProviderError('Reranker 返回无效分数。')
        scored = [dict(h, rerank_score=float(score)) for h, score in zip(hits, scores)]
        if self.s.rerank_backend == 'local':
            max_rrf = max((h.get('score', 0.0) for h in scored), default=1.0) or 1.0
            return sorted(
                scored,
                key=lambda h: (0.82 * (h.get('score', 0.0) / max_rrf) + 0.18 * h['rerank_score'], h['rerank_score']),
                reverse=True,
            )
        return sorted(scored, key=lambda h: (h['rerank_score'], h['score']), reverse=True)

    def structured(self, messages, schema, max_tokens=2048, use_verifier=False):
        instruction = {'role': 'system', 'content': '仅输出符合以下 JSON Schema 的 JSON，不添加代码围栏。\n' +
                       __import__('json').dumps(schema.model_json_schema(), ensure_ascii=False)}
        raw = self.chat([instruction, *messages], json_mode=True, max_tokens=max_tokens, use_verifier=use_verifier)
        try:
            return schema.model_validate_json(raw)
        except ValueError:
            raise ProviderError('模型结构化输出不符合约定。') from None

    def chat_tools(self, messages, tools, tool_choice='auto', max_tokens=1024):
        """Native OpenAI-compatible Function Calling (supports parallel tool_calls)."""
        if not self.s.llm_api_key or not self.s.llm_model or 'YOUR-' in self.s.llm_model:
            raise ProviderError('请配置 LLM_API_KEY 和 LLM_MODEL。')
        limit = min(max_tokens, self.s.llm_max_tokens)
        payload = {
            'model': self.s.llm_model,
            'messages': messages,
            'tools': tools,
            'tool_choice': tool_choice,
            'temperature': 0,
            'max_tokens': limit,
        }
        if self.s.llm_thinking != 'default':
            payload['thinking'] = {'type': self.s.llm_thinking}
        budget = self.request_budget.get()
        if budget is not None:
            budget['check_cancel']()
            if (budget['calls'] >= budget['max_calls'] or time.monotonic() >= budget['deadline']
                    or budget['tokens'] >= budget['max_tokens']):
                raise BudgetExceeded('本次调研的模型调用、时间或 token 预算已用尽。')
            budget['calls'] += 1
            payload['max_tokens'] = min(limit, max(1, budget['max_tokens'] - budget['tokens']))
        result = self.post(self.s.llm_base_url, 'chat/completions', self.s.llm_api_key, payload)
        if budget is not None:
            usage = result.get('usage', {})
            budget['tokens'] += int(usage.get('total_tokens') or payload['max_tokens'])
            budget['check_cancel']()
        calls = self.calls.get()
        if calls is not None:
            usage = result.get('usage', {})
            calls.append({k: usage[k] for k in ['prompt_tokens', 'completion_tokens', 'total_tokens',
                                                'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'] if k in usage})
        try:
            choice = result['choices'][0]
            msg = choice['message']
            raw_calls = msg.get('tool_calls') or []
            parsed_calls = []
            for tc in raw_calls:
                fn = tc.get('function') or {}
                args_raw = fn.get('arguments') or '{}'
                args = __import__('json').loads(args_raw) if isinstance(args_raw, str) else args_raw
                if not isinstance(args, dict):
                    raise ValueError('Tool arguments must be a JSON object')
                parsed_calls.append({
                    'id': tc.get('id') or f'call_{len(parsed_calls) + 1}',
                    'name': fn['name'],
                    'arguments': args,
                })
            assistant_msg = {'role': 'assistant', 'content': msg.get('content') or ''}
            if raw_calls:
                assistant_msg['tool_calls'] = raw_calls
            return {
                'content': msg.get('content') or '',
                'tool_calls': parsed_calls,
                'finish_reason': choice.get('finish_reason'),
                'assistant_message': assistant_msg,
            }
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError('Function Calling API 未返回有效 message 或 tool_calls。') from None

    def chat(self, messages, json_mode=False, max_tokens=None, use_verifier=False):
        base_url = (self.s.verifier_base_url or self.s.llm_base_url) if use_verifier else self.s.llm_base_url
        api_key = (self.s.verifier_api_key or self.s.llm_api_key) if use_verifier else self.s.llm_api_key
        model_name = (self.s.verifier_model or self.s.llm_model) if use_verifier else self.s.llm_model
        if not (api_key or (use_verifier and self.s.verifier_base_url)) or not model_name or 'YOUR-' in model_name:
            raise ProviderError('请配置 LLM_API_KEY 和 LLM_MODEL。')
        limit = min(max_tokens or (384 if json_mode else self.s.llm_max_tokens), self.s.llm_max_tokens)
        if limit < 1:
            raise ValueError('输出预算必须为正数。')
        payload = {'model': model_name, 'messages': messages, 'temperature': 0, 'max_tokens': limit}
        if self.s.llm_thinking != 'default' and not (use_verifier and self.s.verifier_base_url):
            payload['thinking'] = {'type': self.s.llm_thinking}
        if json_mode:
            payload['response_format'] = {'type': 'json_object'}
        # Never return a truncated conclusion. Retry generation once with a
        # concise format, keeping the configured budget and citation rules.
        for attempt in range(1 if json_mode else 2):
            budget = self.request_budget.get()
            if budget is not None:
                budget['check_cancel']()
                if (budget['calls'] >= budget['max_calls'] or time.monotonic() >= budget['deadline']
                        or budget['tokens'] >= budget['max_tokens']):
                    raise BudgetExceeded('本次调研的模型调用、时间或 token 预算已用尽。')
                budget['calls'] += 1
                payload['max_tokens'] = min(limit, max(1, budget['max_tokens']-budget['tokens']))
            result = self.post(base_url, 'chat/completions', api_key, payload)
            if budget is not None:
                usage = result.get('usage', {})
                # Reserve a conservative amount when a provider omits usage.
                budget['tokens'] += int(usage.get('total_tokens') or payload['max_tokens'])
                budget['check_cancel']()
            calls = self.calls.get()
            if calls is not None:
                usage = result.get('usage', {})
                calls.append({k: usage[k] for k in ['prompt_tokens', 'completion_tokens', 'total_tokens',
                                                  'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'] if k in usage})
            try:
                choice = result['choices'][0]
                if choice.get('finish_reason') == 'length':
                    if not json_mode and attempt == 0:
                        payload['messages'] = [*messages, {
                            'role': 'system',
                            'content': '请重新生成一份完整且简短的回答。保留原有证据与引用规则，'
                                       '优先回答用户问题，不复述长段原文。对比时每个维度每篇只写一句，'
                                       '缺少证据的维度简短标注证据不足。控制篇幅，确保结论完整。'
                        }]
                        continue
                    raise ProviderError('模型输出仍达到长度上限，请缩小问题范围或调高 LLM_MAX_TOKENS。'
                                        if not json_mode else '任务路由输出达到长度上限。')
                content = choice['message']['content']
                if not isinstance(content, str) or not content.strip():
                    raise ValueError()
                return content
            except (KeyError, IndexError, TypeError, ValueError):
                raise ProviderError('Chat API 未返回有效 message.content。') from None
