"""Unified Tool Registry supporting OpenAI Function Calling & MCP Protocol."""
import re
import xml.etree.ElementTree as ET
import httpx
from pydantic import Field
from .schemas import Contract


class ToolArgs(Contract):
    name: str
    paper_id: str = ''
    query: str = Field(default='', max_length=3000)
    english_keywords: str = Field(default='', max_length=1000)
    chunk_id: str | None = None
    top_k: int = Field(default=4, ge=1, le=12)


def search_arxiv_api(query: str, max_results: int = 5, timeout: float = 10.0) -> list[dict]:
    """Query public arXiv Atom API for external related paper discovery."""
    q = (query or '').strip()
    if not q:
        raise ValueError('arXiv 检索词不能为空。')
    max_results = max(1, min(int(max_results), 10))
    url = 'https://export.arxiv.org/api/query'
    params = {'search_query': f'all:{q}', 'start': 0, 'max_results': max_results}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            xml_text = resp.text
    except httpx.HTTPError as exc:
        raise ValueError(f'arXiv 检索请求失败：{type(exc).__name__}') from None
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    root = ET.fromstring(xml_text)
    entries = []
    for entry in root.findall('atom:entry', ns):
        raw_id = (entry.findtext('atom:id', default='', namespaces=ns) or '').strip()
        arxiv_id = raw_id.rsplit('/abs/', 1)[-1] if '/abs/' in raw_id else raw_id
        title = re.sub(r'\s+', ' ', entry.findtext('atom:title', default='', namespaces=ns)).strip()
        summary = re.sub(r'\s+', ' ', entry.findtext('atom:summary', default='', namespaces=ns)).strip()
        published = (entry.findtext('atom:published', default='', namespaces=ns) or '')[:10]
        authors = [a.findtext('atom:name', default='', namespaces=ns).strip()
                   for a in entry.findall('atom:author', ns)]
        entries.append({
            'id': f'arxiv:{arxiv_id}',
            'arxiv_id': arxiv_id,
            'title': title,
            'authors': authors[:6],
            'published': published,
            'summary': summary[:1200],
            'pdf_url': f'https://arxiv.org/pdf/{arxiv_id}.pdf' if arxiv_id else '',
            'source': 'arxiv_external',
        })
    return entries


def build_paper_outline(library, paper_id: str) -> list[dict]:
    """Extract ordered section outline and table indicators for a single paper."""
    chunks = library.store.chunks([paper_id])
    sections = {}
    order = []
    for c in chunks:
        meta = c.get('metadata') or {}
        sec = meta.get('section_path') or '未识别章节'
        sec_id = meta.get('section_id') or sec
        if sec_id not in sections:
            sections[sec_id] = {
                'id': c['id'],
                'paper_id': paper_id,
                'section_id': sec_id,
                'section_path': sec,
                'page_start': c['page'],
                'page_end': c['page'],
                'chunk_count': 0,
                'has_table': False,
                'anchor_chunk_id': c['id'],
                'content_type': meta.get('content_type', 'body'),
            }
            order.append(sec_id)
        item = sections[sec_id]
        item['page_end'] = max(item['page_end'], c['page'])
        item['chunk_count'] += 1
        if meta.get('content_type') == 'table_raw' or re.search(r'\btable\s+\d+|表\s*\d+', c['text'], re.I):
            item['has_table'] = True
    return [sections[k] for k in order]


class ResearchTools:
    names = {
        'get_paper_outline',
        'search_passages',
        'read_section',
        'read_neighbors',
        'read_table',
        'search_arxiv',
    }

    def __init__(self, library, paper_ids, allow_external=False):
        self.library = library
        self.paper_ids = frozenset(paper_ids)
        self.allow_external = allow_external

    def call(self, value):
        args = ToolArgs.model_validate(value)
        if args.name not in self.names:
            raise ValueError('工具或文献超出本次调研范围。')
        if args.name == 'search_arxiv':
            if not self.allow_external:
                raise ValueError('当前任务未启用外部文献检索工具。')
            q = f'{args.query} {args.english_keywords}'.strip()
            return search_arxiv_api(q, max_results=min(args.top_k, 5))
        if args.paper_id not in self.paper_ids:
            raise ValueError('工具或文献超出本次调研范围。')
        if not self.library.store.paper(args.paper_id):
            raise ValueError('文献已被删除或被新版本替代。')
        if args.name == 'get_paper_outline':
            outline = build_paper_outline(self.library, args.paper_id)
            paper = self.library.store.paper(args.paper_id)
            lines = [f"- [{s['section_path']}] (p.{s['page_start']}-{s['page_end']}, chunks={s['chunk_count']}"
                     f"{', 含表格' if s['has_table'] else ''}, anchor_chunk_id={s['anchor_chunk_id']})"
                     for s in outline if s['content_type'] != 'reference']
            return [{
                'id': f'outline:{args.paper_id}',
                'paper_id': args.paper_id,
                'title': paper['title'] if paper else args.paper_id,
                'page': 1,
                'text': '章节目录大纲：\n' + ('\n'.join(lines) or '未识别到显式章节标题'),
                'metadata': {'content_type': 'outline', 'section_path': 'Outline'},
                'outline': outline,
            }]
        if args.name == 'search_passages':
            merged_query = f'{args.query}\n{args.english_keywords}'.strip() if args.english_keywords else args.query
            return self.library.search(merged_query, [args.paper_id], top_k=args.top_k)
        if not args.chunk_id:
            raise ValueError('阅读工具需要片段 ID。')
        if args.name == 'read_section':
            return self.library.read_section(args.chunk_id, [args.paper_id], max_chars=8000)['chunks']
        if args.name == 'read_neighbors':
            return self.library.read_neighbors(args.chunk_id, [args.paper_id], radius=1)['chunks']
        # A raw table and nearby caption/notes, never invented cell structure.
        chunks = self.library.read_neighbors(args.chunk_id, [args.paper_id], radius=2, max_chars=10000)['chunks']
        return [c for c in chunks if c.get('metadata', {}).get('content_type') == 'table_raw'
                or re.search(r'table\s+\d|accuracy|metric|表\s*\d|指标', c['text'], re.I)]

    def openai_schemas(self, include_finish=True) -> list[dict]:
        """Export OpenAI Function Calling tool schemas for autonomous LLM agent loop."""
        valid_ids = sorted(self.paper_ids)
        tools = [
            {
                'type': 'function',
                'function': {
                    'name': 'get_paper_outline',
                    'description': '获取指定论文的章节结构目录（页码范围、是否含实验表格及锚点 chunk_id），建议在深入阅读前调用以定位章节。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'paper_id': {'type': 'string', 'enum': valid_ids, 'description': '目标文献 ID'},
                        },
                        'required': ['paper_id'],
                        'additionalProperties': False,
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'search_passages',
                    'description': '在指定文献内执行 BM25 + 稠密向量 + CrossEncoder 重排混合检索。针对英文论文请务必同时填写 english_keywords 以消除跨语种词法鸿沟。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'paper_id': {'type': 'string', 'enum': valid_ids, 'description': '目标文献 ID'},
                            'query': {'type': 'string', 'description': '检索问题或核心概念描述'},
                            'english_keywords': {'type': 'string', 'description': '对应的英文学术术语、方法缩写全称或章节关键词'},
                            'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 8, 'default': 4},
                        },
                        'required': ['paper_id', 'query'],
                        'additionalProperties': False,
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'read_section',
                    'description': '根据已知片段 chunk_id 展开精读其所属完整章节上下文。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'paper_id': {'type': 'string', 'enum': valid_ids},
                            'chunk_id': {'type': 'string', 'description': '来自目录锚点或检索命中结果的 chunk_id'},
                        },
                        'required': ['paper_id', 'chunk_id'],
                        'additionalProperties': False,
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'read_table',
                    'description': '围绕指定 chunk_id 读取实验结果三线表原文、表头及附近指标说明。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'paper_id': {'type': 'string', 'enum': valid_ids},
                            'chunk_id': {'type': 'string', 'description': '表格所在或邻近片段的 chunk_id'},
                        },
                        'required': ['paper_id', 'chunk_id'],
                        'additionalProperties': False,
                    },
                },
            },
        ]
        if self.allow_external:
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'search_arxiv',
                    'description': '检索外部 arXiv 公开学术库以补充相关工作背景（仅作参考线索，不作为本地文献事实证据）。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'query': {'type': 'string', 'description': '英文学术检索词或论文标题'},
                            'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 5, 'default': 3},
                        },
                        'required': ['query'],
                        'additionalProperties': False,
                    },
                },
            })
        if include_finish:
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'finish_collection',
                    'description': '当各目标论文与调研维度的关键原文证据已收集充分时调用，结束检索阶段并进入报告撰写与核验。',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'summary_note': {'type': 'string', 'description': '简述已收集到的证据覆盖情况或仍缺失的维度'},
                        },
                        'required': [],
                        'additionalProperties': False,
                    },
                },
            })
        return tools
