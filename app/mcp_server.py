"""Model Context Protocol (MCP) JSON-RPC 2.0 Server (Streamable HTTP + stdio)."""
import json
import sys
from typing import Any

from .config import Settings
from .library import Library
from .models import Models, ProviderError
from .store import Store
from .tools import ResearchTools, build_paper_outline, search_arxiv_api

MCP_PROTOCOL_VERSION = '2024-11-05'


class MCPServer:
    """Spec-compliant MCP Server exposing PaperTrail knowledge base & academic tools."""

    def __init__(self, library: Library, settings: Settings):
        self.library = library
        self.settings = settings

    def tool_definitions(self) -> list[dict[str, Any]]:
        tools = [
            {
                'name': 'list_library_papers',
                'description': '列出当前本地科研文献库中的所有有效论文元数据（paper_id、标题、页数、SHA版本）。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {},
                    'additionalProperties': False,
                },
            },
            {
                'name': 'get_paper_outline',
                'description': '读取指定本地论文的章节结构大纲、页码分布、是否包含实验表格及章节锚点 chunk_id。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'paper_id': {'type': 'string', 'description': '本地文献 ID'},
                    },
                    'required': ['paper_id'],
                    'additionalProperties': False,
                },
            },
            {
                'name': 'search_passages',
                'description': '在本地文献库执行 BM25 + FAISS 向量 + Reranker 混合检索，支持中英双语关键词扩展。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'query': {'type': 'string', 'description': '检索问题或关键词'},
                        'english_keywords': {'type': 'string', 'description': '补充的英文学术术语或缩写全称'},
                        'paper_id': {'type': 'string', 'description': '可选：限定单篇文献 ID；留空则检索全部有效文献'},
                        'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 12, 'default': 6},
                    },
                    'required': ['query'],
                    'additionalProperties': False,
                },
            },
            {
                'name': 'read_section',
                'description': '按 paper_id 与 chunk_id 读取对应章节的完整上下文原文。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'paper_id': {'type': 'string'},
                        'chunk_id': {'type': 'string'},
                    },
                    'required': ['paper_id', 'chunk_id'],
                    'additionalProperties': False,
                },
            },
            {
                'name': 'read_table',
                'description': '读取指定片段附近的实验结果表格原文与表注指标说明。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'paper_id': {'type': 'string'},
                        'chunk_id': {'type': 'string'},
                    },
                    'required': ['paper_id', 'chunk_id'],
                    'additionalProperties': False,
                },
            },
        ]
        if self.settings.allow_external_search:
            tools.append({
                'name': 'search_arxiv',
                'description': '通过公开 arXiv API 搜索外部学术论文元数据、摘要与 PDF 链接。',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'query': {'type': 'string', 'description': 'arXiv 英文检索词或论文标题'},
                        'max_results': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 5},
                    },
                    'required': ['query'],
                    'additionalProperties': False,
                },
            })
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(arguments or {})
        try:
            if name == 'list_library_papers':
                papers = self.library.store.papers()
                data = [{'paper_id': p['id'], 'title': p['title'], 'pages': p['pages'],
                         'version': p.get('version_number', 1)} for p in papers]
            elif name == 'get_paper_outline':
                pid = str(args.get('paper_id', ''))
                if not self.library.store.paper(pid):
                    raise ValueError('指定文献不存在或已归档。')
                data = build_paper_outline(self.library, pid)
            elif name == 'search_passages':
                q = str(args.get('query', '')).strip()
                en = str(args.get('english_keywords', '')).strip()
                merged = f'{q}\n{en}'.strip() if en else q
                pid = str(args.get('paper_id', '')).strip()
                scope = [pid] if pid else []
                if pid and not self.library.store.paper(pid):
                    raise ValueError('指定文献不存在或已归档。')
                top_k = max(1, min(int(args.get('top_k', 6)), 12))
                data = self.library.search(merged, scope, top_k=top_k)
            elif name in {'read_section', 'read_table'}:
                pid = str(args.get('paper_id', '')).strip()
                cid = str(args.get('chunk_id', '')).strip()
                dispatcher = ResearchTools(self.library, [pid])
                data = dispatcher.call({'name': name, 'paper_id': pid, 'chunk_id': cid})
            elif name == 'search_arxiv':
                if not self.settings.allow_external_search:
                    raise ValueError('外部 arXiv 检索已禁用。')
                data = search_arxiv_api(str(args.get('query', '')), int(args.get('max_results', 5)))
            else:
                raise ValueError(f'未知 MCP 工具：{name}')
            return {
                'content': [{'type': 'text', 'text': json.dumps(data, ensure_ascii=False)}],
                'isError': False,
            }
        except (ValueError, ProviderError, TypeError) as exc:
            return {
                'content': [{'type': 'text', 'text': str(exc)}],
                'isError': True,
            }

    def handle_rpc(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message. Returns None for notifications."""
        if not isinstance(payload, dict) or payload.get('jsonrpc') != '2.0':
            return {'jsonrpc': '2.0', 'id': payload.get('id') if isinstance(payload, dict) else None,
                    'error': {'code': -32600, 'message': 'Invalid JSON-RPC 2.0 Request'}}
        method = payload.get('method', '')
        req_id = payload.get('id')
        params = payload.get('params') or {}
        # Notifications have no 'id'
        if 'id' not in payload:
            return None
        if method == 'initialize':
            result = {
                'protocolVersion': MCP_PROTOCOL_VERSION,
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': 'papertrail-mcp', 'version': '1.0.0'},
            }
            return {'jsonrpc': '2.0', 'id': req_id, 'result': result}
        if method == 'ping':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}
        if method == 'tools/list':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': self.tool_definitions()}}
        if method == 'tools/call':
            if not isinstance(params, dict) or not params.get('name'):
                return {'jsonrpc': '2.0', 'id': req_id,
                        'error': {'code': -32602, 'message': 'Missing tool name in params'}}
            result = self.call_tool(str(params['name']), params.get('arguments'))
            return {'jsonrpc': '2.0', 'id': req_id, 'result': result}
        return {'jsonrpc': '2.0', 'id': req_id,
                'error': {'code': -32601, 'message': f'Method not found: {method}'}}


def run_stdio():
    """Run PaperTrail as a standard stdio MCP server for IDE/Desktop Agent hosts."""
    settings = Settings()
    store = Store(settings.data_dir)
    models = Models(settings)
    library = Library(store, models, settings)
    server = MCPServer(library, settings)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + '\n')
            sys.stdout.flush()
            continue
        resp = server.handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + '\n')
            sys.stdout.flush()


if __name__ == '__main__':
    run_stdio()
