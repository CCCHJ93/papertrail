import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')


@dataclass
class Settings:
    data_dir: Path = Path(os.getenv('DATA_DIR', str(ROOT / 'data'))).resolve()
    llm_mode: str = os.getenv('LLM_MODE', 'demo')
    llm_base_url: str = os.getenv('LLM_BASE_URL', '').rstrip('/')
    llm_api_key: str = os.getenv('LLM_API_KEY', '')
    llm_model: str = os.getenv('LLM_MODEL', '')
    llm_max_tokens: int = int(os.getenv('LLM_MAX_TOKENS', '4096'))
    llm_thinking: str = os.getenv('LLM_THINKING', 'default')
    embedding_backend: str = os.getenv('EMBEDDING_BACKEND', 'hash')
    embedding_base_url: str = os.getenv('EMBEDDING_BASE_URL', '').rstrip('/')
    embedding_api_key: str = os.getenv('EMBEDDING_API_KEY', '')
    embedding_model: str = os.getenv('EMBEDDING_MODEL', '')
    local_embedding_model: str = os.getenv('LOCAL_EMBEDDING_MODEL', 'BAAI/bge-m3')
    rerank_backend: str = os.getenv('RERANK_BACKEND', 'overlap')
    rerank_base_url: str = os.getenv('RERANK_BASE_URL', '').rstrip('/')
    rerank_api_key: str = os.getenv('RERANK_API_KEY', '')
    rerank_model: str = os.getenv('RERANK_MODEL', '')
    local_rerank_model: str = os.getenv('LOCAL_RERANK_MODEL', 'BAAI/bge-reranker-v2-m3')
    model_device: str = os.getenv('MODEL_DEVICE', 'cpu')
    model_threads: int = int(os.getenv('MODEL_THREADS', '4'))
    local_max_length: int = int(os.getenv('LOCAL_MAX_LENGTH', '512'))
    chunk_tokens: int = int(os.getenv('CHUNK_TOKENS', '384'))
    chunk_token_overlap: int = int(os.getenv('CHUNK_TOKEN_OVERLAP', '64'))
    embedding_query_prefix: str = os.getenv('EMBEDDING_QUERY_PREFIX', '')
    embedding_document_prefix: str = os.getenv('EMBEDDING_DOCUMENT_PREFIX', '')
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '1800'))
    chunk_overlap: int = int(os.getenv('CHUNK_OVERLAP', '240'))
    max_upload_mb: int = int(os.getenv('MAX_UPLOAD_MB', '20'))
    access_token: str = os.getenv('APP_ACCESS_TOKEN', '')
    api_timeout: int = int(os.getenv('API_TIMEOUT', '60'))
    worker_enabled: bool = os.getenv('WORKER_ENABLED', 'true').lower() in {'true', '1', 'yes'}
    allow_external_search: bool = os.getenv('ALLOW_EXTERNAL_SEARCH', 'true').lower() in {'true', '1', 'yes'}
    verifier_base_url: str = os.getenv('VERIFIER_BASE_URL', '').rstrip('/')
    verifier_api_key: str = os.getenv('VERIFIER_API_KEY', '')
    verifier_model: str = os.getenv('VERIFIER_MODEL', '')

    def __post_init__(self):
        if self.llm_mode not in {'demo', 'api'}:
            raise ValueError('LLM_MODE must be demo or api')
        if self.llm_thinking not in {'default', 'enabled', 'disabled'}:
            raise ValueError('LLM_THINKING must be default, enabled or disabled')
        if not 1 <= self.llm_max_tokens <= 8192:
            raise ValueError('LLM_MAX_TOKENS must be between 1 and 8192')
        if self.embedding_backend not in {'hash', 'api', 'local'}:
            raise ValueError('Unknown EMBEDDING_BACKEND')
        if self.rerank_backend not in {'overlap', 'api', 'local'}:
            raise ValueError('Unknown RERANK_BACKEND')
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError('CHUNK_OVERLAP must be less than CHUNK_SIZE')
        if not 0 <= self.chunk_token_overlap < self.chunk_tokens < self.local_max_length:
            raise ValueError('Require overlap < CHUNK_TOKENS < LOCAL_MAX_LENGTH')

    @property
    def embedding_signature(self):
        model = {'hash': 'sha256-token-v1-512', 'api': self.embedding_model,
                 'local': self.local_embedding_model}[self.embedding_backend]
        endpoint = self.embedding_base_url if self.embedding_backend == 'api' else ''
        signature = (f'{self.embedding_backend}:{model}:{endpoint}:structure-v1:context-v1'
                     f':chunk={self.chunk_tokens},{self.chunk_token_overlap},{self.chunk_size},{self.chunk_overlap}')
        if self.embedding_backend == 'local':
            signature += f':prefix={self.embedding_document_prefix}:maxlen={self.local_max_length}'
        return signature
