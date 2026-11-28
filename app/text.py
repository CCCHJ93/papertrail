import re
import jieba

jieba.setLogLevel(30)
STOP = {'的', '了', '和', '是', '在', '与', '及', '有哪些', '什么', '如何',
        'the', 'a', 'an', 'of', 'to', 'and', 'in', 'is', 'for', 'on', 'with'}


def tokens(text: str) -> list[str]:
    return [t for t in jieba.lcut(text.lower())
            if re.search(r'[\w\u4e00-\u9fff]', t) and t.strip() and t not in STOP]


def split_page(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r'[ \t]+', ' ', text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind('\n', start + size // 2, end),
                           text.rfind('。', start + size // 2, end))
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks
