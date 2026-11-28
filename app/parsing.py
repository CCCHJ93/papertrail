"""Conservative, local document structure extraction. No generated source text."""
import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

PARSER_VERSION = 'structure-v1'
HEADINGS = re.compile(
    r'^(?:#{1,6}\s+.+|(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+[A-Z][^.!?]{1,95}|'
    r'abstract|introduction|related work|method(?:ology)?|experiments?|results?|'
    r'conclusions?|discussion|limitations?|future (?:work|directions)|references|bibliography|'
    r'摘要|引言|方法|实验|结论|参考文献)$', re.I)
CAPTION = re.compile(r'^(?:table\s+\d+|表\s*\d+)\b', re.I)


def is_heading(line):
    if len(line) > 110 or any(c in line for c in ('←', '∈', '⊤', ';', '=')):
        return False
    # Avoid mistaking numbered pseudocode lines and '# Way' tables for titles.
    if re.match(r'^#+\s*Way\b', line, re.I):
        return False
    if re.match(r'^\d{3,}', line):
        return False
    numbered = re.match(r'^(?:\d+(?:\.\d+)*\.?|[A-Z]\.?)\s+([A-Za-z])', line)
    if numbered and not numbered[1].isupper():
        return False
    return bool(HEADINGS.fullmatch(line) or re.fullmatch(r'[A-Z]\s+[A-Z][A-Z\s:,-]{2,95}', line))


def parse_pages(path, filename):
    if filename.lower().endswith('.pdf'):
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError('暂不支持加密 PDF，请先解密。')
        if len(reader.pages) > 500:
            raise ValueError('单篇文献最多支持 500 页。')
        first = reader.pages[0].extract_text(extraction_mode='layout') or '' if reader.pages else ''
        # ACM-style two-column first pages merge Abstract with right-column
        # metadata in layout mode. Content-stream order is safer for these PDFs.
        two_column = bool(re.search(r'^[ \t]*Abstract[ \t]{5,}\S', first, re.M | re.I))
        pages = [(p.extract_text() if two_column else p.extract_text(extraction_mode='layout')) or ''
                 for p in reader.pages]
        title = str((reader.metadata or {}).get('/Title', '')).strip()
        return pages, (title or Path(filename).stem)[:200]
    return [path.read_text(encoding='utf-8-sig')], Path(filename).stem[:200]


def blocks(pages):
    """Offsets reference extracted page text, not PDF byte offsets. Tables stay raw."""
    section = '未识别章节'
    kind = 'unknown'
    order = 0
    for page_number, page in enumerate(pages, 1):
        start = 0
        # Blank-line paragraphs and headings form boundaries, including PDFs
        # whose extraction has no blank lines between section headers.
        for match in re.finditer(r'[^\n]*(?:\n|$)', page):
            line = match.group().strip()
            heading = bool(line and is_heading(line))
            if (heading or not line) and match.start() > start:
                raw = page[start:match.start()]
                if raw.strip() and not is_heading(raw.strip()):
                    yield dict(page=page_number, start=start, end=match.start(), text=raw,
                               section_path=section, content_type=kind, block_order=order)
                    order += 1
                start = match.start() if heading else match.end()
            if heading:
                section = re.sub(r'^#+\s*', '', line)
                kind = ('reference' if re.search(r'^(?:references|bibliography|参考文献)$', section, re.I)
                        else 'body')
        if page[start:].strip() and not is_heading(page[start:].strip()):
            yield dict(page=page_number, start=start, end=len(page), text=page[start:],
                       section_path=section, content_type=kind, block_order=order)
            order += 1


def make_chunks(pages, paper_id, version, chunk_page):
    result = []
    for block in blocks(pages):
        cursor = 0
        for piece in chunk_page(block['text']):
            # Overlapping windows must be located from the previous start + 1.
            pos = block['text'].find(piece, cursor)
            if pos < 0:
                pos = block['text'].find(piece)
            locator = max(pos, 0)
            cursor = locator + 1
            start = block['start'] + locator
            identity = f'{paper_id}:{version}:{PARSER_VERSION}:{block["page"]}:{start}:{piece}'
            meta = {k: block[k] for k in ('section_path', 'content_type', 'block_order')}
            # A caption is not proof of reconstructed cell structure.
            if re.search(r'^[ \t]*(?:Table\s+\d+|表\s*\d+)', piece, re.M | re.I) and meta['content_type'] != 'reference':
                meta['content_type'] = 'table_raw'
            meta.update(document_version_id=version, parser_version=PARSER_VERSION,
                        page_start=block['page'], page_end=block['page'],
                        source_start=start if pos >= 0 else None,
                        source_end=start + len(piece) if pos >= 0 else None,
                        section_id=hashlib.sha256(f'{version}:{block["section_path"]}'.encode()).hexdigest()[:24],
                        chunk_order=len(result), locator_exact=pos >= 0)
            result.append(dict(id=hashlib.sha256(identity.encode()).hexdigest(), paper_id=paper_id,
                               page=block['page'], text=piece, metadata=meta))
    return result


def index_text(chunk, title=None):
    meta = chunk.get('metadata', {})
    return f"{title or chunk.get('title', '')}\n{meta.get('section_path', '')}\n{chunk['text']}"
