"""Render the same structured report to chat, review UI and Markdown export."""
from .planning import ASPECTS

STATUS = {'supported': '自动核验支持', 'contradicted': '证据冲突',
          'insufficient': '证据不足', 'unverified': '待核验'}


def render(report):
    labels = {e['id']: i for i, e in enumerate(report.get('citations', []), 1)}
    lines = (['【演示模式：报告仅包含原文摘录】', ''] if report.get('llm_mode')=='demo' else [])
    lines += [f"# {report.get('title', '技术调研报告')}", '', f"调研目标：{report.get('question', '')}", '']
    for assumption in report.get('plan', {}).get('assumptions', []):
        lines.append(f'- 假设：{assumption}')
    coverage = report.get('coverage', [])
    if coverage:
        lines += ['', '## 证据覆盖', '', '| 文献 | 维度 | 状态 |', '|---|---|---|']
        for cell in coverage:
            title = cell.get('title', cell['paper_id']).replace('|', '\\|').replace('\n', ' ')
            lines.append(f"| {title} | {ASPECTS[cell['aspect']][0]} | {'找到候选' if cell['status']=='candidate' else '待补充'} |")
    for aspect, (name, _) in ASPECTS.items():
        claims = [c for c in report.get('claims', []) if c['aspect'] == aspect]
        if not claims:
            continue
        lines += ['', f'## {name}', '']
        for claim in claims:
            refs = ''.join(f'[{labels[i]}]' for i in claim.get('evidence_ids', []) if i in labels)
            prefix = '原文摘录' if claim.get('kind') == 'quote' else STATUS.get(claim.get('status'), '待核验')
            lines.append(f"- 【{prefix}】{claim['statement']} {refs}")
            if claim.get('conditions'): lines.append(f"  - 条件：{claim['conditions']}")
            if claim.get('verification_reason'): lines.append(f"  - 核验说明：{claim['verification_reason']}")
    for key, title in [('open_questions', '未解决问题'), ('next_steps', '建议下一步（需人工确认）')]:
        if report.get(key):
            lines += ['', '## '+title, ''] + ['- '+s for s in report[key]]
    if report.get('citations'):
        lines += ['', '## 证据来源', '']
        for i, e in enumerate(report['citations'], 1):
            lines.append(f"[{i}] {e['title']}，第 {e['page']} 页；版本 {e.get('metadata', {}).get('document_version_id', 'legacy')[:12]}")
    return '\n'.join(lines)
