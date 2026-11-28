import re

ASPECTS = {
    'problem': ('研究问题', 'research problem motivation abstract contribution 研究问题 主要贡献'),
    'method': ('核心方法', 'proposed method framework architecture alignment 方法 框架'),
    'data': ('数据与实验设置', 'datasets experimental setup split labels 数据集 划分 标注'),
    'results': ('实验结果', 'experimental results accuracy evaluation table 实验结果 指标'),
    'limitations': ('局限与未来工作', 'limitations future work discussion future directions 局限 未来工作'),
    'cost': ('训练与适配成本', 'training inference complexity runtime parameters resources 训练 推理 成本')}

PATTERNS = {
    'problem': r'abstract|motivation|research problem|we propose|we present|研究问题|提出|本文',
    'method': r'method|framework|approach|architecture|alignment|prompt|方法|框架|对齐',
    'data': r'dataset|experimental setup|split|training data|数据集|实验设置|划分',
    'results': r'result|accuracy|evaluation|table\s+\d|实验|结果|准确率',
    'limitations': r'limitation|future work|future direction|局限|未来工作|未来方向',
    'cost': r'complexity|runtime|training time|inference time|parameters|复杂度|成本|耗时'}


def default_plan(question):
    aspects = ['problem', 'method', 'data', 'results', 'limitations']
    if re.search(r'成本|资源|速度|开销|复现|选型|cost|runtime', question, re.I):
        aspects.append('cost')
    if re.search(r'只.{0,5}方法|仅.{0,5}方法|only.{0,10}method', question, re.I):
        aspects = ['method']
    return {'goal': question, 'aspects': aspects,
            'assumptions': ['仅依据所选文献；未提供的业务条件不作事实假设。']}


def relevant(aspect, hit):
    if hit.get('metadata', {}).get('content_type') == 'reference':
        return False
    text = hit.get('metadata', {}).get('section_path', '') + '\n' + hit['text']
    return bool(re.search(PATTERNS[aspect], text, re.I))
