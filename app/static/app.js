const $ = id => document.getElementById(id);
let sessionId = localStorage.getItem('papertrail.session') || null;
let selected = new Set();
let busy = false;
let token = sessionStorage.getItem('papertrail.token') || '';

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { $('toast').hidden = true; }, 6000);
}
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    try { const data = await response.json(); detail = typeof data.detail === 'string' ? data.detail : detail; } catch {}
    throw new Error(detail);
  }
  return response;
}
async function json(path, options) { return (await api(path, options)).json(); }
function updateSelection() {
  $('selected-count').textContent = selected.size ? `已选 ${selected.size} 篇` : '全部文献';
}
async function refresh() {
  const [health, papers] = await Promise.all([json('/api/health'), json('/api/papers')]);
  $('status').textContent = health.llm_mode === 'demo' ? '演示模式' : (health.llm_model || 'API 模式');
  const description = health.llm_mode === 'demo' ? '演示模式：仅展示检索原文，不生成模型总结。' : `API 模式 · ${health.llm_model || ''}：依据检索证据生成回答。`;
  const embeddingLabel = health.embedding_backend === 'local' ? health.embedding_model : health.embedding_backend;
  const rerankLabel = health.rerank_backend === 'local' ? health.rerank_model : health.rerank_backend;
  $('mode-notice').textContent = `${description} 向量：${embeddingLabel}；重排序：${rerankLabel}。` +
    (health.embedding_backend === 'hash' ? ' 当前为词项哈希演示向量，尚未启用语义模型。' : '') +
    (health.needs_rebuild ? ' 模型配置已改变，请重建索引。' : '');
  $('paper-count').textContent = `${papers.length} 篇`;
  $('papers').replaceChildren();
  selected = new Set([...selected].filter(id => papers.some(p => p.id === id)));
  if (!papers.length) $('papers').append(el('p', 'empty-library', '文献库还是空的。\n导入论文，或先载入示例文献。'));
  for (const paper of papers) {
    const row = el('div', 'paper-row');
    const label = el('label', 'paper-card');
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox'; checkbox.checked = selected.has(paper.id);
    checkbox.addEventListener('change', () => {
      if (checkbox.checked && selected.size >= 5) { checkbox.checked = false; toast('最多选择 5 篇文献。'); return; }
      checkbox.checked ? selected.add(paper.id) : selected.delete(paper.id); updateSelection();
    });
    const info = el('div');
    info.append(el('div', 'paper-title', paper.title), el('div', 'paper-meta', `${paper.pages} 页 · ${paper.chunks} 个片段 · v${paper.version_number || 1}`));
    label.append(checkbox, info);
    const remove = el('button', 'paper-remove', '删除');
    remove.type = 'button'; remove.setAttribute('aria-label', `删除 ${paper.title}`);
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      try {
        await json(`/api/papers/${paper.id}`, {method:'DELETE'});
        await refresh(); toast('已删除，可在“已删除文献”中恢复。');
      } catch (error) { toast(error.message); remove.disabled = false; }
    });
    const controls = el('div', 'paper-controls');
    const version = el('button', 'quiet', '上传新版本'); version.type = 'button'; version.addEventListener('click', () => uploadVersion(paper.id));
    const history = el('button', 'quiet', '版本历史'); history.type = 'button'; history.addEventListener('click', () => showVersions(paper.id));
    controls.append(version, history);
    row.append(label, remove, controls); $('papers').append(row);
  }
  updateSelection();
  await refreshResearchLists();
}
async function refreshTrash() {
  const papers = await json('/api/papers?archived=true');
  $('trash-list').replaceChildren();
  if (!papers.length) $('trash-list').append(el('p', 'small', '没有已删除的文献。'));
  for (const paper of papers) {
    const row = el('div', 'trash-row');
    const restore = el('button', 'quiet', '恢复'); restore.type = 'button';
    restore.setAttribute('aria-label', `恢复 ${paper.title}`);
    restore.addEventListener('click', async () => {
      restore.disabled = true;
      try {
        await json(`/api/papers/${paper.id}/restore`, {method:'POST'});
        await refresh(); await refreshTrash(); toast('文献已恢复。');
      } catch (error) { toast(error.message); restore.disabled = false; }
    });
    row.append(el('span', 'paper-title', paper.title), restore); $('trash-list').append(row);
  }
}
$('trash').addEventListener('click', async () => {
  try { await refreshTrash(); $('trash-dialog').showModal(); } catch (error) { toast(error.message); }
});
async function poll(jobId) {
  for (let attempt = 0; attempt < 600; attempt++) {
    const job = await json(`/api/jobs/${jobId}`);
    $('job-status').textContent = job.message;
    if (job.status === 'failed' || job.status === 'cancelled') throw new Error(job.message);
    if (job.status === 'done') return job;
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
  throw new Error('等待任务超时。任务可能仍在后台执行，可稍后刷新页面。');
}
async function upload(file) {
  const body = new FormData(); body.append('file', file);
  const job = await json('/api/papers', { method: 'POST', body });
  return poll(job.job_id);
}
async function importFiles(files) {
  $('demo').disabled = true; $('upload').disabled = true;
  try {
    for (const file of files) { $('job-status').textContent = `正在导入：${file.name}`; await upload(file); }
    await refresh(); toast('文献导入完成。');
  } catch (error) { toast(error.message); await refresh().catch(() => {}); }
  finally { $('demo').disabled = false; $('upload').disabled = false; $('upload').value = ''; }
}
$('upload').addEventListener('change', event => importFiles([...event.target.files]));
$('demo').addEventListener('click', async () => {
  try {
    const files = [];
    for (const name of ['示例-A-检索增强生成.md', '示例-B-混合检索.md']) {
      const response = await fetch(`/static/examples/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error('示例文献加载失败。');
      files.push(new File([await response.blob()], name, {type: 'text/plain'}));
    }
    await importFiles(files);
  } catch (error) { toast(error.message); }
});
$('rebuild').addEventListener('click', async () => {
  $('rebuild').disabled = true;
  try { const job = await json('/api/index/rebuild', {method:'POST'}); await poll(job.job_id); await refresh(); toast('索引重建完成。'); }
  catch (error) { toast(error.message); }
  finally { $('rebuild').disabled = false; }
});

async function openSource(citation) {
  const popup = window.open('', '_blank');
  if (popup) { popup.opener = null; popup.document.body.textContent = '正在读取原文…'; }
  try {
    const response = await api(`/api/papers/${citation.paper_id}/file`);
    const url = URL.createObjectURL(await response.blob());
    if (popup) popup.location.href = `${url}#page=${citation.page}`;
    else toast('浏览器阻止了新窗口，请允许此站点打开原文。');
    // Blob URLs are released when this page closes. Keep them valid for PDF readers.
  } catch (error) { if (popup) popup.close(); toast(error.message); }
}
function showQuestion(question) {
  $('welcome').hidden = true;
  const section = el('section', 'message');
  section.append(el('div', 'message-label', '你'), el('div', 'question-bubble', question));
  $('messages').append(section);
}
function showAnswer(result) {
  if (result.report_id) {
    for (const node of document.querySelectorAll('.message')) if (node.dataset.reportId === result.report_id) node.remove();
  }
  const section = el('section', 'message');
  if (result.report_id) section.dataset.reportId = result.report_id;
  const label = el('div', 'message-label'); label.append(el('strong', '', 'PaperTrail'), el('span', '', result.report_id ? '技术调研报告' : result.mode === 'search' ? '文献检索' : '知识库问答'));
  section.append(label);
  if (result.report_id) renderResearchReport(section, result);
  else section.append(el('div', 'answer-body', result.answer));
  for (const warning of result.warnings || []) section.append(el('p', 'warning', warning));
  if (result.citations?.length) {
    section.append(el('div', 'evidence-header', `引用证据 · ${result.citations.length} 个片段`));
    const grid = el('div', 'citations');
    for (const citation of result.citations) {
      const card = el('article', 'citation'); card.id = `evidence-${citation.id}`;
      card.append(el('h3', '', `[${citation.label}] ${citation.title} · 第 ${citation.page} 页`), el('p', '', citation.text));
      if (citation.metadata?.section_path) card.append(el('p', '', `${citation.metadata.section_path} · ${citation.metadata.content_type}`));
      if (citation.metadata?.section_id && !(result._staleSources || []).includes(citation.id)) {
      const context = el('button', 'quiet', '读取章节上下文'); context.type = 'button';
      context.addEventListener('click', async () => {
        context.disabled = true;
        try {
          const result = await json(`/api/papers/${encodeURIComponent(citation.paper_id)}/chunks/${encodeURIComponent(citation.id)}/context?section=true`);
          const details = el('details', 'context'); details.append(el('summary', '', result.truncated ? '章节摘录（已截断）' : '章节上下文'));
          for (const chunk of result.chunks) details.append(el('p', '', `第 ${chunk.page} 页：${chunk.text}`));
          card.append(details); details.open = true;
        } catch (error) { toast(error.message); context.disabled = false; }
      });
      card.append(context);
      }
      const open = el('button', 'quiet', '查看原文 ↗'); open.type = 'button'; open.addEventListener('click', () => openSource(citation)); card.append(open); grid.append(card);
    }
    if (result.report_id) {
      const evidence = el('details', 'report-plan'); evidence.append(el('summary', '', '展开原文证据'), grid); section.append(evidence);
    } else section.append(grid);
  }
  const details = el('details', 'trace'); details.append(el('summary', '', '查看执行过程'));
  for (const step of result.trace || []) details.append(el('p', '', `${step.node} → ${step.message}${step.seconds !== undefined ? `（${step.seconds.toFixed(2)} 秒）` : ''}`));
  section.append(details); $('messages').append(section);
}
$('chat-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  const question = $('question').value.trim(); if (!question) return;
  let mode = $('mode').value;
  if (mode === 'auto' && /对比|比较|compare|versus/i.test(question)) mode = 'compare';
  else if (mode === 'auto' && /调研|选型|研究报告/i.test(question)) mode = 'research';
  if (mode === 'compare' && selected.size < 2) { toast('请先勾选至少两篇文献。'); return; }
  busy = true; $('send').disabled = true; $('new-session').disabled = true;
  showQuestion(question); $('question').value = '';
  const pending = el('div', 'pending', '正在检索证据并执行任务…'); $('messages').append(pending);
  pending.scrollIntoView({behavior:'smooth', block:'center'});
  try {
    if (mode === 'compare' || mode === 'research') {
      const task = await json('/api/research', {method:'POST', body:JSON.stringify({question, mode,
        paper_ids:[...selected], session_id:sessionId, idempotency_key:crypto.randomUUID(),
        budget:{max_tools:Number($('budget-tools').value), max_model_calls:Number($('budget-models').value), max_seconds:Number($('budget-seconds').value)}})});
      sessionId = task.session_id; localStorage.setItem('papertrail.session', sessionId);
      await monitorResearch(task.run_id, pending); return;
    }
    const result = await json('/api/chat', {method:'POST', body:JSON.stringify({question, mode, paper_ids:[...selected], session_id:sessionId})});
    sessionId = result.session_id; localStorage.setItem('papertrail.session', sessionId);
    pending.remove(); showAnswer(result);
  } catch (error) { pending.className = 'error'; pending.textContent = error.message; }
  finally { busy = false; $('send').disabled = false; $('new-session').disabled = false; }
});
$('question').addEventListener('keydown', event => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) $('chat-form').requestSubmit(); });
$('new-session').addEventListener('click', () => {
  sessionId = null; localStorage.removeItem('papertrail.session'); $('messages').replaceChildren(); $('welcome').hidden = false; $('question').focus();
});
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => {
  $('question').value = button.dataset.question; $('mode').value = button.dataset.mode || 'qa'; $('question').focus();
}));
$('access').addEventListener('click', () => { $('token-input').value = token; $('token-dialog').showModal(); });
$('token-dialog').addEventListener('close', () => {
  if ($('token-dialog').returnValue === 'save') { token = $('token-input').value.trim(); sessionStorage.setItem('papertrail.token', token); init(); }
});
async function init() {
  try {
    await refresh();
    if (sessionId) {
      try {
        const turns = await json(`/api/sessions/${sessionId}`); $('messages').replaceChildren();
        for (const turn of turns) {
          showQuestion(turn.question);
          if (turn.response.report_id) await showSavedReport(turn.response.report_id);
          else showAnswer(turn.response);
        }
      } catch { sessionId = null; localStorage.removeItem('papertrail.session'); }
    }
    const active = localStorage.getItem('papertrail.activeRun');
    if (active) monitorResearch(active).catch(error => toast(error.message));
  } catch (error) { $('status').textContent = '未连接'; $('mode-notice').textContent = error.message; }
}
window.addEventListener('DOMContentLoaded', init);
