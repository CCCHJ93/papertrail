const aspectNames = {problem:'研究问题', method:'核心方法', data:'数据与实验设置', results:'实验结果', limitations:'局限与未来工作', cost:'成本'};
const verdictNames = {supported:'自动核验支持', contradicted:'证据冲突', insufficient:'证据不足', unverified:'待核验'};
const runNames = {queued:'排队中', running:'执行中', done:'已完成', failed:'失败', cancelled:'已取消'};
let activeResearch = null;
let pollEpoch = 0;
let editingClaim = null;

function researchBusy(value) {
  busy = value; $('send').disabled = value; $('new-session').disabled = value;
  $('cancel-run').hidden = !value || !activeResearch;
}

async function refreshResearchLists() {
  const [reports, runs] = await Promise.all([json('/api/reports'), json('/api/runs')]);
  $('reports-list').replaceChildren(); $('runs-list').replaceChildren();
  if (!reports.length) $('reports-list').append(el('p', 'small', '完成调研后，报告会保存在这里。'));
  for (const report of reports) {
    const row = el('div', 'saved-item');
    const open = el('button', 'quiet', report.title); open.type = 'button';
    open.addEventListener('click', () => showSavedReport(report.id).catch(error => toast(error.message)));
    row.append(open, el('div', 'small', `${report.needs_review ? '来源变化，需复核 · ' : ''}修订 ${report.revision}`));
    $('reports-list').append(row);
  }
  for (const run of runs.slice(0, 15)) {
    const row = el('div', 'saved-item');
    row.append(el('div', '', `${run.kind === 'research' ? '调研' : run.kind === 'ingest' ? '导入' : '重建'} · ${runNames[run.status] || run.status}`));
    if (run.status === 'queued' || run.status === 'running') {
      const open = el('button', 'quiet', '查看进度'); open.type = 'button';
      open.addEventListener('click', () => {
        if (busy && activeResearch !== run.id) { toast('当前正在查看另一任务。'); return; }
        monitorResearch(run.id).catch(error => toast(error.message));
      }); row.append(open);
    }
    if (run.status === 'failed' || run.status === 'cancelled') {
      const retry = el('button', 'quiet', '从检查点重试'); retry.type = 'button';
      retry.addEventListener('click', async () => {
        if (busy) { toast('请先结束当前任务。'); return; }
        try { await json(`/api/runs/${run.id}/retry`, {method:'POST'}); await monitorResearch(run.id); }
        catch (error) { toast(error.message); }
      }); row.append(retry);
    }
    if (run.error) row.append(el('p', 'small', run.error));
    $('runs-list').append(row);
  }
}
$('refresh-reports').addEventListener('click', () => refreshResearchLists().catch(error => toast(error.message)));

async function showSavedReport(reportId) {
  const report = await json(`/api/reports/${encodeURIComponent(reportId)}`);
  $('welcome').hidden = true;
  const result = {...report.content, _revision:report.revision, _needsReview:report.needs_review,
    _staleSources:report.sources.filter(s => s.status !== 'current').map(s => s.chunk_id)};
  showAnswer(result);
}

function renderResearchReport(section, report) {
  section.append(el('h2', '', report.title), el('p', 'report-goal', report.question));
  if (report._needsReview) section.append(el('p', 'warning', '来源已有更新或删除。此报告保留历史证据，请重新调研当前版本。'));
  const plan = el('details', 'report-plan'); plan.append(el('summary', '', '调研计划与证据覆盖'));
  for (const text of report.plan?.assumptions || []) plan.append(el('p', '', text));
  const table = el('table', 'coverage-table');
  const head = el('tr'); for (const text of ['文献', '维度', '候选证据']) head.append(el('th', '', text)); table.append(head);
  for (const cell of report.coverage || []) {
    const row = el('tr'); for (const text of [cell.title, aspectNames[cell.aspect], cell.status === 'candidate' ? '已找到，待结论核验' : '未找到']) row.append(el('td', '', text)); table.append(row);
  }
  plan.append(table); section.append(plan);
  const actions = el('div', 'report-actions');
  for (const [label, suffix] of [['重新调研当前版本', 'refresh'], ['重新核验结论', 'reverify']]) {
    const button = el('button', 'quiet', label); button.type = 'button';
    button.disabled = suffix === 'reverify' && !!report._staleSources?.length;
    button.addEventListener('click', async () => {
      if (busy) { toast('请先结束当前任务。'); return; }
      try {
        const task = await json(`/api/reports/${report.report_id}/${suffix}`, {method:'POST'});
        sessionId = task.session_id; localStorage.setItem('papertrail.session', sessionId);
        await monitorResearch(task.run_id);
      } catch (error) { toast(error.message); }
    }); actions.append(button);
  }
  const download = el('button', 'quiet', '导出 Markdown'); download.type = 'button';
  download.addEventListener('click', async () => {
    try {
      const response = await api(`/api/reports/${report.report_id}/export`);
      const url = URL.createObjectURL(await response.blob()); const link = el('a');
      link.href = url; link.download = `report-${report.report_id}.md`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { toast(error.message); }
  }); actions.append(download); section.append(actions);
  for (const claim of report.claims || []) {
    const card = el('article', 'claim-card'); card.dataset.status = claim.status;
    const stale = claim.evidence_ids.some(id => (report._staleSources || []).includes(id));
    card.append(el('span', 'badge', `${aspectNames[claim.aspect]} · ${stale ? '来源待复核' : claim.kind === 'quote' ? '原文摘录' : verdictNames[claim.status] || '待核验'}`),
      el('p', '', claim.statement));
    if (claim.conditions) card.append(el('p', 'small', `适用条件：${claim.conditions}`));
    if (claim.verification_reason) card.append(el('p', 'small', claim.verification_reason));
    for (const source of report.citations || []) if (claim.evidence_ids.includes(source.id)) {
      const ref = el('button', 'quiet', `[${source.label}] 第 ${source.page} 页`); ref.type = 'button';
      ref.addEventListener('click', () => {
        const target = document.getElementById(`evidence-${source.id}`);
        const details = target?.closest('details'); if (details) details.open = true;
        target?.scrollIntoView({behavior:'smooth', block:'center'});
      }); card.append(ref);
    }
    const edit = el('button', 'quiet', '编辑结论'); edit.type = 'button';
    edit.addEventListener('click', async () => {
      try {
        const current = await json(`/api/reports/${report.report_id}`);
        const latest = current.content.claims.find(c => c.id === claim.id);
        if (!latest) throw new Error('结论不存在，请刷新报告。');
        editingClaim = {reportId:report.report_id, claimId:claim.id, revision:current.revision};
        $('edit-claim-text').value = latest.statement; $('edit-claim-dialog').showModal();
      } catch (error) { toast(error.message); }
    }); card.append(edit); section.append(card);
  }
  for (const [key, title] of [['open_questions','未解决问题'], ['next_steps','建议下一步（需人工确认）']]) {
    if (!report[key]?.length) continue;
    section.append(el('h3', '', title)); const list = el('ul', 'report-open-questions');
    for (const item of report[key]) list.append(el('li', '', item)); section.append(list);
  }
  if (report.budget_usage) section.append(el('p', 'small', `停止原因：${report.stop_reason} · 工具 ${report.budget_usage.tool_calls} 次 · 模型 ${report.budget_usage.model_calls} 次 · ${report.budget_usage.tokens} tokens（服务商未报告时为估算）`));
}

$('cancel-edit').addEventListener('click', () => $('edit-claim-dialog').close());
$('edit-claim-form').addEventListener('submit', async event => {
  event.preventDefault(); if (!editingClaim) return;
  try {
    await json(`/api/reports/${editingClaim.reportId}`, {method:'PATCH', body:JSON.stringify({revision:editingClaim.revision,claim_id:editingClaim.claimId,statement:$('edit-claim-text').value})});
    $('edit-claim-dialog').close(); await showSavedReport(editingClaim.reportId); await refreshResearchLists();
  } catch (error) { toast(error.message); }
});

async function monitorResearch(runId, pending=null) {
  const epoch = ++pollEpoch;
  activeResearch = runId; localStorage.setItem('papertrail.activeRun', runId); researchBusy(true);
  if (!pending) { pending = el('div', 'pending run-progress', '正在恢复任务进度…'); $('messages').append(pending); }
  try {
    while (epoch === pollEpoch) {
      const run = await json(`/api/runs/${encodeURIComponent(runId)}`);
      pending.textContent = `${runNames[run.status]} · ${run.phase}\n${run.events.slice(-3).map(e => e.message).join('\n')}`;
      if (run.session_id) { sessionId = run.session_id; localStorage.setItem('papertrail.session', sessionId); }
      if (['done','failed','cancelled'].includes(run.status)) {
        localStorage.removeItem('papertrail.activeRun'); activeResearch = null;
        if (run.status === 'done') {
          pending.remove();
          if (run.kind === 'research') await showSavedReport(run.result.report_id);
          else await refresh();
        } else { pending.className = 'error'; pending.textContent = run.error || runNames[run.status]; }
        await refreshResearchLists(); return;
      }
      await new Promise(resolve => setTimeout(resolve, 1200));
    }
  } catch (error) {
    pending.className = 'error'; pending.textContent = `${error.message}。任务 ID 已保存，刷新页面可继续查看。`;
    throw error;
  } finally { if (epoch === pollEpoch) researchBusy(false); }
}
$('cancel-run').addEventListener('click', async () => {
  if (!activeResearch) return;
  try { await json(`/api/runs/${activeResearch}/cancel`, {method:'POST'}); toast('已请求取消；在途调用可能仍产生用量。'); }
  catch (error) { toast(error.message); }
});

async function showVersions(paperId) {
  try {
    const versions = await json(`/api/papers/${paperId}/versions`); $('versions-list').replaceChildren();
    for (const version of versions) {
      const row = el('div', 'saved-item');
      row.append(el('p', '', `v${version.version_number} · ${version.is_current ? '当前版本' : '历史版本'} · ${version.filename}`),
        el('p', 'small', `SHA-256：${version.sha.slice(0,16)}…`));
      const open = el('button', 'quiet', '查看该版本原文'); open.type = 'button';
      open.addEventListener('click', () => openSource({paper_id:version.id,page:1})); row.append(open); $('versions-list').append(row);
    }
    $('versions-dialog').showModal();
  } catch (error) { toast(error.message); }
}

function uploadVersion(paperId) {
  const input = el('input'); input.type = 'file'; input.accept = '.pdf,.txt,.md';
  input.addEventListener('change', async () => {
    if (!input.files[0]) return;
    const body = new FormData(); body.append('file',input.files[0]);
    try {
      const job = await json(`/api/papers/${paperId}/versions`,{method:'POST',body});
      await poll(job.job_id); await refresh(); toast('新版本已保存；相关报告已标记为需要复核。');
    } catch (error) { toast(error.message); }
  }); input.click();
}
