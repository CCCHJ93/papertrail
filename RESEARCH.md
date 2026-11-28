# 技术调研工作台：阶段 2–5

## 本次交付验证

2026-11-02：完整 61 项测试通过，Python 编译、两份前端 JavaScript 语法和 pip check 通过。真实服务已在 http://127.0.0.1:8000 更新，数据库备份位于 data/backups/before-research-20261102T235344.sqlite3。

真实本地文献后台验收完成：任务 a100af01ae274c9399041a24f3c7010e，2 次检索工具调用、0 次生成模型调用，保存 1 条原文摘录、6 个证据片段、9 条执行事件，Markdown 导出 2423 字符。该验收刻意限制预算，不代表完整报告的内容效果。生成/核验 API 的协议与异常回退由模拟响应测试覆盖。

汇总：evaluation/research-summary.json；测试：evaluation/research-tests.xml；运行验收：evaluation/research-live-smoke.json。

## 使用

1. 导入文献，选择 1–5 篇，选择“技术调研报告”；“文献对比报告”至少选 2 篇。
2. 输入研究目标。预算中可限制工具次数、模型次数和执行时间；模型次数为 0 时仅收集原文。
3. 提交后任务持久化，页面显示最近执行步骤。刷新页面会恢复查看任务；可取消，失败后可从检查点重试。
4. 报告保存在左侧，包含计划、候选证据覆盖、原子结论、核验状态、待解决问题与建议行动。
5. 可查看证据、修改结论、重新核验、导出 Markdown。编辑后结论变为“待核验”，使用 revision 防止覆盖其他修改。
6. 在文献卡片“上传新版本”。旧文件与旧报告不覆盖；依赖旧来源的报告标记为需要复核。用“重新调研当前版本”生成关联的新报告。

## 执行结构

快速 qa / search 保留原工作流。compare / research 使用新的 LangGraph：

```
plan → choose → execute → assess → choose … → compose → verify → finalize
```

计划按研究问题、方法、数据、结果、局限、成本拆解。模型可选取维度，失败时回退规则计划。工具选择由可检查的缺口策略控制，不是任意自主执行。

内部工具：search_passages、read_section、read_neighbors、read_table。所有工具验证文献范围；表格读取返回原文与附近标题/注释，不伪造单元格。覆盖状态仅表示找到了候选，不表示结论正确。

停止条件包括工具预算、执行时间、候选覆盖或缺口重复尝试耗尽。模型调用含重试，token 用量在调用间检查；最后一次实际用量可能超过剩余额度，不能视为服务商计费硬上限。服务商缺省 usage 时采用保守输出预算估算。执行中的单次工具不能强制中断，取消与时间检查在步骤边界生效。

## 核验

- 验证证据 ID；原文摘录精确匹配。
- 百分比未出现在所引原文中，标记证据不足。
- 跨论文直接优劣判断要求任务、数据集、划分、指标、标注比例等条件完整且一致；条件内容本身仍需语义核验。
- 可用时对结论和其证据分批进行模型核验，输出 supported / contradicted / insufficient。模型不可用或预算不足时保留 unverified。
- 自动核验并非事实保证。演示报告只提供原文摘录，不冒充模型总结。建议行动标记为需人工确认。

## 持久队列与恢复

SQLite runs 保存请求、状态、预算检查点和结果；run_events 保存执行记录。租约认领使用 BEGIN IMMEDIATE，每个执行者持有唯一 owner，10 秒续租，60 秒失效；过期任务最多尝试 3 次。过期 owner 不能覆盖新执行结果。

每个图节点保存下一步 phase，可从已完成节点之后恢复；在途工具/模型调用可能重复，不承诺外部调用恰好一次。已消耗调用保留在预算中。运行期间断电可能丢失最后一次尚未保存的 API 用量。

报告按 run_id 唯一，会话按 run_id 去重；恢复最终完成步骤不会生成重复报告或历史。幂等键拒绝不同请求复用。导入原始暂存文件保留到成功完成，worker 在独立尝试副本上执行，因此中断后可重新导入。

默认 WORKER_ENABLED=true，在单个 Uvicorn 进程内运行一个后台 worker。BackgroundTasks 仅等待/唤醒兼容旧导入接口，可靠来源是数据库队列。仍建议 --workers 1；未扩展到多租户或分布式任务平台。WORKER_ENABLED=false 可用于手动处理队列的测试环境。

取消不撤销已经完成的文件导入或已发出的 API 请求。在途调用可能计费，已完成的文档变更不会回滚。

## 文档与报告版本

每个文献 family 只有一个 current 版本，新文件具有独立 paper_id / SHA-256 / version_number / supersedes。新版本解析和向量生成成功后事务切换 current，失败不改变旧版本。相同内容全库去重，不能静默将其他文献并入版本族。

报告保存证据正文快照与文档版本关联。来源被归档、被新版本替代，或生成期间改变时标记 needs_review。重新调研生成新报告并关联 parent_id；不会自动修改旧报告。人工编辑使用 revision 乐观锁。旧 PDF 仍可按原 paper_id 查看。

## 接口

| 接口 | 行为 |
|---|---|
| POST /api/research | 提交调研，返回 run_id、session_id |
| GET /api/runs、/api/runs/{id} | 查看任务与状态 |
| GET /api/runs/{id}/events?after=N | 增量执行记录 |
| POST /api/runs/{id}/cancel、retry | 取消、从检查点重试；retry?reset=true 清空检查点 |
| GET /api/reports、/api/reports/{id} | 查看报告与来源状态 |
| PATCH /api/reports/{id} | revision、claim_id、statement |
| GET /api/reports/{id}/export | Markdown 下载 |
| POST /api/reports/{id}/reverify | 核验编辑后的结论，保留原报告并产生关联新报告 |
| POST /api/reports/{id}/refresh | 按当前文献版本重新调研 |
| GET/POST /api/papers/{id}/versions | 列出版本、上传新版本 |

所有新接口沿用 APP_ACCESS_TOKEN。它是共享工作区令牌，不是成员权限隔离。

## 验证

tests/test_research.py 覆盖工作流、结构化模型协议、模型预算、工具范围、无效 JSON 回退、报告编辑与核验、导出、幂等并发提交、租约恢复、取消、重试、服务重启、持久导入恢复、最终完成重放、版本更新失败保护与来源失效。

生成 API 使用模拟响应验证协议；真实文献验收将 max_model_calls 设为 0，不向外部生成模型发送原文。保留阶段 0/1 的评测工具，但本轮不以效果提升作为验收条件。
