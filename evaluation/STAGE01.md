# 阶段 0 / 1：评测与结构化检索

## 本次验证结果（2026-11-02）

完整测试 40 项通过；Python 编译、JavaScript 语法、pip check 通过。4 个合成工作流均无执行错误，无证据负例正确退出。真实本地服务健康检查和章节接口通过，现有文献库已备份并重建，3 篇有效论文、573 个有效片段；向量输入最长 426 tokens，未超过 512。

21 个真实开发用例中，20 个含页级 gold，1 个无答案问题不计入检索指标。最终旧版/新版对照：

| 指标 | 旧版 | 新版 |
|---|---:|---:|
| 标注页 Recall@6 | 0.600 | 0.600 |
| 标注页 MRR | 0.470 | 0.443 |
| 平均检索秒数 | 7.950 | 6.686 |

新版全库索引准备冷耗时 0.552 秒、热缓存 0.00173 秒，只衡量索引准备，不是端到端加速倍数。平均检索包括首次模型加载与 CPU 推理，单次顺序运行，不应作为严格性能结论。

初轮结构化检索 Recall@6=0.650、MRR=0.373；检查孤立标题与重排序丢失章节信息后修正，再得上述最终结果。保留两轮完整结果，不只展示较好的指标。

**没有证据证明整体检索质量已提升。** 部分方法问题修复、部分问题丢失目标页；广义对比的两条标注页用例仍未命中。页级 gold 没有覆盖所有替代有效页，需完善独立标注；不能靠改 gold 宣称提升。动态按维度检索与结论核验仍留待后续阶段。

摘要见 `stage01-summary.json`；初轮结果 `stage01-final-run/results.json`，最终结果 `stage01-release-verified-run/results.json`。四类离线工作流见 `stage01-workflow-smoke.json`，真实服务和长度检查见 `stage01-live-smoke.json`。真实对照全程本地推理，未调用生成 API。

## 实现范围

- 基线原始源码在 `evaluation/baseline/`。对照运行时仅将旧 SQL INSERT 改成显式列名以兼容 metadata 列，不改变旧解析、向量输入或排名。
- 新解析器保留章节、页码、提取文本字符位置、类型和文件 SHA-256 版本。片段 ID 由来源及内容确定，同一解析配置下重建稳定；历史引用保存正文快照。
- 标题与章节参与关键词/向量索引，原文证据不混入生成的说明。
- 片段召回后按同章节邻接关系补上下文；各证据保持独立来源，总正文预算为 18000 字符，不是 tokens。
- 正文问题将参考文献候选降权，明确查参考文献时保留原排名，不硬删除。
- 缓存最多 8 个范围，键含范围、数据库 revision 和向量配置。数据库触发器使导入、删除、恢复、重建后的新请求失效旧缓存；进行中的请求使用开始时快照。
- 增量迁移只加列/表/触发器；重建生成全部新向量后事务切换，失败保留旧内容。
- 新增 `/api/papers/{paper_id}/chunks/{chunk_id}/context?section=true`；访问令牌和文献范围校验有效。引用卡片增加章节上下文按钮。

## 评测资产

- `stage01-real-dev.json`：本地三篇论文的 21 个开发诊断问题，20 个有页级 gold，1 个无答案负例；验证检索，不是回答正确性标准。
- gold 依据原文标题/片段检查建立，annotation_hint 记录依据。尚无独立第二标注者复核、独立论文留出集，不能声称泛化效果。
- `stage01-synthetic.json`：合成材料用于 qa / compare / search / 无证据退出，不用于真实准确率结论。
- gold 可选 text 字段，支持页内片段匹配；无 gold 的问题不计入 Recall/MRR 分母。
- 快照通过白名单记录模型、分块、源码/用例校验值和依赖版本，不记录密钥、令牌或完整环境变量。

## 重现

在项目目录执行：

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m scripts.compare_stage01 --cases evaluation/stage01-real-dev.json --output-dir evaluation/a-new-run
```

输出目录必须不存在。脚本创建两份独立文献库，不修改源库；禁止外部向量/重排序 API。详细原文保存在结果中，按本地研究资料处理。

```powershell
.\.venv\Scripts\python.exe -m scripts.seed_eval_fixture
$env:EMBEDDING_BACKEND='hash'
$env:RERANK_BACKEND='overlap'
.\.venv\Scripts\python.exe -m scripts.evaluate_workflow --cases evaluation/stage01-synthetic.json --data-dir evaluation/workflow-fixture --output evaluation/stage01-workflow-smoke.json
```

工作流评测默认强制 demo；显式 --generate 才调用生成 API。人工核验字段保持空值。scripts.evaluate 同样支持 paper_titles / mode，生成部分需显式 --generate。

## 升级现有文献库

旧索引缺少结构化上下文，向量签名会不一致。停止服务后运行：

```powershell
.\.venv\Scripts\python.exe -m scripts.upgrade_index
```

先备份 SQLite 到 data/backups，再迁移并原子重建。原上传文件不移动、不覆盖。首次升级改变旧随机片段 ID；旧历史可打开原 PDF，但旧片段 ID 的章节查询可能不可用。之后同一解析配置下重建 ID 稳定。

Docker 使用独立数据卷。需启动 Docker 后重新构建镜像，并在容器中执行同样升级；本机 data 升级不会更新 Docker 卷。

## 当前边界

- 章节识别为启发式；ACM 首页面向双栏混排提供回退，不保证所有版式阅读顺序。
- 表格保存原文、标题和定位，不做完整单元格重建；无 OCR，旋转文字仍可能不完整。
- 元数据加长导致向量输入超长时明确失败，要求缩小分块，不静默截断。
- 对比仍每篇 3 个种子片段，按维度规划与补查属于阶段 2。
- 引用仍检查编号，结论支持度核验属于阶段 3。
- 冷/热索引耗时与端到端耗时分开；端到端包含模型推理，首次还包括加载。
