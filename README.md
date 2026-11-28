# PaperTrail · 科研文献智能 Agent

## 原生 Tool Calling + MCP + 多级记忆与组件评测升级（2026-11-26）

已升级为**「LangGraph 状态机 + Guardrails 安全护栏 + 结构化 NLU + 原生并发 Function Calling + 标准 MCP 服务 + 多级记忆压缩 + 四维组件评测」**的完整工业级 Agent 架构（全部 **68 项** 自动化测试通过，全程使用 DeepSeek API 独立运行）：

- **标准 MCP Server 双通道暴露**（`app/mcp_server.py`）：
  - **Streamable HTTP 端点**：`POST /mcp`（遵循 JSON-RPC 2.0 `initialize`、`tools/list`、`tools/call` 规范，共享 `APP_ACCESS_TOKEN` 鉴权）；
  - **Stdio 本地进程通道**：执行 `.\.venv\Scripts\python.exe -m app.mcp_server` 即可挂载至 Claude Desktop / Cursor / Antigravity 等任意 MCP 客户端；
  - **内外双源 6 大工具**：`list_library_papers`、`get_paper_outline`（目录感知先导定位）、`search_passages`（支持中英双语学术术语扩展）、`read_section`、`read_table`、`search_arxiv`（免 Key 外部 arXiv 实时文献发现）。
- **原生并行工具调用编排**（`app/models.py` `chat_tools` + `app/research.py`）：
  - 在 API 预算充足时由大模型基于目录大纲自主发起单轮并发 `tool_calls` 并动态回填 `ToolMessage`；在离线演示或低预算下平滑降级至确定性缺口补检，保留 SQLite 租约队列与节点级 Checkpoint 断点恢复。
- **Guardrails + 结构化 NLU + 多级记忆压缩**（`app/agent.py`、`app/memory.py`）：
  - 前置 Prompt 注入与越界问题拦截（主动拒答 `status=abstain`）；结构化 NLU 一次性完成意图识别、多轮指代消解与中英双语学术 Query 改写；
  - 两级会话记忆（`MemoryManager` + `/api/sessions/{id}/memory`）：超过 2 轮自动将早期对话压缩为结构化 `WorkingMemory` 并保留最近轮次原文，实时统计多轮 Token 节省率。
- **四维组件级评测与消融框架**（`scripts/eval_harness.py` + `evaluation/harness_benchmark.json`）：
  - 一键评测 NLU 意图/改写准确率、检索四阶段逐层消融（`Dense -> +BM25 -> +Rerank -> +双语改写`）、边界护栏与无答案拒答率、4 轮对话管道成功率及记忆压缩 Token 降幅：
  ```powershell
  # 离线本地检索与护栏冒烟验证
  .\.venv\Scripts\python.exe -m scripts.eval_harness --offline --output-dir evaluation/harness-offline-run
  # 接入 DeepSeek API 跑全量四维端到端组件评测
  .\.venv\Scripts\python.exe -m scripts.eval_harness --live-api --output-dir evaluation/harness-live-run
  ```

## 技术调研功能（2026-11-02）

已接入按维度调研与定向补查、结构化报告与结论核验、持久队列及检查点恢复、文档版本与报告依赖维护。网页支持取消/重试、编辑结论、导出、查看版本和重新调研。快速问答保留。完整使用方式与边界见 [RESEARCH.md](RESEARCH.md)。下方旧版“没有持久队列”等说明仅描述早期版本。

## 阶段 0 / 1 升级（2026-11-02）

已加入结构化解析、章节/邻接读取、稳定证据定位、带版本的 BM25/FAISS 缓存和旧/新检索对照评测。旧库需备份后重建。范围、验证、重现命令及限制以 [evaluation/STAGE01.md](evaluation/STAGE01.md) 为准；下方早期说明中的“查询时每次重建索引”已被 revision 缓存替代。

## 当前本机状态（2026-10-13）

已切换到真实本地模型：`intfloat/multilingual-e5-small`（384 维中英文语义向量）与 `BAAI/bge-reranker-base`（中英文 CrossEncoder 重排序）。生成模型继续使用 DeepSeek Flash API。模型权重在 `models/`，固定仓库版本和文件校验值记录在 `models/manifest.json`。模型不需要另外提供 API Key。

当前 CPU 推理使用 4 个线程。E5 检索查询添加 `query: ` 前缀，文献片段添加 `passage: ` 前缀；文献按 tokenizer 分为 384 tokens 的片段，重叠 64 tokens，避免超过模型的 512 tokens 上限。切换后已重新解析现有文献并原子重建索引，已删除文献保持删除状态。

真实权重验证命令：

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_local_models
```

验证包括归一化向量、中文语义检索、神经重排序、长文末尾覆盖和 FAISS/BM25 流水线，结果在 `evaluation/local-model-smoke.json`。这是合成数据功能验证，不代表真实学术问答的准确率或效果提升。

Docker Desktop 与 WSL 已安装，Docker 引擎已能正常响应。Windows 组件安装仍提示需要重启，可以在保存工作后自行重启。Compose 将本机 `models` 目录只读挂载到容器，并安装 CPU 模型依赖，不需要重新下载权重。当前使用独立命名数据卷，容器首次使用时需重新导入论文。

已提供 `docker-start.ps1`：先启动 Docker Desktop，停止占用 8000 端口的本地 Python 服务，再执行该脚本。它会处理刚安装 Docker 时当前终端尚未更新 PATH 的问题。项目镜像安装的是 CPU 版 PyTorch，因此本版不依赖容器 GPU 支持。

也可双击 `docker-launch.cmd` 启动容器。Docker 镜像已实际构建成功，并在临时测试容器中通过模型流水线验证和 `/api/health` 验证，报告保存为 `evaluation/docker-model-smoke.json`。测试容器已停止，当前 8000 地址仍是保留原有文献库的本地 Python 服务。

下文“默认演示模式”指新用户从 `.env.example` 开始的默认配置，本机 `.env` 已切换为真实模型。

### 中文概括性问题的检索修复

中文的“局限在哪”“解决什么问题、采用什么方法”会附加对应的英文研究主题词，帮助召回英文论文的 Future Directions、Abstract、Introduction 和方法正文。证据检查不再仅判断片段数量：这两类问题缺少主题线索时会触发一次补检索。局限回答要求区分作者明确局限、未来工作和证据推断，也不能把相关工作对其他方法的批评当作本论文局限。

该检查是主题线索检查，不是完整的事实支持判定。相关回归测试通过；真实 MF-GIA 文献的本地检索结果记录在 `evaluation/retrieval-regression-mf-gia.json`。真实生成复测需要用户明确授权将论文片段发送给 DeepSeek。

本地优先的科研文献工作台：PDF 解析 → 页内分块 → BM25 + FAISS → RRF 排名融合 → 重排序 → LangGraph 编排 → 带证据回答。提供文献检索、问答、指定文献对比、会话历史、任务进度和网页界面。

**没有 API Key 也能运行。** 默认只返回原文摘录，不把演示结果称为大模型总结。默认向量是确定性词项哈希，不具备语义模型能力；默认重排序是词项重合度。配置 API 或本地模型后可以替换这两部分。

## 快速开始（Windows）

建议使用 Python 3.12。打开 PowerShell，进入本项目目录：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m scripts.seed_demo
.\start.ps1
```

打开 http://127.0.0.1:8000 。也可以在页面点击“载入示例文献”。示例为明确标注的合成材料，不能当作真实论文或真实科研评测数据。

已有依赖时也可双击 `launch.cmd`。前台服务按 Ctrl+C 停止。本机已启动后台服务，可以先运行 `.\stop.ps1` 再启动，避免端口冲突。

如果 PowerShell 不允许运行脚本，直接运行：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

项目在本机已创建 `.venv` 并安装依赖；如果它被移动到别处，应重建虚拟环境。若 `ensurepip` 初始化失败但 `.venv/Scripts/python.exe` 已生成，可用另一套已带 pip 的 Python 执行 `python -m pip --python .venv/Scripts/python.exe install -r requirements.txt`。

## 接入你的 API

编辑 `.env`，使用支持 `POST /chat/completions` 的服务。地址填到 `/v1` 或服务商要求的 API 根路径，不要填完整 `/chat/completions`：

```dotenv
LLM_MODE=api
LLM_BASE_URL=https://你的服务地址/v1
LLM_MODEL=服务商提供的模型名
LLM_API_KEY=你的Key
```

保存后重启后端。只切换生成模型不需要重建文献索引。所有 Key 只在后端读取，不通过网页设置，不存进 SQLite，`.env` 不应提交进 Git。

### 已接入 DeepSeek 的低成本配置

截至 2026-10-12，本机已使用用户提供的 Key 实测 `deepseek-flash`，并配置：

```dotenv
LLM_MODE=api
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_THINKING=disabled
LLM_MAX_TOKENS=4096
```

关闭思考模式减少额外输出；任务路由输出最多 384 tokens，回答最多 4096 tokens。回答触及上限时，在相同上限内自动重新生成一次简洁版本；重试仍被截断则返回明确错误，避免把截断的输出当作完整结论。路由不重试，失败时按规则选择任务。每次调用的用量均计入 llm_usage。其他服务商应将 `LLM_THINKING` 设回 `default`，避免发送不支持的参数。

官方价格（人民币/百万 tokens）：非缓存输入空闲时段 1 元、高峰时段 2 元，输出分别 4 元/8 元。实际费用受缓存及计费时段影响，以服务商账单为准。当前页面：[DeepSeek 价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

首次真实生成测试使用合成文献，564 输入 + 92 输出 tokens，返回 2 条存在于证据集的引用，估算费用约 0.000932–0.001864 元。向量和重排序现已切换到文档开头列出的真实本地模型。`/api/chat` 的 `llm_usage` 返回各次调用的 token 用量；自动任务路由通常比指定“知识库问答”多一次模型调用。

模型接口协议：

- 生成：请求 `model/messages/temperature`，读取 `choices[0].message.content`。
- 自动路由尝试 `response_format: {"type":"json_object"}`；服务不支持时回退规则路由，问答仍可工作。
- 向量：请求 `model/input`，响应 `data[{index,embedding}]`。
- 重排序：请求 `model/query/documents/top_n`，响应 `results[{index,relevance_score}]`，必须包含全部候选。

不同服务商的重排序协议并不统一；若与你的服务不兼容，需要修改 `app/models.py` 的适配器。此版本尚未用真实 Key 验证你的服务商。

### 使用真正的向量模型

选项 A：Embedding API（可以与生成模型使用不同服务商和 Key）：

```dotenv
EMBEDDING_BACKEND=api
EMBEDDING_BASE_URL=https://你的向量服务地址/v1
EMBEDDING_MODEL=你的向量模型名
EMBEDDING_API_KEY=你的Key
```

选项 B：本地模型（首次下载模型需联网，占用磁盘和内存）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

```dotenv
EMBEDDING_BACKEND=local
LOCAL_EMBEDDING_MODEL=BAAI/bge-m3
RERANK_BACKEND=local
LOCAL_RERANK_MODEL=BAAI/bge-reranker-v2-m3
```

模型可换成本地路径或其他兼容模型。BGE-M3 与重排序模型在 CPU 上可能较慢，硬件需求应实际测量。当前已实测的组合是文档开头列出的 E5-small + BGE-reranker-base；这里的 BGE-M3 与 v2-m3 是可选配置，尚未实测。

选项 C：重排序 API：

```dotenv
RERANK_BACKEND=api
RERANK_BASE_URL=https://你的重排序服务地址/v1
RERANK_MODEL=你的模型名
RERANK_API_KEY=你的Key
```

**修改 Embedding 后端、模型或接口地址后，重启服务并点击“重建索引”。** 索引模型签名不一致时禁止查询和继续建库，避免把新旧向量混用。重建失败时原有向量保持不变。

## 使用流程

1. 上传文字型 PDF、UTF-8 TXT 或 Markdown。每个文件默认最多 20 MB、500 页。
2. 等待后台解析与向量生成完成。相同内容去重。
3. 提问并查看回答下方的原文证据。PDF 页码是文件的物理页码，不一定等于论文印刷页码。
4. 在左侧选择 2–5 篇论文，选择“文献对比”。每篇独立检索，避免证据只来自一篇论文。
5. 展开执行过程，查看任务路由、检索、证据检查、生成和引用编号校验。
6. 新会话清空当前对话；同一会话中的指代性追问继承上一任务的文献范围。显式选择新的文献可以改变范围；需要恢复全部范围时新建会话。
7. 文献卡片右侧“删除”会将它移出当前文献库和后续检索范围。通过“已删除文献”恢复；原文件、分块和历史引用保留。重新上传相同文件也会恢复，不重复建库。重建索引会同时更新已删除文献，以便之后恢复。

文献检索仅搜索已导入的知识库。没有接入外部论文搜索、自动下载、OCR、复杂表格/公式识别或跨页段落恢复。双栏 PDF 解析采用 pypdf layout 模式，仍需检查抽取质量。

## 架构与边界

```text
网页 / FastAPI
    ├── 上传 → 后台建库 → pypdf → 页内分块 → Embedding
    │                             ↓
    │                    SQLite（正文、向量、页码、任务）
    └── LangGraph
          plan → retrieve → check ──不足且仅执行一次补检索──┐
                    ↑                                      │
                    └──────────────────────────────────────┘
                              ↓
                         generate → validate
```

检索时从持久化向量构建内存 FAISS IndexFlatIP；BM25 同样按当前范围构建。两路各取最多 20 个候选，RRF 常数 60，重排序后问答取 6 个片段，对比每篇取 3 个。分块单位是字符（默认 1800 字符、重叠 240），不是 tokens。

无证据时最多补检索一次，然后返回证据不足。证据检查只判断是否存在候选，以及对比是否覆盖所选论文，不判断候选是否足以支持所有结论。引用校验检查编号是否存在；**编号有效不等于内容支持结论**。API 回答完全没有有效引用时回退原文摘录。

SQLite 保存会话和任务结果，支持重启后查看历史。当前未配置 LangGraph checkpointer，不支持服务崩溃后从中间节点恢复执行。重启会把未完成建库任务标记为失败。生产化持久队列和恢复机制可后续增加。

当前定位为个人/小规模单实例项目。使用单个 Uvicorn worker；会话锁、后台任务都在单进程内。大量论文或多人高并发时，应改用缓存索引、持久队列和独立检索服务。

## 测试与评测

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.evaluate
# 可选：生成回答供人工核验，API 模式会产生调用
.\.venv\Scripts\python.exe -m scripts.evaluate --generate
```

测试覆盖文本/PDF 导入、物理页码、内容去重、范围过滤、对比覆盖、会话持久化、无证据退出、引用编号、访问控制、模型变更、重建失败与接口格式。真实模型调用用模拟响应验证契约，不能替代真实服务集成验证。

交付验证：18 项测试通过、`pip check` 通过、Python/JavaScript 语法检查通过，真实 E5/BGE 模型冒烟测试通过；网页实际执行问答及两篇文献对比已验证。`requirements.lock.txt` 保存核心环境版本，`requirements.local.lock.txt` 保存包括本地模型的已安装版本。

`evaluation/demo_cases.json` 为合成示例。请为真实论文建立 `question` 和 `gold[{title,page}]` 标注，再执行：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --cases evaluation/my_cases.json --output evaluation/my_results.json
```

输出三组消融结果：仅向量、混合检索、混合检索加重排序，报告页级 Recall@k、MRR 和时间。这里的相关性单位是“文献标题 + 物理页码”，并非严格的片段相关性；每篇文献的标题应唯一。

`--generate` 输出回答及人工评分空字段，回答正确率和引用支持率需人工标注后计算。演示哈希/词项重排结果不能用于声称语义检索效果提升。没有生成虚构的科研指标。

## Docker 与服务器

```powershell
Copy-Item .env.example .env  # 已有配置则跳过，避免覆盖
docker compose up --build -d
```

容器使用非 root 用户，命名卷保存文献、SQLite 和模型缓存。默认映射到服务器本机 `127.0.0.1:8000`；对外访问可通过 SSH 隧道，或另行配置 HTTPS 反向代理。

服务器使用前在 `.env` 设置较长的随机 `APP_ACCESS_TOKEN`，重建容器后在网页“访问令牌”中输入。令牌只保存在浏览器 sessionStorage；启用后 API 文档关闭。所有资料属于同一个共享文献库，令牌不是多用户权限隔离。

本机已安装 Docker Desktop 和 WSL。Dockerfile 已安装 CPU 版 PyTorch 和本地模型依赖；Compose 将 `./models` 只读挂载到 `/app/models`，因此构建上下文不包含权重。先运行 `scripts.download_models` 下载权重，再使用本机 `.env` 中的相对模型路径启动。

## 文件结构

```text
app/config.py       环境变量和后端设置
app/store.py        SQLite 持久化、任务、会话
app/library.py      解析、建库、FAISS/BM25 检索、重建
app/models.py       生成、Embedding、Reranker 适配器
app/agent.py        LangGraph 路由与多步工作流
app/main.py         FastAPI 接口
app/static/         无构建步骤的网页与合成示例
scripts/            示例导入与检索消融评测
tests/              集成与契约测试
```

API 文档在本地 `/docs`；核心接口为 `/api/papers`、`/api/jobs/{id}`、`/api/search`、`/api/chat`、`/api/sessions/{id}`、`/api/index/rebuild`。
