# PaperTrail 组件级评测与消融报告（4-Dimensional Agent Harness）

- 运行模式：`live-api` | Embedding：`local` | Reranker：`local`

## 1. NLU 意图路由与查询改写
- 样本数：100 | **Intent 分类准确率：95.0%** | **Query 改写/关键词覆盖率：95.0%**

## 2. 检索链路逐层消融（Recall@5 & MRR）
| 检索阶段 | Recall@5 (%) | MRR | 平均耗时 (s) |
|---|---:|---:|---:|
| `dense_only` | 44.00% | 0.2460 | 0.1508s |
| `hybrid_rrf` | 77.00% | 0.5223 | 0.0493s |
| `hybrid_rerank` | 83.00% | 0.6133 | 3.9799s |
| `hybrid_rerank_bilingual` | 93.00% | 0.7732 | 3.8010s |
- 消融增量：BM25 混合 `+33.00 pts` | Rerank `+6.00 pts` | 双语改写 `+10.00 pts` | 总增益 **`+49.00 pts`**

## 3. 边界护栏与反思拒答（Guardrails & Reflect）
- 样本数：55 | **总体拒答准确率：100.0%** | 越界/注入拦截率：100.0% | 无答案拒答率：100.0%

## 4. 多轮对话管道与多级记忆压缩（Memory Compression）
- 评测规模：25 组对话（共 100 turns）
- **Pipeline Success Rate：85.0%** | **多轮范围一致性：100.0%** | **引用绑定率：100.0%**
- **多级记忆压缩平均节省 Token：49.6%**（触发压缩轮次：29）
