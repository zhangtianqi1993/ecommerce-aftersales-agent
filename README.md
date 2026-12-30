# 电商智能客服与售后工单 Agent 系统

个人独立项目 · 2026.07–2026.12（2026.07 起方案与评测集设计，2026.12 完成工程实现并开源）

> **数据与边界声明**：本项目基于参照公开电商平台常见售后规则整理的合成政策条款、合成订单/物流/客服对话数据及本地模拟业务接口完成，不对应任何真实平台、商家或用户，不涉及真实资金与平台权限。默认使用**离线确定性规划器**（`RulePlanner`，无需外部 LLM API Key），并通过 `app/graph.py` 中的 `Planner` Protocol 预留 OpenAI-compatible 模型的 Function Calling 接入点（真实 LLM 实现待补）。

## 解决什么问题

把「政策知识问答」与「业务状态变更」分离：Agent 可以回答售后政策、查询订单与物流，但在涉及退款、建单、审批等写操作时，必须由确定性规则计算资格与金额、由受控工具执行，并在命中阈值时转人工审批，绝不把金额决策交给大模型自由发挥。

## 核心能力

| 能力 | 实现位置 |
|---|---|
| LangGraph 多轮会话与工单状态机：`意图识别 → 信息补全 → 政策检索 → 工具执行 → 结果确认 → 转人工` | `app/graph.py` |
| Function Calling 工具契约（JSON Schema）、只读/写操作分离、角色权限校验（user/agent/approver）与订单归属校验 | `app/tools.py` |
| 退款资格与金额确定性计算、人工审批阈值、政策条款强引用 | `app/policies.py` |
| 幂等键、超时重试（一次）、本地审计日志（含被拒绝的越权调用） | `app/tools.py` / `app/graph.py` |
| 默认模式 RAG 混合召回（BM25 + 中文 bigram TF-IDF 向量）+ 标签重排 + 相关性阈值 + 规则来源引用 | `app/rag.py` |
| SSE 步骤式推送（非 token 级流式）、人工接管/审批 API | `app/server.py` |
| OpenTelemetry 本地 Trace（JSONL 导出），串联会话、工单与工具调用 | `app/tracing.py` |
| Redis 幂等/会话持久化 + PostgreSQL/pgvector 向量检索后端（可切换内存模式） | `app/storage.py` |
| 39 条合成回归评测集 + 离线可复算指标 | `eval/` |

## 目录结构

```
app/policies.py    合成政策条款与确定性退款规则
app/data.py        合成订单、物流、售后单与库存数据
app/rag.py         BM25 + 向量混合召回与规则重排
app/tools.py       工具注册表、JSON Schema、RBAC、幂等、审计
app/graph.py       LangGraph 状态机与离线规划器
app/tracing.py     OpenTelemetry 本地 Trace 导出
app/server.py      FastAPI：/api/chat、/api/chat/stream、/api/tickets/{id}/takeover、/api/health
app/storage.py     RedisSessionStore 与 PgVectorPolicyStore（可选后端）
docker-compose.yml 一键启动 redis:7-alpine 与 pgvector/pgvector:pg16
db/init.sql        pgvector 扩展与政策表初始化
eval/cases.json    39 条回归评测用例
eval/run_eval.py   内存后端评测入口，输出 metrics.json 与 details.json
eval/run_integration_eval.py  Redis + pgvector 真实后端集成评测入口
tests/             15 个单元测试与 API 测试
examples/demo_cli.py  命令行演示
artifacts/         运行生成的审计日志与 Trace（已 gitignore）
```

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) 运行测试（15 项）
python -m pytest -q tests

# 2) 运行离线回归评测，生成 eval/metrics.json
python -m eval.run_eval

# 3) 命令行演示：多轮建单、幂等重复提交、越权拦截、政策检索、转人工、人工审批
python examples/demo_cli.py

# 4) 启动 API 服务
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

SSE 流式调用示例：

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"ORD-1001 七天无理由退货","session_id":"S-1","role":"user","user_id":"U-01"}'
```

人工审批示例（仅 `approver` 角色可执行，需幂等键）：

```bash
curl -X POST http://127.0.0.1:8000/api/tickets/TK-2002/takeover \
  -H "Content-Type: application/json" \
  -d '{"decision":"approve","idempotency_key":"idem-approve-001"}'
```

## 实测评测结果（`python -m eval.run_eval` 生成）

| 指标 | 实测值 | 口径 |
|---|---|---|
| 用例数 | 39 | 5 类核心场景 + 接口超时 / 重复提交 / 角色越权 / 信息不足 |
| 任务完成率 | 100% | 期望结果达成（含正确拒绝与转人工） |
| 工具选择正确率 | 100% | 实际调用工具与期望一致 |
| 参数正确率 | 100% | 订单号等关键参数与期望一致 |
| 误操作率 | 0% | 不应执行写操作时未发生写操作 |
| 无依据回答率 | 0% | 政策类回答均附条款来源且分数过阈值 |
| 转人工准确率 | 100% | 应转/不应转与实际一致 |
| 审批决策准确率 | 100% | 超过 500 元等阈值均进入 `pending_approval` |
| 超时重试恢复率 | 100% | 模拟超时后重试 1 次并成功 |
| 幂等无重复建单 | 通过 | 同一幂等键重复提交仅产生 1 个工单 |
| 角色审批门禁 | 通过 | 用户越权审批被拒，审批人执行成功 |

> **口径局限（重要）**：当前评测覆盖的是离线确定性规划器下的端到端流程与工程约束，**不等同于接入真实大模型后的 NLU 意图识别准确率**。接入真实 LLM 后需另建包含真实自然语言变体的评测集重跑。评测用例各自使用独立状态，避免用例间相互污染；多轮信息不足转人工由脚本按用例 ID 注入 `gap_count` 模拟第 2 轮，重复提交幂等由 `eval/run_eval.py` 的独立专项验证，而非由 C33/C34 两条独立用例交叉验证。

## Redis + pgvector 真实后端模式（已实测通过）

`app/storage.py` 已完整接入官方 `redis-py`、`psycopg`、`pgvector` 客户端，支持 Docker 或本机原生两种启动方式；`app/server.py` 通过 `USE_EXTERNAL_BACKEND=1` 切换外部后端。向量为 384 维字符 n-gram SHA-256 哈希投影（`text_to_vector`，非语义 embedding），用于验证 pgvector 存储、HNSW 索引与 `<=>` 余弦检索链路；如需语义检索可替换该函数接入真实 embedding 服务：

```bash
# 方式 A：Docker（Linux/macOS/Windows 均可）
docker compose up -d                      # redis:7-alpine + pgvector/pgvector:pg16

# 方式 B：Windows 原生安装（本项目实测环境）
# Redis 5.0.14.1 (MSI) 运行于 127.0.0.1:6379
# PostgreSQL 16.4 + pgvector 0.8.6 运行于 127.0.0.1:5432，库 aftersales，用户 agent

python -m eval.run_integration_eval       # 真实后端集成评测，输出 eval/integration_metrics.json
USE_EXTERNAL_BACKEND=1 python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/api/health     # 查看 redis / pgvector 连通状态
```

环境变量：`REDIS_URL`（默认 `redis://127.0.0.1:6379/0`）、`DATABASE_URL`（默认 `postgresql://agent:agent@127.0.0.1:5432/aftersales`）。若服务端不可用，脚本直接失败退出（`exit 2`），**不静默降级到内存后端**。

### 真实后端集成评测结果（`python -m eval.run_integration_eval` 生成）

| 指标 | 实测值 |
|---|---|
| 后端 | Redis 5.0.14.1 + PostgreSQL 16.4 / pgvector 0.8.6（HNSW 余弦索引） |
| 回归用例数 | 39 |
| 任务完成率 / 工具选择正确率 / 参数正确率 | 100% / 100% / 100% |
| 误操作率 / 无依据回答率 | 0% / 0% |
| 跨实例 Redis 幂等（模拟服务重启不重复建单） | 通过 |
| Redis 会话持久化（跨实例读取一致） | 通过 |
| pgvector 余弦检索 TOP1 政策命中 | 5/5 通过（POL-01/03/04/07/08） |

> 口径同前：评测基于离线确定性规划器，验证的是工具调用、状态机、权限、审计与检索链路的端到端工程约束，**不等同于接入大模型后的 NLU 准确率**。

## 工程边界

| 能力 | 默认模式 | 生产化模式 |
|---|---|---|
| 政策向量存储与检索 | 纯 Python BM25 + 中文 bigram TF-IDF + 标签重排 | PostgreSQL + pgvector（`PgVectorPolicyStore`，384 维哈希投影向量 + `<=>` 余弦距离 + HNSW 索引 + 词元/标签重排） |
| 会话与幂等键存储 | 进程内字典 | Redis（`SET NX EX` 幂等 + 会话状态持久化） |
| 业务状态与接口 | 进程内合成订单/物流/工单/退款字典 | 待替换为真实订单/物流/工单服务 API（当前多实例仅共享幂等键与会话上下文，不共享业务状态） |
| 意图与参数规划 | `RulePlanner` 确定性规则（实现 `Planner` Protocol） | 待实现 `Planner.plan()` 调用 OpenAI-compatible Function Calling |
| Trace 导出 | 本地 JSONL（`JsonlSpanExporter`） | 待替换为 OTLP Collector / Jaeger |

`Dockerfile` 与 `docker-compose.yml` 为容器化配置；「实测评测结果」一节的 39 条结果来自默认内存模式，未依赖 Docker 完成。
