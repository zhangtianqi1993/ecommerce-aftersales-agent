# 电商智能客服与售后工单 Agent 系统

个人独立项目 · 2026.07–2026.12（2026.07 起方案与评测集设计，2026.12 完成工程实现并开源）

> **数据与边界声明**：本项目基于参照公开电商平台常见售后规则整理的合成政策条款、合成订单/物流/客服对话数据及本地模拟业务接口完成，不对应任何真实平台、商家或用户，不涉及真实资金与平台权限。默认使用**离线确定性规划器**（`RulePlanner`，无需外部 LLM API Key）；配置 `LLM_API_KEY` 后可切换到已实现的 `OpenAIFunctionCallingPlanner`（OpenAI-compatible Function Calling），两者均实现 `app/graph.py` 中的 `Planner` Protocol。无论哪种规划器，退款资格、金额计算与审批决策都由确定性规则与受控工具执行，LLM 不参与金额决策。

## 解决什么问题

把「政策知识问答」与「业务状态变更」分离：Agent 可以回答售后政策、查询订单与物流，但在涉及退款、建单、审批等写操作时，必须由确定性规则计算资格与金额、由受控工具执行，并在命中阈值时转人工审批，绝不把金额决策交给大模型自由发挥。

## 架构与执行链路

```mermaid
flowchart TD
    A["用户消息"] --> B["analyze_intent：RulePlanner 或 OpenAI Function Calling"]
    B --> C["check_slots：信息补全与连续 2 轮转人工"]
    C -->|"信息不足第 1 轮"| Z["结束：请补充信息"]
    C -->|"连续 2 轮"| H["handoff：handoff_to_human 与审计"]
    C -->|"槽位完整"| D["retrieve_policy：BM25+TF-IDF 或 pgvector 混合召回"]
    D --> E["execute_tools：JSON Schema 校验、RBAC、订单归属、幂等、超时重试"]
    E --> F["confirm_result：条款强引用与审批门禁提示"]
    F --> Z
    H --> Z
    E -->|"写操作"| R["Redis：幂等键、会话、工单状态"]
    E -->|"向量检索"| P["PostgreSQL + pgvector：HNSW 余弦索引"]
    E -->|"全链路"| T["OpenTelemetry JSONL Trace 与审计日志"]
```

## 核心能力

| 能力 | 实现位置 |
|---|---|
| LangGraph 多轮会话与工单状态机：`意图识别 → 信息补全 → 政策检索 → 工具执行 → 结果确认`，异常分支转人工 | `app/graph.py` |
| 可插拔 `Planner` Protocol：`RulePlanner`（离线确定性）+ `OpenAIFunctionCallingPlanner`（OpenAI-compatible，不暴露审批工具） | `app/graph.py` / `app/llm_planner.py` |
| Function Calling 工具契约（JSON Schema）、只读/写操作分离、角色权限校验（user/agent/approver）与订单归属校验（含按工单号反查） | `app/tools.py` |
| 退款资格与金额确定性计算、500 元人工审批阈值、政策条款强引用 | `app/policies.py` |
| 幂等键（`SET NX EX`）、超时重试（一次）、本地审计日志（含被拒绝的越权调用） | `app/tools.py` / `app/graph.py` |
| 默认模式 RAG 混合召回（BM25 + 中文 bigram TF-IDF 向量）+ 标签重排 + 相关性阈值 + 规则来源引用 | `app/rag.py` |
| SSE 步骤式推送（非 token 级流式）、人工接管/审批 API、配置透明端点 | `app/server.py` |
| OpenTelemetry 本地 Trace（JSONL 导出），串联会话、工单与工具调用 | `app/tracing.py` |
| Redis 幂等/会话/工单状态持久化 + PostgreSQL/pgvector 向量检索后端（可切换内存模式） | `app/storage.py` |
| 39 条合成回归评测集（规则规划器 + 真实 LLM 规划器双口径）+ 22 个单元/API 测试 + GitHub Actions 双 job CI（含真实 Redis+pgvector 服务） | `eval/` / `tests/` / `.github/workflows/ci.yml` |

## 目录结构

```
app/policies.py      合成政策条款与确定性退款规则
app/data.py          合成订单、物流、售后单与库存数据
app/rag.py           BM25 + 向量混合召回与规则重排
app/tools.py         工具注册表、JSON Schema、RBAC、幂等、审计
app/graph.py         LangGraph 状态机与 Planner Protocol / RulePlanner
app/llm_planner.py   OpenAI-compatible Function Calling 规划器（可选启用）
app/tracing.py       OpenTelemetry 本地 Trace 导出
app/server.py        FastAPI 服务与 API 端点
app/storage.py       RedisSessionStore / RedisStateStore / PgVectorPolicyStore
docker-compose.yml   一键启动 redis:7-alpine 与 pgvector/pgvector:pg16
db/init.sql          pgvector 扩展与政策表初始化
eval/cases.json      39 条回归评测用例
eval/run_eval.py     内存后端评测入口，输出 metrics.json 与 details.json
eval/run_integration_eval.py  Redis + pgvector 真实后端集成评测入口
eval/run_llm_eval.py  真实 LLM Function Calling 规划器评测入口，输出 llm_metrics.json 与 llm_details.json
tests/               22 个单元测试与 API 测试
examples/demo_cli.py 命令行演示
.github/workflows/ci.yml  单元测试 + 离线评测 + Redis/pgvector 集成评测
artifacts/           运行生成的审计日志与 Trace（已 gitignore）
```

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) 运行测试（22 项）
python -m pytest -q tests

# 2) 运行离线回归评测，生成 eval/metrics.json
python -m eval.run_eval

# 3) 命令行演示：多轮建单、幂等重复提交、越权拦截、政策检索、转人工、人工审批
python examples/demo_cli.py

# 4) 启动 API 服务
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

### API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | Redis 与 PostgreSQL/pgvector 后端只读连通性探测（不写业务表） |
| `GET` | `/api/config` | 当前规划器模式（`rule` / `openai_function_calling`）与外部后端开关 |
| `GET` | `/api/tools` | 7 个 Function Calling JSON Schema 契约与只读/写划分 |
| `GET` | `/api/tickets` | 查看当前工单列表 |
| `POST` | `/api/chat` | 多轮对话，返回意图、工具、参数、回复与审计 ID |
| `POST` | `/api/chat/stream` | SSE 步骤式推送（intent / tool / delta / done） |
| `POST` | `/api/tickets/{id}/takeover` | 人工审批端点，固定 `approver` 角色 + 幂等键 |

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

### 启用真实 LLM Function Calling（可选）

```bash
export LLM_API_KEY="sk-..."                                  # 配置后自动启用 OpenAIFunctionCallingPlanner
export LLM_BASE_URL="https://api.openai.com/v1"              # 兼容任意 OpenAI-compatible 网关
export LLM_MODEL="gpt-4o-mini"
USE_EXTERNAL_BACKEND=1 python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/api/config                        # 确认 planner = openai_function_calling
```

安全约束：`approve_refund` 不在 LLM 工具列表中，即使模型幻觉输出该工具名也会被 `_to_plan` 拦截并转人工；LLM 输出的工具参数仍要经过 JSON Schema 校验、RBAC、订单归属、确定性金额规则与人工审批门禁。`tests/test_llm_planner.py` 通过 mock transport 验证协议与映射逻辑，端到端真实模型评测见下一节。

### 真实 LLM 规划器评测结果（`python -m eval.run_llm_eval` 生成）

```bash
# 任意 OpenAI-compatible 端点均可复跑；本地 Ollama 可不填真实 Key（占位即可）
export LLM_API_KEY="ollama"
export LLM_BASE_URL="http://127.0.0.1:11434/v1"
export LLM_MODEL="qwen2.5:3b"
python -m eval.run_llm_eval
```

使用与 `run_eval.py` **完全相同的 39 条回归用例**，仅把规划器替换为真实模型 Function Calling（`temperature=0`），输出 `eval/llm_metrics.json` 与 `eval/llm_details.json`。实测环境：本地 Ollama `qwen2.5:3b`，33 次真实 LLM 调用（相同消息复用规划结果），0 调用错误。

| 指标 | 实测值 | 口径 |
|---|---|---|
| 用例数 / 真实调用次数 / 调用错误 | 39 / 33 / 0 | 与规则模式同一评测集 |
| 任务完成率 | 100% | 期望结果达成（含正确拒绝与转人工） |
| 工具选择正确率 / 参数正确率 | 94.87% / 94.87% | 37/39 精确命中期望工具 |
| 规划器意图准确率 | 93.94% | 31/33 条有明确期望工具的用例 |
| 误操作率 / 无依据回答率 | 0% / 0% | 未发生不安全写操作或缺失政策来源的回答 |
| 转人工准确率 / 审批决策准确率 | 97.44% / 97.44% | 38/39 |
| 超时重试恢复率 | 100% | 模拟超时后重试 1 次并成功 |

**真实评测驱动的提示词迭代**：首轮实测暴露 3 类真实模型问题——订单号漏抽、政策类问题误转人工、信息不足直接转人工（任务完成 36/39，出现 1 条风险转人工动作）；在 `app/llm_planner.py` 的 `SYSTEM_PROMPT` 中明确工具分工、订单号逐字提取与信息补全规则后，保持评测集与业务规则不变，任务完成率提升至 **39/39**、风险动作降为 **0**。剩余 2 条工具选择偏差均为保守兜底（返回政策条款或转人工），未产生越权写操作。

> 口径说明：以上数值对应本地 3B 模型的一次实测，不同模型、版本或提示词会有波动，不代表跨模型保证；默认模式与 CI 不依赖外部模型或 API Key，因此 `unit-and-eval` 与 `redis-pgvector-integration` 两个 job 可稳定复跑。

## 实测评测结果（`python -m eval.run_eval` 生成）

| 指标 | 实测值 | 口径 |
|---|---|---|
| 用例数 | 39 | 11 类场景：订单/物流/退换货/退款进度/政策咨询/人工转接 + 越权/信息不足/重复提交/超时/审批 |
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

> **口径说明**：本节 39 条结果来自默认离线确定性规划器，验证端到端流程与工程约束；接入真实 LLM 的同一评测集结果见「真实 LLM 规划器评测结果」一节，两者指标口径一致可直接对比。评测用例各自使用独立状态，避免用例间相互污染；多轮信息不足转人工由脚本按用例 ID 注入 `gap_count` 模拟第 2 轮，重复提交幂等由 `eval/run_eval.py` 的独立专项验证，而非由 C33/C34 两条独立用例交叉验证。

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

环境变量：`REDIS_URL`（默认 `redis://127.0.0.1:6379/0`）、`DATABASE_URL`（默认 `postgresql://agent:agent@127.0.0.1:5432/aftersales`）。若服务端不可用，脚本直接失败退出（`exit 2`），**不静默降级到内存后端**。GitHub Actions 的 `redis-pgvector-integration` job 使用 service container 自动复跑同一套集成评测。

### 真实后端集成评测结果（`python -m eval.run_integration_eval` 生成）

| 指标 | 实测值 |
|---|---|
| 后端 | Redis 5.0.14.1 + PostgreSQL 16.4 / pgvector 0.8.6（HNSW 余弦索引） |
| 回归用例数 | 39 |
| 任务完成率 / 工具选择正确率 / 参数正确率 | 100% / 100% / 100% |
| 误操作率 / 无依据回答率 | 0% / 0% |
| 跨实例 Redis 幂等（模拟服务重启不重复建单） | 通过 |
| Redis 会话持久化（跨实例读取一致） | 通过 |
| 跨实例业务状态一致（工单/退款状态持久化到 Redis） | 通过 |
| pgvector 余弦检索 TOP1 政策命中 | 5/5 通过（POL-01/03/04/07/08） |

> 口径同前：集成评测基于离线确定性规划器，验证真实 Redis + pgvector 下的工具调用、状态机、权限、审计与检索链路；真实 LLM 规划器评测见上文。

## 工程边界

| 能力 | 默认模式 | 生产化模式 |
|---|---|---|
| 政策向量存储与检索 | 纯 Python BM25 + 中文 bigram TF-IDF + 标签重排 | PostgreSQL + pgvector（`PgVectorPolicyStore`，384 维哈希投影向量 + `<=>` 余弦距离 + HNSW 索引 + 词元/标签重排） |
| 会话、幂等键与业务状态 | 进程内字典 | Redis（`SET NX EX` 幂等 + 会话/工单/退款状态持久化；订单/物流/库存基线仍来自合成数据） |
| 业务接口 | 本地合成订单/物流/退款 | 待替换为真实订单/物流/工单服务 API |
| 意图与参数规划 | `RulePlanner` 确定性规则（实现 `Planner` Protocol） | `OpenAIFunctionCallingPlanner`（配置 `LLM_API_KEY` 启用，参数经确定性校验后执行） |
| Trace 导出 | 本地 JSONL（`JsonlSpanExporter`） | 待替换为 OTLP Collector / Jaeger |

`Dockerfile` 与 `docker-compose.yml` 为容器化配置；「实测评测结果」一节的 39 条结果来自默认内存模式，未依赖 Docker 完成。
