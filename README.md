# LLM Inference Gateway

一个把“业务代码直连 LLM API”收拢为平台能力的后端网关：统一入口、租户治理、精确缓存、确定性路由、首包前 fallback，以及可复盘的成本与决策记录。

当前已实现：Provider 接入与首包前 fallback、Provider 级熔断器、MySQL 计量、租户限流与月度 Token 配额、精确响应缓存、硬约束 + 三因子评分路由、结构化 trace 查询。语义缓存、语义路由和 bandit 仍在后续阶段。

## 架构与请求链路

```text
Client
  │
  ▼
[API 入口] 请求体校验 → 提取 tenant_id / 逻辑模型
  │
  ▼
[限流与配额] 租户请求令牌桶 + 月度 Token 配额（超限 429，发生在缓存/路由之前）
  │
  ▼
[精确缓存] 低 temperature 非流式请求命中 → 直接返回，cost=0、cache_hit=true、记录 saved_cost_usd
  │  未命中
  ▼
[路由决策] 硬约束过滤（上下文/tool/JSON/熔断 OPEN）→ cost/latency/health 评分 → 有序候选链
  │
  ▼
[Provider 容错] 申请熔断许可；按候选链调用；fallback 只发生在首包之前；结果回写熔断器；流式边收边转发
  │
  ▼
[可观测回写] 写 UsageRecord + RequestTrace（均为元数据，不保存原始 messages）
  │
  ▼
GET /v1/traces/{request_id} 查询完整决策链
```

### 五个模块的职责

| 模块 | 一句话职责 |
| --- | --- |
| API 入口与编排（`app/api/`、`app/main.py`、`app/core/`） | 校验请求、提取租户与逻辑模型，按“限流 → 缓存 → 路由 → Provider → 计量/trace”的顺序编排一次调用。 |
| Provider 接入与容错（`app/providers/`） | 把不同上游封装为统一 Provider，按熔断许可执行首包前 fallback，并把基础设施失败反馈给健康状态机。 |
| 缓存与限流（`app/cache/`、`app/limiting/`） | 在调用上游前拦截重复请求和超预算租户，分别解决“重复花钱”和“预算失控”的问题。 |
| 路由决策（`app/routing/`） | 先用上下文窗口、tool-use、JSON 能力和熔断 OPEN 状态做硬过滤，再用成本/延迟/健康度评分生成有序候选链。 |
| 计量与观测（`app/metering/`、`app/tracing/`） | 把每次调用的 token、成本、延迟、命中与路由链写入 MySQL，供聚合查询和单请求复盘。 |

## 三个关键 Trade-off

### 1. 缓存顺序：先限流/配额，再查缓存

过期或超预算租户不能靠缓存命中绕过入口治理，所以限流和月度配额检查放在缓存之前。代价是缓存命中请求仍要付出令牌桶检查和一次配额聚合读取；并且缓存命中仍然写入 `UsageRecord`（`cost_usd=0`、`cache_hit=True`、`saved_cost_usd`），命中请求的 token 也继续计入月度用量，避免命中率统计和配额口径被缓存扭曲。

### 2. Fallback 边界：只在首包之前切换上游

非流式请求遇到 429/5xx、连接错误或超时可以在候选链内 fallback；400/401 这类请求或鉴权错误立即失败，不浪费后续候选。流式请求一旦已经向客户端转发过任意 SSE 数据（首包已提交），上游中断时就结束流并返回错误事件，不再切换 Provider，因为此时切换会导致同一响应混入两个模型的内容或重复 token。代价是首包之后发生的上游故障无法透明重试，需要客户端自行处理不完整响应。

### 3. 限流近似性：不预留、不回滚

请求令牌桶是每个进程内的内存实现，不跨实例共享；月度配额检查读取的是请求入口时已经落库的聚合快照。因为配额没有 token 预留和失败回滚，并发窗口里多个请求可能同时读到未超限快照并一起放行，从而短暂超过月度配额。这个取舍换来了实现简单、无 Redis 依赖和可解释的失败边界；如果要多实例强一致限流，应把令牌桶和配额计数下沉到 Redis。

## 存储选型：这个阶段为什么换到 MySQL，而不是 SQLite 或 Redis

计量和 trace 是需要长期保留、可聚合、可审计的数据，所以这一阶段把它们从本地 SQLite 换到 MySQL：`UsageRecord` 和 `RequestTrace` 使用 InnoDB 事务、`utf8mb4` 字符集和 `DECIMAL(20, 12)` 成本列，按租户、模型、时间范围聚合以及按 `request_id` 点查都由数据库完成。SQLite 适合单机演示，但文件锁和单进程边界不适合继续演进成共享的持久化层；MySQL 则能作为独立服务承载证据数据，部署和备份边界更清晰。Redis 更适合高并发的令牌桶、配额计数和热缓存，但作为计量/trace 的持久账本需要额外的落盘与审计方案，因此这一阶段只把 MySQL 作为持久存储，限流桶和精确响应缓存仍在进程内。

需要明确：换 MySQL 不会自动让网关变成可多实例部署。当前租户令牌桶、精确响应缓存、Provider 健康/熔断状态和配额检查仍保存在每个进程内；多实例前必须把这些状态迁到 Redis 或其他共享存储，并重新验证限流与熔断语义。另外，MySQL 连接需要显式提供 `GATEWAY_MYSQL_PASSWORD`；数据库表结构由应用启动时自动创建和补齐，不包含历史数据迁移脚本。

## 接口与行为速查

### `POST /v1/chat/completions`

- 租户标识来自 `metadata.tenant_id`；`metadata` 不进入缓存 key，但透传给上游。
- 精确缓存 key：`tenant_id + 逻辑模型 + 规范化 messages + temperature + max_tokens + tools + tool_choice + response_format` 的 SHA-256；仅缓存 `temperature is None` 或 `<= GATEWAY_CACHE_MAX_TEMPERATURE`（默认 `0.2`）的非流式请求。
- 缓存命中：`cost_usd=0.0`、`cache_hit=True`，`saved_cost_usd` 按缓存响应的上游模型单价估算；未配置单价时 `saved_cost_usd=None` 且 `estimated=True`。
- 路由硬约束：模型映射、上下文窗口、tool-use 能力、严格 JSON 能力、熔断器 OPEN 任一不满足即排除；软评分为 `0.4 * cost_score + 0.3 * latency_score + 0.3 * health_score`（权重可配置），延迟使用 `alpha=0.2` 的 EWMA，health 来自熔断器状态注册表。所有候选被排除或分数低于阈值时返回 `503`、`error.code="no_route_available"`，不会静默降级。
- 熔断器按 Provider 名称（不是 upstream_model）维护 `CLOSED / HALF_OPEN / OPEN`：429、5xx、超时和连接错误等基础设施失败计入健康失败；400/401/403、缺少 API Key 或模型映射缺失不计入。连续健康失败达到阈值后进入 OPEN，在路由硬约束阶段被排除（`reason="circuit_open"`），不会调用上游；冷却到期后进入 HALF_OPEN，最多放行 `GATEWAY_CIRCUIT_HALF_OPEN_MAX_PROBES` 个探测请求，其余候选被跳过并记录原因。探测成功回到 CLOSED，探测失败重新 OPEN；全部候选 OPEN 时返回 `503`、`error.code="no_route_available"`。流式请求仅在首包提交前的基础设施失败计入健康失败，首包后中断会释放许可、不打开熔断器。
- 流式请求使用 SSE 边收边转发；只在首包前 fallback。缺失 usage 的流式结果按 token 估算并标记 `estimated=True`。
- 超限返回 `429`，带整数秒 `Retry-After`；`limit_type` 为 `request_rate` 或 `monthly_tokens`。月度配额在请求入口做近似检查，不做 token 预留。

主要配置项：`GATEWAY_CANDIDATES`、`GATEWAY_MODEL_PRICING`、`GATEWAY_MYSQL_HOST`（默认 `127.0.0.1`）、`GATEWAY_MYSQL_PORT`（默认 `3306`）、`GATEWAY_MYSQL_USER`（默认 `gateway`）、`GATEWAY_MYSQL_PASSWORD`（必填，没有默认值）、`GATEWAY_MYSQL_DATABASE`（默认 `llm_gateway`）、`GATEWAY_MYSQL_POOL_SIZE`（默认 `10`）、`GATEWAY_MYSQL_POOL_TIMEOUT_SECONDS`（默认 `5`）、`GATEWAY_MYSQL_POOL_RECYCLE_SECONDS`（默认 `1800`）、`GATEWAY_MYSQL_CONNECT_TIMEOUT_SECONDS`（默认 `5`）、`GATEWAY_RATE_LIMIT_CAPACITY`、`GATEWAY_RATE_LIMIT_REFILL_PER_SECOND`、`GATEWAY_MONTHLY_TOKEN_QUOTA`、`GATEWAY_CACHE_MAX_TEMPERATURE`、`GATEWAY_ROUTING_COST_WEIGHT`、`GATEWAY_ROUTING_LATENCY_WEIGHT`、`GATEWAY_ROUTING_HEALTH_WEIGHT`、`GATEWAY_ROUTING_SCORE_THRESHOLD`、`GATEWAY_ROUTING_LATENCY_EWMA_ALPHA`、`GATEWAY_CIRCUIT_FAILURE_THRESHOLD`（默认 `5`）、`GATEWAY_CIRCUIT_OPEN_SECONDS`（默认 `30`）、`GATEWAY_CIRCUIT_HALF_OPEN_MAX_PROBES`（默认 `1`）。环境变量模板见 `.env.example`。

### `GET /v1/metering/summary?tenant_id=&logical_model=&from=&to=`

按租户、逻辑模型、时间范围聚合返回 `total_requests`、`total_input_tokens`、`total_output_tokens`、`total_cost_usd`、`cache_hit_count`。缺少单价时 `total_cost_usd` 为 `null`，不把未知成本静默算成 0。

### `GET /v1/traces/{request_id}`

返回完整决策链的元数据：`cache_hit`、`limiting`（限流/配额结果与剩余量）、`routing`（候选链、各因子分数、排除原因、路由耗时，候选含 `circuit_state` 与 `probe_required`）、`actual_provider`、`fallback_triggered`、`attempted_providers`、`skipped_providers`、`half_open_probe_triggered`、`usage_record`。不保存也不返回原始 `messages` 内容。未找到时返回 `404`、`error.code="trace_not_found"`。

trace 中 `routing` 为 `null` 表示缓存命中（未经过路由）；`fallback_triggered=true` 等价于 `attempted_providers` 长度大于 1，且 `actual_provider` 是最后一个成功尝试的 Provider。

```json
{
  "request_id": "chatcmpl-demo",
  "tenant_id": "demo-tenant",
  "logical_model": "deepseek-chat",
  "cache_hit": false,
  "limiting": {
    "allowed": true,
    "limit_type": null,
    "retry_after_seconds": 0.0,
    "remaining_quota": 1000000,
    "rate_limit_remaining_tokens": 59
  },
  "routing": {
    "candidates": [
      {"provider": "mock-primary", "upstream_model": "deepseek-chat", "score": 1.0, "provider_index": 0, "cost_score": 1.0, "latency_score": 1.0, "health_score": 1.0, "circuit_state": "closed", "probe_required": false},
      {"provider": "mock-fallback", "upstream_model": "deepseek-chat", "score": 1.0, "provider_index": 1, "cost_score": 1.0, "latency_score": 1.0, "health_score": 1.0, "circuit_state": "closed", "probe_required": false}
    ],
    "excluded": [],
    "routing_latency_ms": 0.13
  },
  "actual_provider": "mock-fallback",
  "fallback_triggered": true,
  "attempted_providers": ["mock-primary", "mock-fallback"],
  "skipped_providers": [],
  "half_open_probe_triggered": false,
  "usage_record": {
    "request_id": "chatcmpl-demo",
    "tenant_id": "demo-tenant",
    "logical_model": "deepseek-chat",
    "provider": "mock-fallback",
    "upstream_model": "deepseek-chat",
    "input_tokens": 11,
    "output_tokens": 7,
    "cost_usd": 0.00001067,
    "saved_cost_usd": null,
    "latency_ms": 437.8,
    "routing_latency_ms": 0.13,
    "ttft_ms": null,
    "cache_hit": false,
    "estimated": false
  }
}
```

## 本地跑通一条完整链路（curl）

先在本地准备一个 MySQL 8 实例（已有 MySQL 可跳过此命令，把下面的环境变量指向已有实例）：

```bash
docker run -d --name llm-gateway-mysql \
  -e MYSQL_ROOT_PASSWORD=root \
  -e MYSQL_DATABASE=llm_gateway \
  -e MYSQL_USER=gateway \
  -e MYSQL_PASSWORD=gateway-test-password \
  -p 127.0.0.1:3306:3306 mysql:8.0
```

准备三个终端，都在 `llm-gateway` 目录下。准备两个本地 mock 上游：主上游固定返回 503，fallback 上游返回 200，用来同时观察候选链和 fallback 标志。

```bash
# 终端 A：主上游，故意返回 503
python scripts/mock_upstream.py --port 9001 --status 503

# 终端 B：fallback 上游
python scripts/mock_upstream.py --port 9002 --status 200 --content fallback-ok
```

终端 C 配置环境并启动网关（Bash/macOS/Linux；Windows 请用下方 PowerShell 版本）：

```bash
export GATEWAY_CANDIDATES='[
  {"name":"mock-primary","base_url":"http://127.0.0.1:9001","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}},
  {"name":"mock-fallback","base_url":"http://127.0.0.1:9002","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}}
]'
export MOCK_API_KEY=local-demo
export GATEWAY_MODEL_PRICING='{"deepseek-chat":{"input_usd_per_million_tokens":0.27,"output_usd_per_million_tokens":1.1}}'
export GATEWAY_MYSQL_HOST=127.0.0.1
export GATEWAY_MYSQL_PORT=3306
export GATEWAY_MYSQL_USER=gateway
export GATEWAY_MYSQL_PASSWORD=gateway-test-password
export GATEWAY_MYSQL_DATABASE=llm_gateway
uvicorn app.main:app --host 127.0.0.1 --port 18000
```

Windows PowerShell 的终端 C：

```powershell
$env:GATEWAY_CANDIDATES = '[{"name":"mock-primary","base_url":"http://127.0.0.1:9001","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}},{"name":"mock-fallback","base_url":"http://127.0.0.1:9002","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}}]'
$env:MOCK_API_KEY = 'local-demo'
$env:GATEWAY_MODEL_PRICING = '{"deepseek-chat":{"input_usd_per_million_tokens":0.27,"output_usd_per_million_tokens":1.1}}'
$env:GATEWAY_MYSQL_HOST = '127.0.0.1'
$env:GATEWAY_MYSQL_PORT = '3306'
$env:GATEWAY_MYSQL_USER = 'gateway'
$env:GATEWAY_MYSQL_PASSWORD = 'gateway-test-password'
$env:GATEWAY_MYSQL_DATABASE = 'llm_gateway'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 18000
```

终端 D 执行调用 → trace → summary（Bash/macOS/Linux，需要 `curl` 和 `python`）：

```bash
RESPONSE=$(curl -sS -X POST http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"Explain the gateway in one sentence."}],"temperature":0,"max_tokens":64,"metadata":{"tenant_id":"demo-tenant"}}')
echo "$RESPONSE"

REQUEST_ID=$(printf '%s' "$RESPONSE" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -sS "http://127.0.0.1:18000/v1/traces/${REQUEST_ID}" | python -m json.tool
curl -sS "http://127.0.0.1:18000/v1/metering/summary?tenant_id=demo-tenant" | python -m json.tool
```

Windows PowerShell 的终端 D：

```powershell
$payload = '{"model":"deepseek-chat","messages":[{"role":"user","content":"Explain the gateway in one sentence."}],"temperature":0,"max_tokens":64,"metadata":{"tenant_id":"demo-tenant"}}'
Set-Content -Path payload.json -Value $payload -Encoding ascii
$chat = & curl.exe -sS -X POST http://127.0.0.1:18000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@payload.json"
$chat
$requestId = ($chat | ConvertFrom-Json).id
& curl.exe -sS "http://127.0.0.1:18000/v1/traces/$requestId"
& curl.exe -sS "http://127.0.0.1:18000/v1/metering/summary?tenant_id=demo-tenant"
```

预期结果：调用响应里的 `content` 是 `fallback-ok`；trace 的 `routing.candidates` 包含 `mock-primary` 和 `mock-fallback`，`actual_provider="mock-fallback"`、`fallback_triggered=true`、`attempted_providers=["mock-primary","mock-fallback"]`，`usage_record` 含 token、成本与路由耗时。mock 上游固定返回 `id="chatcmpl-demo"`，执行一次调用后立即执行 trace 查询即可。

## 测试

测试会把 `usage_records` 和 `request_traces` 表 `DROP` 后重建，必须使用专用的 `*_test` 数据库；测试 fixture 会拒绝其他库名。可在本地启动一个测试 MySQL：

```bash
docker run -d --name llm-gateway-mysql-test \
  -e MYSQL_ROOT_PASSWORD=root \
  -e MYSQL_DATABASE=llm_gateway_test \
  -e MYSQL_USER=gateway \
  -e MYSQL_PASSWORD=gateway-test-password \
  -p 127.0.0.1:3306:3306 mysql:8.0
pytest -q
```

测试 fixture 默认连接 `127.0.0.1:3306`、用户 `gateway`、库 `llm_gateway_test`；若 MySQL 在别处，请设置 `GATEWAY_MYSQL_*` 环境变量（`GATEWAY_MYSQL_PASSWORD` 必须显式提供，测试 fixture 的默认值只用于本地测试）。需要先安装依赖：`pip install -r requirements.txt`。

当前测试覆盖：Provider 协议与 fallback 边界、流式转发与 usage 估算、MySQL 计量成本与聚合边界、限流/月度配额、精确缓存 key/命中成本、路由硬约束/评分/权重与 `NoRouteAvailable`、熔断器状态机/并发探测/失败分类/配置/路由排除/trace 字段、trace 元数据与命中/fallback/流式链路。最近一次完整运行结果：`80 passed, 1 warning`（warning 来自 FastAPI TestClient 的 StarletteDeprecationWarning）。
