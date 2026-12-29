# LLM Inference Gateway

一个把“业务代码直连 LLM API”收拢为平台能力的后端网关：统一入口、租户治理、精确缓存、确定性路由、首包前 fallback，以及可复盘的成本与决策记录。

当前已实现：Provider 接入与首包前 fallback、SQLite 计量、租户限流与月度 Token 配额、精确响应缓存、硬约束 + 三因子评分路由、结构化 trace 查询。熔断器的自动执行逻辑、语义缓存、语义路由和 bandit 仍在后续阶段。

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
[路由决策] 硬约束过滤（上下文/tool/JSON）→ cost/latency/health 评分 → 有序候选链
  │
  ▼
[Provider 容错] 按候选链调用；fallback 只发生在首包之前；流式边收边转发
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
| Provider 接入与容错（`app/providers/`） | 把不同上游封装为统一 Provider，透传 OpenAI 兼容协议并在首包前按顺序尝试 fallback。 |
| 缓存与限流（`app/cache/`、`app/limiting/`） | 在调用上游前拦截重复请求和超预算租户，分别解决“重复花钱”和“预算失控”的问题。 |
| 路由决策（`app/routing/`） | 先用上下文窗口、tool-use、JSON 能力做硬过滤，再用成本/延迟/健康度评分生成有序候选链。 |
| 计量与观测（`app/metering/`、`app/tracing/`） | 把每次调用的 token、成本、延迟、命中与路由链写入 SQLite，供聚合查询和单请求复盘。 |

## 三个关键 Trade-off

### 1. 缓存顺序：先限流/配额，再查缓存

过期或超预算租户不能靠缓存命中绕过入口治理，所以限流和月度配额检查放在缓存之前。代价是缓存命中请求仍要付出令牌桶检查和一次配额聚合读取；并且缓存命中仍然写入 `UsageRecord`（`cost_usd=0`、`cache_hit=True`、`saved_cost_usd`），命中请求的 token 也继续计入月度用量，避免命中率统计和配额口径被缓存扭曲。

### 2. Fallback 边界：只在首包之前切换上游

非流式请求遇到 429/5xx、连接错误或超时可以在候选链内 fallback；400/401 这类请求或鉴权错误立即失败，不浪费后续候选。流式请求一旦已经向客户端转发过任意 SSE 数据（首包已提交），上游中断时就结束流并返回错误事件，不再切换 Provider，因为此时切换会导致同一响应混入两个模型的内容或重复 token。代价是首包之后发生的上游故障无法透明重试，需要客户端自行处理不完整响应。

### 3. 限流近似性：不预留、不回滚

请求令牌桶是每个进程内的内存实现，不跨实例共享；月度配额检查读取的是请求入口时已经落库的聚合快照。因为配额没有 token 预留和失败回滚，并发窗口里多个请求可能同时读到未超限快照并一起放行，从而短暂超过月度配额。这个取舍换来了实现简单、无 Redis 依赖和可解释的失败边界；如果要多实例强一致限流，应把令牌桶和配额计数下沉到 Redis。

## 存储选型：这个阶段为什么是 SQLite 而不是 Redis

这个阶段的部署边界是单进程、本地可复现并且需要保留成本与决策证据，所以计量和 trace 落在 SQLite：单文件零运维、写入带事务、进程重启后数据仍在，按租户/模型/时间聚合和按 `request_id` 点查都足够直接。Redis 更适合高并发、跨实例共享的令牌桶、配额计数或热缓存，但会引入额外服务和一致性问题；当前把限流桶和精确响应缓存放在进程内，把需要持久审计的 `UsageRecord`/`RequestTrace` 放在 SQLite，是阶段内的明确取舍。多实例部署时，限流/配额/热缓存迁到 Redis，计量与 trace 仍可保留在 SQLite 或分析型存储中。

## 接口与行为速查

### `POST /v1/chat/completions`

- 租户标识来自 `metadata.tenant_id`；`metadata` 不进入缓存 key，但透传给上游。
- 精确缓存 key：`tenant_id + 逻辑模型 + 规范化 messages + temperature + max_tokens + tools + tool_choice + response_format` 的 SHA-256；仅缓存 `temperature is None` 或 `<= GATEWAY_CACHE_MAX_TEMPERATURE`（默认 `0.2`）的非流式请求。
- 缓存命中：`cost_usd=0.0`、`cache_hit=True`，`saved_cost_usd` 按缓存响应的上游模型单价估算；未配置单价时 `saved_cost_usd=None` 且 `estimated=True`。
- 路由硬约束：模型映射、上下文窗口、tool-use 能力、严格 JSON 能力任一不满足即排除；软评分为 `0.4 * cost_score + 0.3 * latency_score + 0.3 * health_score`（权重可配置），延迟使用 `alpha=0.2` 的 EWMA，health 来自熔断器状态注册表。所有候选被排除或分数低于阈值时返回 `503`、`error.code="no_route_available"`，不会静默降级。
- 流式请求使用 SSE 边收边转发；只在首包前 fallback。缺失 usage 的流式结果按 token 估算并标记 `estimated=True`。
- 超限返回 `429`，带整数秒 `Retry-After`；`limit_type` 为 `request_rate` 或 `monthly_tokens`。月度配额在请求入口做近似检查，不做 token 预留。

主要配置项：`GATEWAY_CANDIDATES`、`GATEWAY_MODEL_PRICING`、`GATEWAY_METERING_DB_PATH`、`GATEWAY_RATE_LIMIT_CAPACITY`、`GATEWAY_RATE_LIMIT_REFILL_PER_SECOND`、`GATEWAY_MONTHLY_TOKEN_QUOTA`、`GATEWAY_CACHE_MAX_TEMPERATURE`、`GATEWAY_ROUTING_COST_WEIGHT`、`GATEWAY_ROUTING_LATENCY_WEIGHT`、`GATEWAY_ROUTING_HEALTH_WEIGHT`、`GATEWAY_ROUTING_SCORE_THRESHOLD`、`GATEWAY_ROUTING_LATENCY_EWMA_ALPHA`。

### `GET /v1/metering/summary?tenant_id=&logical_model=&from=&to=`

按租户、逻辑模型、时间范围聚合返回 `total_requests`、`total_input_tokens`、`total_output_tokens`、`total_cost_usd`、`cache_hit_count`。缺少单价时 `total_cost_usd` 为 `null`，不把未知成本静默算成 0。

### `GET /v1/traces/{request_id}`

返回完整决策链的元数据：`cache_hit`、`limiting`（限流/配额结果与剩余量）、`routing`（候选链、各因子分数、排除原因、路由耗时）、`actual_provider`、`fallback_triggered`、`attempted_providers`、`usage_record`。不保存也不返回原始 `messages` 内容。未找到时返回 `404`、`error.code="trace_not_found"`。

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
      {"provider": "mock-primary", "upstream_model": "deepseek-chat", "score": 1.0, "provider_index": 0, "cost_score": 1.0, "latency_score": 1.0, "health_score": 1.0},
      {"provider": "mock-fallback", "upstream_model": "deepseek-chat", "score": 1.0, "provider_index": 1, "cost_score": 1.0, "latency_score": 1.0, "health_score": 1.0}
    ],
    "excluded": [],
    "routing_latency_ms": 0.13
  },
  "actual_provider": "mock-fallback",
  "fallback_triggered": true,
  "attempted_providers": ["mock-primary", "mock-fallback"],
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
export GATEWAY_METERING_DB_PATH=data/demo.db
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell 的终端 C：

```powershell
$env:GATEWAY_CANDIDATES = '[{"name":"mock-primary","base_url":"http://127.0.0.1:9001","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}},{"name":"mock-fallback","base_url":"http://127.0.0.1:9002","api_key_env":"MOCK_API_KEY","upstream_model_map":{"deepseek-chat":"deepseek-chat"},"capabilities":{"context_window_tokens":128000,"supports_tools":true,"supports_json":true}}]'
$env:MOCK_API_KEY = 'local-demo'
$env:GATEWAY_MODEL_PRICING = '{"deepseek-chat":{"input_usd_per_million_tokens":0.27,"output_usd_per_million_tokens":1.1}}'
$env:GATEWAY_METERING_DB_PATH = 'data/demo.db'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

终端 D 执行调用 → trace → summary（Bash/macOS/Linux，需要 `curl` 和 `python`）：

```bash
RESPONSE=$(curl -sS -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"Explain the gateway in one sentence."}],"temperature":0,"max_tokens":64,"metadata":{"tenant_id":"demo-tenant"}}')
echo "$RESPONSE"

REQUEST_ID=$(printf '%s' "$RESPONSE" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -sS "http://127.0.0.1:8000/v1/traces/${REQUEST_ID}" | python -m json.tool
curl -sS "http://127.0.0.1:8000/v1/metering/summary?tenant_id=demo-tenant" | python -m json.tool
```

Windows PowerShell 的终端 D：

```powershell
$payload = '{"model":"deepseek-chat","messages":[{"role":"user","content":"Explain the gateway in one sentence."}],"temperature":0,"max_tokens":64,"metadata":{"tenant_id":"demo-tenant"}}'
Set-Content -Path payload.json -Value $payload -Encoding ascii
$chat = & curl.exe -sS -X POST http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@payload.json"
$chat
$requestId = ($chat | ConvertFrom-Json).id
& curl.exe -sS "http://127.0.0.1:8000/v1/traces/$requestId"
& curl.exe -sS "http://127.0.0.1:8000/v1/metering/summary?tenant_id=demo-tenant"
```

预期结果：调用响应里的 `content` 是 `fallback-ok`；trace 的 `routing.candidates` 包含 `mock-primary` 和 `mock-fallback`，`actual_provider="mock-fallback"`、`fallback_triggered=true`、`attempted_providers=["mock-primary","mock-fallback"]`，`usage_record` 含 token、成本与路由耗时。mock 上游固定返回 `id="chatcmpl-demo"`，执行一次调用后立即执行 trace 查询即可。

## 测试

```bash
pytest -q
```

当前测试覆盖：Provider 协议与 fallback 边界、流式转发与 usage 估算、计量成本与聚合边界、限流/月度配额、精确缓存 key/命中成本、路由硬约束/评分/权重与 `NoRouteAvailable`、trace 元数据与命中/fallback/流式链路。最近一次完整运行结果：`58 passed, 1 warning`（warning 来自 FastAPI TestClient 的 StarletteDeprecationWarning）。
