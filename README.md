# LLM Inference Gateway

> 一个面向多模型调用的后端网关：把“在业务代码里直连 LLM API”变成可治理、可观测、可归因的平台能力。

- 统一入口与多 Provider 接入
- 路由决策：硬约束过滤 + 成本/延迟/健康度混合评分
- 精确缓存优先，语义缓存可选
- 请求限流与月度 Token 配额
- 按租户/模型/时间的成本与 Token 计量
- 首包前 fallback 与熔断边界
- 结构化 trace 查询

> 当前状态：已实现 Provider 接入与容错、计量、限流与配额、精确响应缓存；路由、熔断与 trace 仍为后续阶段。

---

## 1. 项目定位

这个项目不是“带缓存的 LLM 代理”，而是一层 **LLM 推理网关**：

- **缓存**解决“同一个问题不重复花钱”
- **路由**解决“不同的问题花对钱”
- **限流与配额**解决“单个租户不能烧穿预算”
- **fallback 与熔断**解决“上游故障时业务不中断”
- **计量与 trace**解决“成本可归因、故障可定位、决策可复盘”

### 非目标

第一版明确不做：

- 模型训练或微调
- 会话记忆（Memory）系统
- 多节点分布式部署
- 语义路由、Bandit 路由
- 硬实时精确的 Token 配额
- 流式响应的缓存（第一版默认不缓存流式）

---

## 2. 核心请求链路

```text
Client
  │
  ▼
[1] 统一入口
    认证 → 提取 tenant_id / 逻辑模型名 → 请求体校验
    → 入口请求速率限流 + 月度 token 配额检查（超限返回 429，发生在缓存/路由之前）
  │
  ▼
[2] 精确缓存查询
    命中 → 直接返回（cost_usd=0, cache_hit=true, 记录 saved_cost_usd）
    未命中 ↓
  │
  ▼
[3] 路由决策引擎
    硬约束过滤 → 软评分排序 → 输出有序候选链
  │
  ▼
[4] Provider 调用与容错
    熔断器检查 → 按候选链尝试
    → fallback 只在首包之前发生
    → 流式响应边收边转发
  │
  ▼
[5] 计量与回写
    写入 UsageRecord（tokens / cost / latency / ttft / cache_hit / estimated）
    → 返回客户端
  │
  ▼
[6] Trace 查询
    GET /v1/traces/{request_id} 可复盘完整决策链
```

## 3. 限流与月度 Token 配额（阶段 4）

`/v1/chat/completions` 在路由入口依赖中按 `tenant_id`（取自 `ChatRequest.metadata.tenant_id`，缺失时为空字符串租户）执行检查，位置在缓存查询和路由决策之前，超限请求不会进入后续处理：

1. 请求数令牌桶限流：每租户独立维护，内存实现（单实例）；`RateLimiterBackend` 是异步 Protocol，可替换为 Redis 后端。本阶段不引入 Redis 依赖。
2. 月度 token 配额检查：按当前 UTC 自然月聚合 `UsageRecord` 的 `input_tokens + output_tokens`。

超限返回 `429`，响应头包含整数秒 `Retry-After`，响应体包含 `retry_after_seconds` 和 `remaining_quota`：

```json
{
  "error": {
    "code": "monthly_token_quota_exceeded",
    "message": "tenant monthly token quota exceeded",
    "type": "rate_limit_error"
  },
  "limit_type": "monthly_tokens",
  "retry_after_seconds": 1425600.0,
  "remaining_quota": 0
}
```

- `limit_type="request_rate"` 时，`retry_after_seconds` 是等待下一个请求令牌的时间，`remaining_quota` 是当前触发限额的剩余请求令牌数（超限时为 0）。
- `limit_type="monthly_tokens"` 时，`retry_after_seconds` 是到下一个 UTC 月初的时间，`remaining_quota` 是剩余月度 token 配额（超限时为 0）。

配置项：

- `GATEWAY_RATE_LIMIT_CAPACITY`：每租户令牌桶容量（默认 `60`）
- `GATEWAY_RATE_LIMIT_REFILL_PER_SECOND`：每秒补充令牌数（默认 `1.0`）
- `GATEWAY_MONTHLY_TOKEN_QUOTA`：每租户每月 token 配额（默认 `1000000`）

### 近似精确边界

月度 token 配额检查是“近似精确”的，不是精确限流：`UsageRecord` 在上游响应完成之后才写入，配额检查读取的是请求入口时已经落库的聚合快照。并发请求可能同时读到同一个未超限快照并一起放行，因此在并发窗口内可能短暂超过月度配额。本阶段不做 token 预留、扣减回滚或配额退款。

## 4. 响应缓存（阶段 5）

`/v1/chat/completions` 在租户限流/配额检查之后、路由与 Provider 调用之前查询精确缓存（`app/cache/exact.py`）。

- 精确 key 包含：`tenant_id`、逻辑模型名、规范化后的 `messages`、`temperature`、`max_tokens`，序列化后取 SHA-256。`metadata` 不进入 key（`tenant_id` 单独从 metadata 提取用于租户隔离），并原样透传给上游；因此同一租户下 metadata 的其他字段变化不影响缓存命中。
- 只缓存非流式请求，且 `temperature is None` 或 `temperature <= GATEWAY_CACHE_MAX_TEMPERATURE`（默认 `0.2`）。`temperature > 0.2` 或 `stream=True` 在代码中显式跳过缓存。
- 命中时直接返回缓存的 `ChatResponse`，仍写入 `UsageRecord`：`cost_usd=0.0`、`cache_hit=True`，`saved_cost_usd` 按缓存响应对应的上游模型单价和缓存 `usage` 的 token 数估算。若该上游模型没有配置单价，`saved_cost_usd=None` 且 `estimated=True`，不会静默记为 0。
- 未命中的成功响应在返回前回写缓存；上游错误响应不缓存。命中记录仍计入 metering 的请求数、token 数、`cache_hit_count` 和月度配额统计。
- 本阶段不缓存流式响应；缓存为进程内字典，没有 TTL、淘汰策略或持久化，进程重启后丢失。
- 语义缓存是可选的第二层，本阶段未实现。若后续启用，相似度阈值应不低于 `0.85`；命中率与误命中率的 trade-off 是：阈值越低命中率越高，但把不同问题判为相同而返回不相关答案的误命中率也越高。

配置项：

- `GATEWAY_CACHE_MAX_TEMPERATURE`：允许缓存的最高 temperature（默认 `0.2`）
