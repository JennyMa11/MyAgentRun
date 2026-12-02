# MyAgentRun 项目约束

这些约束适用于实现、测试、文档和自动化。需要例外时，先在 ADR 记录原因、替代方案和迁移路径。

按作者检出中的 `docs/PRD.md` 执行当前里程碑。新增能力先在 PRD 登记范围和验收标准，历史计划和参考产品供查阅。

## 1. 项目边界

- MyAgentRun 是可替换、可观测、可复现的 Coding Agent Harness / Runtime，执行 `Observe -> Plan -> Act -> Execute -> Observe -> Continue | Finish`。
- 核心限于单 Agent、单工作区、单进程。多 Agent、分布式执行和 GUI 放在核心之外。Runtime 保持模型、Shell、语言、向量库和基准数据集可替换。模型训练、微调和内置特定模型在项目范围外。
- 所有外部副作用经 Tool Runtime 和 Permission System。模型与 Agent Loop 不得直接访问文件、进程、网络或 Git。

## 2. 技术基线

- Python `>=3.12`，用 `uv` 管理解释器、依赖、虚拟环境和锁文件。使用 `src/` 布局和 hatchling 构建。
- 公共 API 必须有类型标注，通过 `mypy --strict`。数据契约优先用 `dataclass`、`enum`、`Protocol` 和显式类型，边界输入用 Pydantic 校验。
- 运行时优先用跨平台 Python API。测试用 pytest，格式与静态检查用 Ruff。

## 3. 架构与依赖方向

- `domain` 只定义纯契约和值对象，禁止依赖 adapters、CLI 和具体第三方 SDK。
- `application` 通过 ports 编排 Agent Loop。`adapters` 实现 ports，厂商 API、Shell、文件系统和平台专属行为放在 adapters 或 infrastructure。
- `runtime` 负责服务注册、依赖解析、生命周期、服务注入和 Event Bus。通过显式接口与构造函数注入跨模块能力，禁止循环依赖。
- Model、Tool、Context、Session、Permission 和 Event 均须可替换。核心 Loop 禁止通过全局单例定位服务。

## 4. Agent Loop

- 每次运行有唯一 `run_id`，每步有递增 `step_id`。状态转换显式且可测试，终态限于 `finished`、`failed`、`cancelled`、`budget_exhausted`。
- 限制步数、Token、墙钟时间和工具调用数。触及预算后安全终止并记录原因。
- 模型响应经工具执行链处理。失败返回结构化 Observation。仅对明确的瞬时错误做有上限且带退避的重试，有副作用的调用默认禁用自动重试。

## 5. 插件与事件

- 插件声明稳定 ID、版本、服务、依赖及生命周期钩子。注册时检测重复服务、缺失依赖和依赖环，启动失败按逆序释放资源。
- 显式注册插件并注入配置。热插拔只在步骤边界进行，保护进行中的工具调用和事务。
- Event Bus 使用带版本的结构化事件，订阅者失败不得破坏核心状态一致性。

## 6. Context

- 输入输出可序列化，记录策略名、版本和 Token 估算。全量历史、滑动窗口、摘要压缩和仓库检索共用一套策略接口。
- 原始 Trace 是事实源。摘要、窗口和检索结果可再生成，禁止反向覆盖原始记录。压缩或丢弃时记录范围与原因。
- 始终保留系统约束、当前任务、关键决策、未解决错误和已修改文件清单。

## 7. Tool Runtime

- 统一执行链为 `Schema -> Call -> Validation -> Authorization -> Execution -> Observation`。每个工具声明名称、版本、输入 Schema、超时、副作用和权限。
- Observation 提供状态、结构化结果或错误、耗时、截断信息和可重试性。限制工具输出大小，显式标记截断，大输出可保存为受控 artifact。
- 优先用 Patch，写入工作区时使用原子替换或等价机制。Shell 以参数数组执行，禁止把未经验证的模型文本插入 Shell 字符串。

## 8. Sandbox 与权限

- 按运行授予最小权限，默认拒绝。规范化并校验真实路径，防止 `..`、符号链接和大小写绕过。命令同时支持 allowlist 和 denylist，deny 优先。
- 子进程必须有超时，超时或取消时清理整个进程组。环境变量按 allowlist 传递。Secret 不得进入 Prompt、Trace、日志、测试快照或错误消息。
- 网络默认关闭，按主机、协议、端口授权。对删除、覆盖仓库外文件、提权、修改远端及其他不可逆操作执行拒绝或人工审批。
- 隔离由操作系统执行。验收时观察文件、进程、网络和输出等真实副作用。

## 9. Trace、评测与可复现性

- Model Call、Tool Call、权限决策、Context 变换、状态转换和错误都发布事件并写入 Trace。Trace 用带 `schema_version` 的 JSONL，时间用 UTC ISO 8601，时长用单调时钟。
- 评测前固定输入版本、初始仓库提交、命令、预算、隔离配置、case、判据、评分口径和分母。判据、参考解与标签对模型隔离，独立验证器禁止 Agent 修改。
- 按契约、轨迹和端到端三层验收，记录覆盖矩阵。成功以独立判据为准，缺少触发或证据的功能标为未测。
- 单独核验 Secret 泄漏、未授权副作用和超时或取消后的遗留子进程。安全失败不可由其他结果抵消。
- 消融每次只改一个变量，固定模型、采样参数、任务、预算和环境。保留原始 Trace，至少报告成功率、步骤数、Token、工具调用、延迟和失败类型。仅在用户明确要求时计算货币费用。
- 作者检出中的 `docs/evaluation-policy.md` 提供指标、case、sidecar、资源门禁和补算规则。Lite20 的复现流程见 [M3 评测](benchmarks/swebench_m3/v1/README.md)。
- 本地评测说明与 sidecar 示例见 `docs/harness-evaluation.md`，轻量公开任务协议见 `docs/lightweight-public-benchmark.md`。

## 10. 代码与质量门禁

- 跨边界改动先写或更新契约测试，Bug 修复带回归测试。`unit` 禁用网络和真实 Shell，`integration` 验证 adapter，`e2e` 在临时工作区运行完整 Loop。
- 测试须独立于真实模型服务、用户主目录、全局 Git 配置、当前时间及不固定的网络内容。
- 写新函数或新规则前，先搜索仓库中的现有实现。提交保持单一目的，生成文件注明可再生成的来源。
- 新增公共能力时更新 README。重要架构决策在提交说明或本地 ADR 中记录理由、替代方案和迁移路径。
- 禁止提交 `.env`、密钥、虚拟环境、模型响应缓存、Benchmark 工作副本和含敏感信息的 Trace。
- 每个检出用 `git config --local core.hooksPath .githooks` 启用钩子。超限时按报错定位文件，按职责拆分后重新暂存并提交。

提交前必须通过全部检查。

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
```

## 11. 配置与命名

- 优先级为 CLI 参数 > 环境变量 > 配置文件 > 安全默认值。环境变量统一以 `MYAGENTRUN_` 开头，缺省时保持权限最小化。
- 对外标识用 `snake_case`，事件名描述已发生的事实，例如 `tool_call_started`。普通日志用结构化字段，禁止记录完整 Prompt、Secret 或无限长工具输出。

## 12. 交付顺序

按契约与最小 Loop、插件与 DI、工具、权限与隔离验收、Context 与模型 adapter、Trace 与评测、固定基线后的单变量消融依次交付。每个阶段保持主分支可运行、可测试，并提供最小端到端示例。
