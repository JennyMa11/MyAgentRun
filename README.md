# MyAgentRun

MyAgentRun 是面向本地代码仓库的 **Coding Agent Harness / Runtime**。你可以在终端里交给 Agent 编码任务，由它读取代码、修改文件、运行测试，再通过 diff、会话记录和 Trace 查看执行过程。

- 版本：`0.4.0` · Python `>=3.12` · [Apache-2.0](LICENSE)

## 快速开始

在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 安装依赖并运行离线示例。

```bash
uv sync --locked
uv run python examples/minimal_demo.py
```

这个示例使用脚本模型，在临时工作区完整执行读取、修改和测试，无需 API Key。

要在自己的仓库中打开交互式 Agent，指定工作区和项目的测试命令。

```bash
uv run myagentrun work --workspace /path/to/repo --test-command "python -m pytest"
```

`work` 默认使用 DeepSeek，可用 `--model-profile` 切换模型。密钥可以通过 `DEEPSEEK_API_KEY` 提供，也可以在首次提交任务时按提示输入。模型和凭据的完整清单在 `myagentrun.toml` 与 `MYAGENTRUN_*` 环境变量里，`.env.example` 列出了常用项。进入会话后用 `/help` 查看命令，`/diff` 查看修改，`/test` 运行配置好的测试。

终端审批会先显示操作预览。`y` 仅允许当前操作，`a` 在本轮内允许同一目标，`n` 或直接回车拒绝。Ctrl+C 取消当前任务或测试并返回提示符。重定向输入时，需交互确认的操作默认拒绝。

`/diff`、`/test`、`/resume RUN_ID` 和 `/fork RUN_ID` 可在模型配置前使用。`/test` 的最近一次结果会进入当前会话的下一轮。`/sessions` 列出会话，`/session ID` 继续会话，`/fork RUN_ID` 从指定轮次分叉历史，工作区文件保持现状。`chat` 保留旧交互配置，日常仓库开发使用 `work`。

## 可选扩展的离线对照

以下两条命令从独立的临时工作区修复同一个文件，并使用相同的独立判据验收。

```bash
uv run python examples/coding_extension_demo.py --without-extensions
uv run python examples/coding_extension_demo.py
```

第一条运行核心 Loop。第二条启用项目 Skills 和完成前 Verification，演示一次检查失败、修复和复测。两条命令使用脚本模型，输出适合核对功能行为。

Skills 和 Project Memory 由配置选择，分别通过 Context 端口、工具和运行钩子接入。MCP 工具通过显式选择的插件接入。Sub-agent 通过显式协作配置使用独立的 Runtime 组装入口。

## 项目 Memory

Project Memory 默认关闭。配置工作区外的私有数据库后，可用 `myagentrun memory` 审阅、验证和提交候选。若要开启自动采集与整理，先迁移数据库，再在启动任务时加载操作者的私有策略。

```bash
uv run myagentrun memory migrate-automation --config memory.toml --operator your-id
uv run myagentrun work --config memory.toml --memory-automation-policy /absolute/private/policy.json
```

策略文件放在工作区外，权限设为 `0600`。仅启用候选采集与整理的示例：

```json
{"schema_version":"1.0","project_id":"your_project","applicable_version":"v1","operator_id":"your-id","enabled":true,"rules":[]}
```

候选在任务返回后写入 SQLite。下一任务前最多整理一批。队列达到五条时取最早五条，队列较小时由跨两次运行的重复主题触发。每批独立使用最多 30 秒和 8,000 Token。整理只产出草稿，可用 `memory list-pending` 和 `memory commit-batch` 审阅和提交。自动发布需要工作区外的证据根和预授权规则。规则按证据 ID 绑定独立判据哈希或已确认的配置字段，撤销规则后相关条目会在下次读取时停止暴露。

## 当前能力

- **执行与权限** · 循环跟踪步骤、Token、工具调用和墙钟预算。工具在执行前校验参数和权限，支持逐次审批和 Docker 隔离。
- **会话与上下文** · 支持恢复、取消和分叉，可配置历史窗口、摘要和仓库检索。原始会话记录用于恢复，选定的上下文策略决定模型每步看到的内容。
- **扩展与验证** · 模型、工具和运行服务通过显式接口组装。可配置 Skills、完成前验证和可选的 Project Memory。
- **Trace 与诊断** · 记录模型、工具、权限和 Context 事件。非交互 `run` 自动输出诊断，定位超时、重复失败、用量缺口和最慢调用。独立验证结果可通过同一运行的 sidecar 加入报告。

## 查看一次运行

```bash
uv run myagentrun trace analyze /path/to/run.jsonl
uv run myagentrun trace replay /path/to/run.jsonl
uv run myagentrun trace analyze /path/to/run.jsonl --explain --model-profile deepseek --allow-unpriced
```

`analyze` 给出问题摘要和证据位置，`replay` 按步骤还原执行过程。要核对任务是否通过独立验证，可给 `analyze` 加上 `--evidence /path/to/evidence.json`。`--explain` 会把有限的结构化事件发给所选模型，由它提出带事件引用的原因假设和核查建议。非交互 `run` 可用 `--explain-trace` 在任务结束后启用同一分析。

用 `--judge-answer` 可以把选定的答复交给配置的 API，由 `gpt-6-luna` 按清晰度、验证说明和后续建议打分。评分写入 `llm_judge`，独立任务结果仍在 `outcome.verified_success`。

```bash
uv run myagentrun trace analyze trace.jsonl --evidence evidence.json --judge-answer answer.txt --allow-unpriced
```

## 开发

开发约束见 [AGENTS.md](AGENTS.md)。Lite20 的协议、独立判据和复现步骤见 [M3 评测](benchmarks/swebench_m3/v1/README.md)。

CLI 入口位于 [`cli.py`](src/myagentrun/cli.py)，各命令实现在 [`commands/`](src/myagentrun/commands/)。浏览器 `gui` 命令已冻结，按需加载。历史训练实验保留在本地，独立于核心包与开发依赖。

```bash
uv sync --locked --all-groups
git config --local core.hooksPath .githooks
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
```
