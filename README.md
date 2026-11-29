# MyAgentRun

MyAgentRun 是面向本地代码仓库的 **Coding Agent Harness / Runtime**。你可以在终端里交给 Agent 编码任务，由它读取代码、修改文件、运行测试，再通过 diff、会话记录和 Trace 查看执行过程。

- 版本：`0.3.2` · Python `>=3.12` · [Apache-2.0](LICENSE)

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
```

`analyze` 给出问题摘要和证据位置，`replay` 按步骤还原执行过程。要核对任务是否通过独立验证，可给 `analyze` 加上 `--evidence /path/to/evidence.json`。

## 开发

源码位于 [`src/myagentrun/`](src/myagentrun/)，示例位于 [`examples/`](examples/)。架构、开发约束与评测口径见 [AGENTS.md](AGENTS.md)。

```bash
uv sync --locked --all-groups
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
```
