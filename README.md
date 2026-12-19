# MyAgentRun

MyAgentRun 是一个用 Python 写的命令行编程助手。给它一个工作目录和一项任务，它可以搜索代码、修改文件、运行测试。你可以在终端里审批操作、查看改动，也可以回放一次任务，检查它在哪一步出了问题。

## 跑一个离线示例

假设要修复一个判断时间是否落在区间内的函数。规则是包含起点、排除终点。现有测试只检查了起点和区间内部，下面两种写法都能通过。

```python
start <= now <= end  # 多包含了终点
start <= now < end  # 符合要求
```

示例用固定脚本模拟模型的回复，在临时工作区实际修改 Python 文件并运行测试。执行结束后，独立测试还会检查终点、空区间和区间外的取值。

需要 Python 3.12 或更高版本、Git 和 [uv](https://docs.astral.sh/uv/)。在仓库根目录执行以下命令。首次安装依赖需要联网，示例本身不调用模型服务。

```sh
uv sync --locked
uv run --offline python examples/verification_demo.py --finish-checks --output benchmark-results/demo
```

| 运行记录 | 停止原因 | 独立验收 |
| --- | --- | --- |
| `finished_wrong` | 正常结束 | 未通过 |
| `finished_correct` | 正常结束 | 通过 |
| `budget_wrong` | 预算耗尽 | 未通过 |
| `budget_correct` | 预算耗尽 | 通过 |

运行状态说明任务为什么停下，独立验收说明留下的代码是否满足要求。示例把两项结果分别写入 `benchmark-results/demo/report.md`。重跑时换一个新的输出目录，已有记录会保留。

## 对比两次运行

下面的命令会找出两次正常结束的运行首次出现差异的步骤。这个例子里，差异出现在修改文件时传给工具的参数中。

```sh
uv run --offline myagentrun trace diff \
  benchmark-results/demo/traces/finished_wrong.jsonl \
  benchmark-results/demo/traces/finished_correct.jsonl
```

要逐步查看一次运行，使用 `trace replay`。要把执行轨迹和独立测试结果放在一起看，使用 `trace analyze`。

```sh
uv run --offline myagentrun trace replay benchmark-results/demo/traces/finished_wrong.jsonl
uv run --offline myagentrun trace analyze benchmark-results/demo/traces/finished_wrong.jsonl \
  --evidence benchmark-results/demo/evidence/finished_wrong.json
```

## 在自己的项目里使用

交互模式支持兼容 Chat Completions 的模型服务。先在本机配置服务地址 `MYAGENTRUN_MODEL_ENDPOINT`、模型名 `MYAGENTRUN_MODEL` 和访问凭据 `MYAGENTRUN_API_KEY`。请将凭据留在本机，使用有权发送给所选服务的代码。

下面的命令以当前仓库为工作区，启用操作审批，并把 pytest 设为测试命令。

```sh
uv run myagentrun work --workspace . --approval-mode ask --test-command "uv run pytest -q"
```

在会话中直接输入任务。用 `/diff` 查看 Git 改动，`/test` 执行配置好的测试，`/exit` 退出。本地命令在你的机器上执行，只在可信仓库中使用。

## 运行项目测试

```sh
uv run pytest
```
