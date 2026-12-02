# M3 Lite20 配对消融

[2026-12-02 冻结实测结果](RESULTS.md)。

沿用 [固定 Lite20](../../swebench_lite/v1/README.md) 的二十题、初始提交、镜像与独立判据。每题执行三次，轮换三个实验组的顺序。每次重新创建一个断网容器，模型和预算沿用固定协议。报告使用每组二十次、每项比较二十对的完整分母。

| 组 | Context | 完成前自动 Verification |
| --- | --- | --- |
| `control` | `summary` | 关闭 |
| `context_pruning` | `summary_pruned` | 关闭 |
| `verification` | `summary` | 开启 |

两项比较各自与 `control` 配对。三组均提供相同的 `shell`、`git` 和固定 `test` 工具。可见检查仅运行目标仓库已有的测试，由仓库名固定，命令清单见 `protocol.py`。完成前检查和独立判据各自记录。参考补丁、判据与评分器在 Agent 容器外。准备阶段核对每题初始提交及可见测试，核对二十题的历史门禁绑定，并使用固定首题重跑独立参考和空补丁验证。

单题的四类预算沿用 Lite20，每组名义额度为 2,000 万 Token。若剩余额度小于单题额度或出现未解决的用量证据缺口，停止调度并保留所有未运行行。报告保留超时、未评分、实际触发次数与独立判据结果。完整用量与延迟仅在各自证据齐备的配对内计算差值。单次重复的结果按这组任务的观察值解释。

```sh
uv run python -m benchmarks.swebench_m3.v1.run prepare \
  --root /absolute/artifacts/m3 \
  --evaluator /absolute/official-venv/bin/python

PYTHONPATH=/absolute/artifacts/m3/reproduction/src:/absolute/artifacts/m3/reproduction \
  /absolute/project/.venv/bin/python -m benchmarks.swebench_m3.v1.run run \
  --root /absolute/artifacts/m3 \
  --credentials-file /absolute/private/credentials.toml
```

从 `reproduction/` 工作目录执行第二条命令。准备和执行分别保存验证证据与原始 Trace、捕获的补丁、独立评分及 sidecar。每一尝试使用唯一产物目录。模型凭据从显式私有存储读取。

在项目目录运行 `uv run python -m benchmarks.swebench_m3.v1.render --root /absolute/artifacts/m3` 可以查看某次落盘的 Markdown 报告。生成前重新校验固定分母、协议和源码 hash，并对照各次独立判据的侧车、补丁、Trace 与评分记录。报告同时记录机器快照与生成器的 hash。

复核还覆盖已审计运行和评分容器的镜像、网络与资源限制，以及独立评分原始日志和归一化日志的 hash。用量、步数、工具调用数和耗时从 Trace 核对。

运行 `uv run python -m benchmarks.swebench_m3.v1.host_audit --root /absolute/artifacts/m3 --credentials-file /absolute/private/credentials.toml` 可以刷新 `checkpoint.md` 与 `checkpoint-safety.json`。两者绑定同一份机器报告快照。宿主机检查覆盖已结束尝试的容器清理与常规文件中的配置凭据字节。
