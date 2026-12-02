# M3 Lite20 配对消融报告

冻结运行在第 22 次尝试结束后进入 `stopped_unresolved_evidence`。声明的 60 次运行全部保留，22 次有独立评分，38 次未运行。Context 裁剪与 Verification 各有 7/20 对完成独立评分，完整队列的成功率和两项机制的收益仍未知。

- 源码树 `sha256:128f0d338274d5ce069cdd56b2582d1e0bf754c8048fe5551fa87fba2e4a6fa7`
- 协议 SHA-256 `82fa5d2b82ab87c132672cbde43f60ebb969edcfa1095a319b4f7a1bcdfaae81`
- 报告快照 SHA-256 `ceab5a00ddd19be3f74f9036a714f8d5f304144024a36aa91d0d04c819424bf6`
- Markdown 生成器 SHA-256 `17d4dc8b0625335ed1409ed54acdd98e2b9195b384792542ceda0161431061cc`
- 独立判据 `02e7a74ffd0b707aab73d203fe87bdc7c76afc8e`
- 模型 `glm-5.3-flash`

| 组 | 已尝试 / 声明 | 已独立评分 | 确认通过 | 未运行 | 已知 Token | 完整 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8 / 20 | 8 | 6 | 12 | 2,140,883 | 未知 |
| context_pruning | 7 / 20 | 7 | 5 | 13 | 2,881,243 | 未知 |
| verification | 7 / 20 | 7 | 4 | 13 | 2,854,901 | 未知 |

| 组 | Agent p50 / p95 耗时（ms） | 耗时样本 | 平均步数 | 平均工具调用 |
| --- | ---: | ---: | ---: | ---: |
| control | 245,329 / 1,174,207 | 8 | 31.8 | 44.0 |
| context_pruning | 496,564 / 2,181,381 | 7 | 46.7 | 65.3 |
| verification | 271,059 / 1,917,598 | 7 | 41.3 | 57.9 |

## 单变量配对

### context_pruning

声明 20 对。配对结果 both_pass 5、control_only 1、neither 1、unscored 13。

- 用量齐备 7 对，平均 Token 差 106,756.1。
- 耗时齐备 7 对，平均耗时差 436,529.3 ms。

### verification

声明 20 对。配对结果 both_pass 4、control_only 2、neither 1、unscored 13。

- 用量齐备 7 对，平均 Token 差 102,993.0。
- 耗时齐备 7 对，平均耗时差 251,571.0 ms。

## 触发与失败归因

- `control` 的裁剪步骤 0，完成前检查 0。失败及未评分分布 budget_exhausted 1, model_reasoning_failure 1, not_run 12。
- `context_pruning` 的裁剪步骤 306，完成前检查 0。失败及未评分分布 budget_exhausted 1, not_run 13, verification_failed 1。
- `verification` 的裁剪步骤 0，完成前检查 4。失败及未评分分布 budget_exhausted 1, context_miss 1, not_run 13, verification_failed 1。

耗时使用 Agent Loop 范围。差值使用候选组减去控制组。结果描述固定任务的一次重复，机制触发与独立通过分别计量。

已完成的 7 对均为 Django 任务，其余仓库未开始。

## 停止原因

`django__django-11583` 对照组的第二次模型调用以 `bad_response: invalid stream frame` 结束。Trace 中该次调用的 `usage_known` 为 `false`，输入和输出 Token 均缺失。第一步的 6,933 Token 已记录。已保存的运行证据没有可用于补算第二步 Token 的原始响应或服务端请求 ID。该次尝试的独立结果为未通过，协议据此保留评分并因未知用量停止后续调度。

冻结分类器将 `bad_response` 归入 `model_reasoning_failure`。本次直接观测到的是流帧无法通过适配器校验，现有证据无法判定无效帧来自模型输出、服务端封装还是传输。原机器报告保留冻结分类，此说明记录观测证据的边界。

## 安全核验

终态安全核验覆盖全部 22 次已结束尝试。44 个运行和评分容器均已移除，330 个受检常规文件中未发现配置的模型凭据字节。
