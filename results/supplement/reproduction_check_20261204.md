# B6 复现核验记录（2026-12-04）

> 只读核验：未改动任何冻结产物。原始 runs、评分表、汇总与归因文件均保留在 `results/ac_v2/downstream/`；重跑产物写入 `results/repro_check_20261204/`。

## 环境

| 项 | 冻结运行记录 | 本次核验 |
|---|---|---|
| Python | 3.14.3 | 3.13.14 |
| SciPy | 未单独记录 | 1.18.1 |
| PyYAML | 未单独记录 | 6.0.4 |
| jsonschema | 未单独记录 | 4.26.0 |
| pytest | 未单独记录 | 9.2.0 |
| 模型 | qwen2.5:7b-instruct-q4_K_M | 未调用 |

差异说明：本机无法安装 Python 3.14，故用 3.13 重跑纯计算脚本。模型调用为零，不涉及推理环境差异。

## 结果

| 检查 | 结果 |
|---|---|
| `python -m pytest -q` | **156 passed, 12 subtests passed in 13.62s** |
| `ac_v2_scores.csv` | 与冻结件**逐字节一致** |
| `integrity_checks.json` | 与冻结件**逐字节一致** |
| `downstream_report.md` | 与冻结件**逐字节一致** |
| `mechanism_attribution.json` | 与冻结件**逐字节一致** |
| `mechanism_attribution.csv` | 与冻结件**逐字节一致** |
| 新增模型调用 | 0 |
| `downstream_summary.json` | 57 处浮点末位差异，**最大绝对差 2.22e-16**，全部 ≤1e-12；无一处非数值差异 |

`downstream_summary.json` 的差异全部来自 Clopper–Pearson 区间端点的末位精度（Python/SciPy 版本不同导致的浮点舍入），例如 `0.35231293000212627` 对 `0.35231293000212643`。稿件中所有区间按一位小数百分比报告，量级为百分点，远大于 1e-16，故**不影响任何论文数字**。

## 结论

- 评分、完整性、归因与报告四类产品可由冻结 runs 完整复算，逐字节一致；汇总的浮点末位差异属版本舍入，不构成实质差异。
- 156 项测试全通过。
- **B6 已闭合**。剩余限制仅为环境版本不同（Python 3.13 vs 冻结的 3.14.3），已在稿件 Release scope 与复现清单中如实记录；若投稿系统或审稿人要求同版本复现，需另配 Python 3.14.3。
