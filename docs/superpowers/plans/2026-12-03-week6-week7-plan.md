# 第6、7周天气距离与迁移实验 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有合成天气和NSGA-II原型上完成第6周天气距离—迁移收益实验与第7周迁移策略、数据可行性实验。

**Architecture:** 新增迁移与天气距离模块，保持现有 `WeatherField`、`RouteSpeedProblem`、`EnsembleVoyageEvaluator` 接口。扩展NSGA-II以接受目标环境中已重评估的初始种群，新增两个实验脚本和结果JSON，所有策略使用统一评价预算。

**Tech Stack:** Python 3.11+, NumPy, unittest, 现有 `shipopt` 包。

**Spec:** `docs/superpowers/specs/2026-12-03-week6-week7-design.md`

## Global Constraints

- 不新增第三方依赖。
- 合成天气结果必须标注为代理实验。
- 每次运行评价次数固定为 `population_size * (generations + 1)`。
- 迁移个体必须在目标环境中重新评价。
- 现有第1至5周测试和报告格式保持兼容。

## Review Focus

- 初始种群个体必须被克隆并在目标环境重新评价，避免共享可变状态。
- 全球距离和决策距离必须处理方向变量的圆周差和不同尺度。
- 坏天气数据必须返回可定位的失败项和计数。
- 各迁移策略必须使用相同目标环境、种群规模、代数和随机种子。
- IGD+参考前沿和HV参考点必须在报告中明确为近似或固定设定。

### Task 1: 扩展NSGA-II初始种群入口

**Files:**
- Modify: `src/shipopt/optimization.py`
- Modify: `tests/test_week6_7_transfer.py`

- [x] 先添加测试，验证目标环境初始种群会被克隆、重新评价且仍按固定预算计数。
- [x] 运行新增测试，确认在缺少 `initial_population` 支持时失败。
- [x] 实现 `NSGA2.run(initial_population=None)`，不足数量随机补齐，超出数量截断。
- [x] 运行新增测试和现有测试。

### Task 2: 实现天气距离、迁移收益和数据检查

**Files:**
- Create: `src/shipopt/transfer.py`
- Create: `src/shipopt/data_quality.py`
- Modify: `src/shipopt/__init__.py`
- Modify: `tests/test_week6_7_transfer.py`

- [x] 先添加距离、迁移收益和坏数据检查测试。
- [x] 运行测试确认新增接口失败。
- [x] 实现方向圆周差、全局距离、决策相关距离、Spearman相关、迁移种群准备和数据可行性报告。
- [x] 运行测试并检查边界输入。

### Task 3: 实现第6周实验脚本

**Files:**
- Create: `scripts/run_week6_weather_distance.py`
- Create: `results/week6_weather_distance_transfer.json`

- [x] 生成可重复源/目标合成环境配对。
- [x] 运行源环境搜索并在目标环境执行冷启动和迁移启动。
- [x] 记录距离、HV/IGD+收益、可行性和负迁移。
- [x] 输出Spearman和分位数汇总。

### Task 4: 实现第7周迁移策略与数据可行性脚本

**Files:**
- Create: `scripts/run_week7_transfer_strategies.py`
- Create: `results/week7_transfer_strategy_feasibility.json`

- [x] 实现冷启动、随机迁移、全局距离迁移和决策距离迁移。
- [x] 在统一预算和配对种子下运行所有策略。
- [x] 对源/目标天气集合执行数据可行性检查。
- [x] 输出策略比较、负迁移率和可行性报告。

### Task 5: 文档、全量验证与结果审查

**Files:**
- Modify: `README.md`

- [x] 增加第6、7周运行命令和数据代理说明。
- [x] 运行全量测试。
- [x] 运行两个脚本的正式默认配置。
- [x] 验证JSON条数、评价预算、无NaN和统计字段完整性。
- [x] 对结果作探索性解释，避免把合成数据趋势写成正式显著结论。
