# 船舶航线—航速优化研究原型

当前版本完成开题前第 1 至 7 周的受控模拟实验，提供地理海域网格、障碍掩膜、天气场插值、船舶单航段评价、整航次约束评价、场景级 CVaR、航线—航速协同搜索、天气距离、历史解迁移和天气数据可行性检查。

## 运行测试

```powershell
python -m unittest discover -s tests -v
```

## 运行最小示例

```powershell
python scripts/run_week1_smoke.py
```

## 当前模型边界

- 天气场使用 `(time, y, x)` 结构，支持空间双线性和时间线性插值。
- 地理实验使用经纬度和大圆距离，基础单元测试仍保留抽象坐标模式。
- 场景实验使用 20 个天气情景计算期望目标和场景级 CVaR，单场景接口仍保留航段风险计算。
- 燃油模型是可解释的基线模型，后续可替换为具体船舶性能曲线。

## 第一周模拟实验

运行命令：

$env:PYTHONPATH='src'
python scripts/run_week1_experiment.py

脚本使用 120-130E、25-35N 的可重复合成天气情景，输出 20 个情景下的期望燃油、期望航行时间、场景级 CVaR 和可行性结果。报告写入 results/week1_controlled_report.json。

## 第二周基础多目标优化实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week2_baseline.py
```

脚本使用混合变量 NSGA-II，对分层离散航线节点和连续航速向量进行联合优化，重复 30 次并记录 HV、IGD+、可行率和目标函数评价次数。报告写入 `results/week2_nsga2_baseline.json`。

## 第三周航线—航速耦合实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week3_coupling.py
```

脚本在相同评价预算下比较固定航速优化航线、固定航线优化航速和航线—航速联合优化，默认每种方法运行 30 次，并输出配对符号检验、HV、IGD+、可行率和评价次数。报告写入 `results/week3_coupling_experiment.json`。

## 第四周独立搜索与协同搜索预实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week4_cooperation.py
```

脚本设置弱、中、强三档天气时间变化，比较独立变量变异和航段影响同步的协同变异，默认每个耦合等级和方法运行 10 次。报告写入 `results/week4_cooperation_preexperiment.json`。

## 第五周协同搜索消融实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week5_ablation.py
```

脚本比较独立搜索、去掉同步机制、去掉局部受影响航段变异和完整协同搜索，默认每个版本运行 10 次。报告写入 `results/week5_cooperation_ablation.json`。

## 第六周天气距离与迁移收益实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week6_weather_distance.py
```

脚本构造12组源环境—目标环境配对，比较全局天气距离和决策相关天气距离对固定预算迁移收益的预测能力，记录HV、IGD+、负迁移率和Spearman相关。报告写入 `results/week6_weather_distance_transfer.json`。当前天气仍为受控合成集合，真实ERA5、GEFS或Copernicus数据接入时可复用同一接口。

## 第七周迁移策略验证与数据可行性实验

```powershell
$env:PYTHONPATH='src'
python scripts/run_week7_transfer_strategies.py
```

脚本在8个目标环境上比较冷启动、随机迁移、全局距离迁移和决策相关距离迁移。所有策略使用相同目标评价预算，并输出HV、IGD+、恢复评价次数、负迁移率、配对符号检验和天气数据可行性报告。结果写入 `results/week7_transfer_strategy_feasibility.json`。
