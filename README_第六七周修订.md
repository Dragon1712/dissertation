# 第六、七周实验修订 v2

以仓库 main 的 `3c66fde173cd3e088dd54ed86d9855df90a34b0a` 为参考。解压到仓库根目录，覆盖 `scripts/run_week6_weather_distance.py`、`scripts/run_week7_transfer_strategies.py`、`scripts/run_week7_distance_ablation.py`，新增其余文件。原 `src/shipopt` 不替换，因此其他周实验保持原状；本修订只保证 v2 脚本使用可行前沿，旧脚本仍可能有同类评价问题。旧结果不删除、不覆盖。

## 运行

在仓库根目录执行（Windows PowerShell/Linux 均可，Python >= 3.10，沿用原 NumPy 环境）：

```sh
python -m compileall scripts tests/test_week67_revision.py
python -m unittest discover -s tests -p test_week67_revision.py
python scripts/run_week6_weather_distance.py --smoke
python scripts/run_week7_transfer_strategies.py --smoke
python scripts/run_week7_distance_ablation.py --smoke
```

通过后运行完整实验：

```sh
python scripts/run_week6_weather_distance.py
python scripts/run_week7_transfer_strategies.py
python scripts/run_week7_distance_ablation.py
```

输出位于 results/，文件名新增 `_v2`；smoke 输出另带 `_smoke`，不可当作正式结果。默认第六周 32 对、第七周 24 个目标（每种约束 8 个），种群 24、10 代等价预算、12 个气象场景，每次目标搜索 264 次完整集合目标评价。可通过 `--help` 查询规模参数。第七周正常 100h、紧约束 70h、极端约束 50h。70/50 是否真正产生压力需根据可行率和全速路线诊断判断。全速枚举只是压力诊断，不能证明全局不可行。

## 口径和改动

- P0：只以可行非支配解构造经验参考前沿。空前沿 HV=0，IGD+=null，显式记录 has_feasible、最小约束违反、可行率；全方法均失败时不计入负迁移率。IGD+ 只对双方可行的配对统计，报告样本数。HV 与 IGD+ 使用统一固定参考尺度 [5000,120,7000] 归一化，数值不能和旧报告直接比较。若可行目标超出参考点，主动报错而非静默裁剪；应统一扩大参考点后重跑所有对照组。参考前沿是当次方法的联合经验前沿，不是真实 Pareto 前沿。
- P0：目标环境的初始化、诊断、重评、修复、后代评价共用 Budget。诊断已评估的个体复用，未选源的诊断成本仍计入预算。历史种群训练与单场景历史轨迹缓存属于共享离线成本，分别记录，目标预算公平性不等同于端到端实际耗时。辅助天气查询不属于完整目标评价，协同算子额外采样单列；天气距离计算、结构修复等仍有计算开销。source audit 及全速路线试验为独立的事后评价，不参与策略决策；需要纳入总体实验计算开销时单独相加。search_seconds 只覆盖优化阶段，不含先行诊断和天气距离计算。
- P1：全局距离与决策距离使用固定物理尺度，避免每对环境自行归一化。决策距离使用历史代表情景下航段出发时刻、位置、航段距离权重。四种源环境含航路内外扰动、移动风暴和流速差异；选择分歧率与逐源反事实实际收益单独报告，不预设决策距离必胜。合成源围绕目标构造，属于受控机制验证，不是现实历史库的证明。
- P1：第六周包含直接迁移、局部协同、下游时间传播协同；下游算子根据代表气象场的流向流速预测航段时间，以 0.35 权重补偿后续航段到达时间偏移，参数未调优。该预测只近似真实航行过程，不能保证强时变下收益。将天气覆盖延长到 120h。第七周增加独立门控与门控+下游协同对照，距离消融包括天气、天气+目标、天气+风险、天气+可行性。
- P2：门控以预先设定的 50% 探测可行率为阈值，低于阈值尝试提速 15%（限速内）；仍失败则重新随机初始化，所有目标评价均计入预算。门控阈值及混合权重只是待验证的初始设定，不能写成已经证明最优。
- P2：真实气象数据尚未提供。`run_week7_real_weather.py` 接收预处理后的真实历史与目标集合数据，不伪造下载数据、不填充合成场景；它是试验入口而非 ERA5/Copernicus 自动下载或完整预处理器。正式实验须多个独立航次与历史环境、严格按时间切分并验证气象情景构造及船舶模型。

## 真实气象数据接口

每个 NPZ 需包含 x/y（升序经纬度，覆盖原航线）、times（相对小时，0 起始且覆盖 >=120 小时）、navigable（二维布尔海陆可航掩膜）、wind_speed/current_speed（m/s）、wind_direction/current_direction（弧度，向东为零，逆时针，表示矢量去向，与现有船舶模型一致）、wave_height（m）、provenance（标量字符串，注明数据集、时间范围、预处理版本）。五个天气变量形状均为 `(scenario,time,y,x)`，至少两个真实或有明确构造依据的情景；各文件需要相同网格、相对时间、掩膜和情景数。原模型天气采样的方向插值和船舶模型简化仍需真实数据阶段专门验证，不得将该入口视为海事运行级安全验证。

示例（替换为自己的文件）：

```sh
python scripts/run_week7_real_weather.py --target data/target.npz --sources data/history1.npz data/history2.npz --level tight
```

## 验证状态

提供语法编译检查及回归测试源码。当前环境无法克隆仓库、没有原始完整依赖和真实天气数据，因此未在真实仓库执行单元测试或重跑完整实验。请先执行 smoke 与回归测试再执行正式规模，检查所有评价计数及约束分组。没有提供或生成任何虚构实验结果。GitHub 未修改。
