# 开题前第 1 周数据目录

当前目录保留数据格式说明。示例天气场通过 `shipopt.sample_data.make_synthetic_environment` 生成，不依赖外部下载。

## 天气数组格式

天气变量使用三维数组，维度顺序为 `(time, y, x)`。当前接口支持以下变量：

- `wind_speed`
- `wind_direction`
- `wave_height`
- `current_speed`
- `current_direction`

正式实验接入 ERA5、GEFS 或 Copernicus 数据时，需要将数据转换为该格式，并记录时间范围、空间分辨率、单位、缺失值处理方式和插值方法。

## 无账号条件下的第一周实验

shipopt.sample_data.make_controlled_ensemble 生成 20 个带空间扰动和局地风暴情景的可复现实验场景。它用于验证插值、航行评价、障碍掩膜和场景级 CVaR。该数据属于受控模拟数据，不能替代 ERA5、GEFS 或 Copernicus 的真实观测和预报数据。

运行第一周实验：

powershell
$env:PYTHONPATH='src'
python scripts/run_week1_experiment.py

结果写入 results/week1_controlled_report.json。
