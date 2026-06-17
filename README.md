# 金融分析报告工具库

为大模型生成金融分析报告提供的标准化工具调用模块，参考华泰金工研报模板设计，支持数据获取、预处理、统计分析、可视化、回测和报告生成等全流程功能。

## 项目结构

```
finance_report_tools/
├── __init__.py              # 包入口，自动注册所有工具
├── tool_registry.py         # 工具注册中心和执行器
├── data_tools.py            # 数据获取工具
├── preprocess_tools.py      # 数据预处理工具
├── analysis_tools.py        # 统计分析工具
├── cycle_analysis_tools.py  # 周期分析工具
├── visualization_tools.py   # 可视化工具
├── backtest_tools.py        # 回测工具
└── report_tools.py          # 报告生成工具

requirements.txt          # 依赖列表
README.md                 # 项目文档
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基础使用

```python
from finance_report_tools import tool_registry, ToolExecutor

# 创建工具执行器
executor = ToolExecutor(tool_registry)

# 执行工具调用
result = executor.execute("get_stock_data", {
    "symbol": "000001",
    "start_date": "20230101",
    "end_date": "20231231"
})

if result['success']:
    data = result['result']['data']
    print(data.head())
```

### 工具流水线示例

```python
# 定义分析流程
steps = [
    {
        "tool_name": "get_stock_data",
        "params": {
            "symbol": "000001",
            "start_date": "20230101",
            "end_date": "20231231"
        },
        "save_as": "stock_data"
    },
    {
        "tool_name": "calculate_returns",
        "params": {
            "data": "$stock_data",
            "price_col": "close",
            "method": "log"
        },
        "save_as": "returns"
    },
    {
        "tool_name": "descriptive_stats",
        "params": {
            "data": "$returns",
            "columns": ["return"]
        }
    }
]

# 执行流水线
results = executor.execute_pipeline(steps)
```

## 工具分类

### 1. 数据获取工具 (data)

| 工具名称 | 功能描述 |
|---------|---------|
| `get_stock_data` | 获取A股个股历史行情数据 |
| `get_sector_data` | 获取行业/板块指数数据 |
| `get_index_data` | 获取大盘指数数据 |
| `get_sector_mapping` | 获取行业板块分类映射关系 |
| `get_fundamental_data` | 获取基本面财务数据 |
| `get_macro_data` | 获取宏观经济指标数据 |
| `get_stock_list` | 获取A股股票列表 |
| `get_sector_list` | 获取行业板块列表 |

### 2. 数据预处理工具 (preprocess)

| 工具名称 | 功能描述 |
|---------|---------|
| `winsorize` | 中位数去极值法（华泰金工方法） |
| `standardize` | Z-Score标准化和Min-Max归一化 |
| `normalize` | 数据中心化（去均值） |
| `fill_missing` | 缺失值填充 |
| `calculate_returns` | 计算收益率序列 |
| `resample_frequency` | 时间序列频率转换 |
| `remove_outliers` | 异常值检测与删除 |
| `calculate_vif` | 计算方差膨胀因子(VIF) |
| `pca_transform` | 主成分分析变换 |

### 3. 统计分析工具 (analysis)

| 工具名称 | 功能描述 |
|---------|---------|
| `correlation_analysis` | 相关性分析 |
| `regression_analysis` | 多元线性回归分析 |
| `stepwise_regression` | 逐步回归分析 |
| `pca_regression` | 主成分回归分析 |
| `significance_test` | 显著性检验 |
| `descriptive_stats` | 描述性统计 |
| `rolling_regression` | 滚动窗口回归分析 |
| `performance_attribution` | 多因子业绩归因分析 |
| `ct_statistic` | 计算CT统计量 |
| `factor_analysis` | 探索性因子分析 |

### 4. 可视化工具 (visualization)

| 工具名称 | 功能描述 |
|---------|---------|
| `plot_nav_curve` | 绘制净值曲线 |
| `plot_correlation_heatmap` | 绘制相关性热力图 |
| `plot_sector_momentum` | 绘制板块动力图 |
| `plot_return_distribution` | 绘制收益率分布图 |
| `plot_cumulative_returns` | 绘制累计收益率对比图 |
| `plot_drawdown` | 绘制回撤分析图 |
| `plot_rolling_metrics` | 绘制滚动指标图 |
| `plot_factor_exposure` | 绘制因子暴露图 |
| `plot_backtest_results` | 绘制综合回测结果图 |
| `create_sector_power_graph` | 创建板块动力关系图 |
| `generate_chart_summary` | 将多个图表组合成HTML |

### 5. 回测工具 (backtest)

| 工具名称 | 功能描述 |
|---------|---------|
| `layered_backtest` | 分层回测（华泰金工方法） |
| `long_short_backtest` | 多空对冲回测 |
| `calculate_performance_metrics` | 计算业绩指标 |
| `rolling_backtest` | 滚动窗口回测 |
| `parameter_sensitivity` | 参数敏感性分析 |
| `build_sector_rotation_strategy` | 构建行业轮动策略 |
| `cycle_based_sector_rotation_backtest` | 基于周期三因子的行业轮动回测（新增） |
| `three_cycle_backtest` | 三周期投资时钟回测（新增） |

### 6. 周期分析工具 (cycle_analysis) [新增]

参考华泰金工研报《周期视角下的行业轮动实证分析》实现的三周期模型工具集：

| 工具名称 | 功能描述 |
|---------|---------|
| `log_yoy_transform` | 对数同比变换，消除趋势项 |
| `gaussian_filter` | 高斯滤波器提取周期信号 |
| `fourier_transform` | 傅里叶变换频谱分析 |
| `three_cycle_regression` | 周期三因子回归定价模型 |
| `cycle_phase_analysis` | 周期相位分析，识别领先滞后关系 |
| `sector_rotation_clock` | 三周期投资时钟配置建议 |
| `z_domain_analysis` | Z域分析，展示幅度和相位分化 |
| `train_window_analysis` | 训练窗口长度敏感性分析 |
| `six_sector_clustering` | 六大板块聚类（上游/中游/下游/金融/消费/成长） |

### 7. 报告生成工具 (report)

| 工具名称 | 功能描述 |
|---------|---------|
| `create_report_structure` | 创建报告结构模板 |
| `generate_html_report` | 生成HTML报告 |
| `generate_summary_table` | 生成汇总表格 |
| `format_number` | 格式化数字 |
| `create_report_section` | 创建报告章节 |
| `add_chart_to_report` | 添加图表到报告 |
| `export_to_ppt` | 导出为PPT格式 |
| `generate_report_summary` | 生成执行摘要 |

## 特色功能

### 1. 华泰金工研报方法实现

- **中位数去极值法**: `winsorize` 工具实现了研报中的中位数去极值方法
- **VIF共线性检测**: `calculate_vif` 工具用于检测多重共线性
- **逐步回归**: `stepwise_regression` 工具实现变量选择
- **主成分回归**: `pca_regression` 工具用于处理共线性并构建预测模型
- **CT统计量**: `ct_statistic` 工具衡量回归模型的经济意义
- **分层回测**: `layered_backtest` 工具检验预测能力的单调性

### 2. 板块动力图

`create_sector_power_graph` 工具可以生成板块间的传导关系图，
红色实线表示正向影响，绿色虚线表示负向影响。

### 3. 业绩归因分析

`performance_attribution` 工具基于Fama-French五因子模型进行业绩归因，
帮助分析策略收益的来源。

### 4. 三周期模型分析 [新增]

参考华泰金工研报《周期视角下的行业轮动实证分析》和《2018中国与全球市场的机会、风险》，
实现完整的三周期模型分析框架：

- **三周期分解**: 基钦周期（42个月）、朱格拉周期（100个月）、库兹涅茨周期（200个月）
- **高斯滤波**: 使用高斯滤波器提取特定周期信号，衰减系数α=10
- **周期三因子回归**: y = β0 + β1*x1 + β2*x2 + β3*x3 + ε
- **投资时钟**: 基于三周期状态给出行业配置建议
- **六大板块聚类**: 周期上游/中游/下游、大金融、消费、成长

## 完整示例

- `examples/example_sector_rotation.py` - 基于主成分回归的行业轮动策略
- `examples/example_cycle_sector_rotation.py` - 基于三周期模型的行业轮动策略（新增）

运行示例：

```bash
cd examples
python example_sector_rotation.py
```

## API 设计

### 工具注册机制

```python
from finance_report_tools.tool_registry import ToolRegistry, Tool

# 创建工具
my_tool = Tool(func, metadata)

# 注册到全局注册器
from finance_report_tools import tool_registry
tool_registry.register(my_tool)
```

### 工具执行器

```python
from finance_report_tools import ToolExecutor

executor = ToolExecutor(tool_registry)

# 单步执行
result = executor.execute("tool_name", params, save_as="key")

# 流水线执行
results = executor.execute_pipeline([
    {"tool_name": "tool1", "params": {...}, "save_as": "data1"},
    {"tool_name": "tool2", "params": {"data": "$data1"}, "save_as": "data2"}
])

# 获取上下文
context = executor.get_context("key")
```

### 工具发现

```python
# 列出所有工具
all_tools = tool_registry.list_tools()

# 按类别筛选
data_tools = tool_registry.list_tools(category="data")

# 获取工具信息
tool_info = tool_registry.get_tool_info("regression_analysis")

# 搜索工具
search_results = tool_registry.search_tools("回归")
```

## 与LLM集成

该工具库设计用于大模型调用，每个工具都有详细的元数据描述，
包括功能说明、参数schema和示例，便于LLM理解和使用。

工具调用示例（供LLM参考）：

```json
{
  "tool_name": "regression_analysis",
  "params": {
    "data": "$processed_data",
    "y_col": "target_return",
    "x_cols": ["factor1", "factor2", "factor3"],
    "add_constant": true
  }
}
```

## 注意事项

1. **数据获取**: 需要安装 `akshare` 库，且依赖网络连接
2. **可视化**: 图表以base64编码返回，便于嵌入HTML报告
3. **内存使用**: 处理大量数据时注意内存占用
4. **计算性能**: 部分统计计算可能较耗时，如主成分分析

## 许可证

MIT License

## 参考

- 华泰金工研报: 《基于通用回归模型的行业轮动策略》(2017)
- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample.
- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds.
