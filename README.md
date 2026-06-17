# Financial Stock Analysis Agent

基于大模型的智能金融分析平台，支持自然语言驱动的股票分析、研报解读、自动报告生成和策略回测。

## 功能特性

- **自然语言交互** — 用日常语言描述需求，LLM 自动规划并执行多步骤分析流程
- **数据获取** — 覆盖 A 股个股、行业板块、大盘指数、宏观经济指标、财务基本面数据
- **统计分析** — 相关性分析、回归分析、主成分回归（PCA）、显著性检验、多因子业绩归因
- **周期分析** — 三周期模型（基钦周期/朱格拉周期/库兹涅茨周期），参考华泰金工研报方法
- **策略回测** — 分层回测、多空对冲回测、滚动窗口回测、行业轮动策略、参数敏感性分析
- **可视化** — 净值曲线、热力图、技术指标图（MA/MACD/RSI/布林带/KDJ）、因子暴露图等
- **报告导出** — 支持 PPT、HTML、PDF 格式，自动生成目录、图表嵌入和金融格式化
- **Web 界面** — Gradio 构建的 4 标签页 UI，支持智能分析、文件上传、工具浏览、报告管理
- **多模型支持** — DeepSeek / Kimi (Moonshot)，可在 Web UI 中切换

## 项目结构

```
├── financial_agent/              # 智能体引擎
│   ├── agent.py                  # 主智能体 (FinancialReportAgent)
│   ├── orchestrator.py           # 任务规划与调度 (TaskOrchestrator)
│   ├── llm_client.py             # LLM API 客户端 (DeepSeek / Kimi)
│   ├── data_cleaning.py          # 数据清理 (PDF/Excel/CSV + OCR)
│   ├── code_interpreter.py       # 代码解释器 (生成/执行/自查/修复)
│   ├── config.py                 # 系统配置与提示词
│   ├── serialization.py          # 安全 JSON 序列化
│   └── logging_utils.py          # 结构化日志
│
├── finance_report_tools/         # 金融分析工具库
│   ├── tool_registry.py          # 工具注册中心 & 执行器
│   ├── data_tools.py             # 数据获取 (A股/板块/指数/宏观)
│   ├── preprocess_tools.py       # 数据预处理 (去极值/标准化/缺失填充/VIF)
│   ├── analysis_tools.py         # 统计分析 (相关/回归/主成分/显著性)
│   ├── cycle_analysis_tools.py   # 周期分析 (三周期频谱分析)
│   ├── visualization_tools.py    # 可视化 (净值/热力/技术指标)
│   ├── backtest_tools.py         # 回测 (分层/多空/滚动/行业轮动)
│   └── report_tools.py           # 报告生成 (PPT/HTML/PDF)
│
├── main_agent.py                 # CLI 入口
├── web_interface.py              # Web UI 入口
├── run_full_pipeline.py          # 全流程测试脚本
├── requirements.txt              # 依赖列表
└── .env.example                  # 环境变量模板
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 注意：`paddleocr` 和 `paddlepaddle` 较大（约 500MB+），仅 PDF OCR 功能需要。如果不需要 OCR，可手动跳过这两个包。

### 2. 配置 API 密钥

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入至少一个 LLM 提供商的 API 密钥：

```env
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-your-key-here
```

### 3. 启动

**Web 界面：**
```bash
python web_interface.py
# 打开 http://localhost:7860
```

**命令行：**
```bash
# 交互模式
python main_agent.py

# 单条分析
python main_agent.py -p "分析茅台近一年走势，MA/MACD/RSI，生成PPT报告"

# 文件分析
python main_agent.py -f report.pdf

# 演示模式 (无需 API Key)
python main_agent.py --demo
```

## 可用模型

| 提供商 | 模型 | 说明 |
|--------|------|------|
| DeepSeek | `deepseek-v4-pro` | 推荐，综合能力强 |
| DeepSeek | `deepseek-chat` | 标准版本 |
| Kimi (Moonshot) | `moonshot-v1-8k` | 8K 上下文 |
| Kimi (Moonshot) | `moonshot-v1-32k` | 32K 上下文 |

## 工具分类一览

| 类别 | 工具数 | 主要工具 |
|------|--------|----------|
| 数据获取 | 9 | `get_stock_data`, `get_sector_data`, `get_index_data`, `get_fundamental_data`, `get_macro_data` |
| 预处理 | 8 | `winsorize`, `standardize`, `calculate_returns`, `pca_transform`, `calculate_vif` |
| 统计分析 | 10 | `correlation_analysis`, `regression_analysis`, `pca_regression`, `descriptive_stats` |
| 可视化 | 15+ | `plot_nav_curve`, `plot_correlation_heatmap`, `plot_factor_exposure`, `plot_backtest_results` |
| 回测 | 7 | `layered_backtest`, `long_short_backtest`, `build_sector_rotation_strategy` |
| 周期分析 | 9 | `three_cycle_regression`, `sector_rotation_clock`, `fourier_transform` |
| 报告生成 | 8 | `export_to_ppt`, `generate_html_report`, `generate_summary_table` |

## 数据来源

- **行情数据**: akshare (东方财富), tushare
- **基本面**: tushare
- **宏观经济**: akshare
- **备用源**: 腾讯财经、新浪财经

配置 `TUSHARE_TOKEN` 可解锁 PE/PB 分位数、资金流向等高级数据。

## 技术栈

`Python 3.10+` · `Gradio` · `DeepSeek / Kimi API` · `pandas` · `scikit-learn` · `matplotlib` · `akshare` · `tushare` · `python-pptx` · `PyMuPDF`

## 免责声明

本工具仅供学习和研究参考，不构成任何投资建议。投资有风险，入市需谨慎。
