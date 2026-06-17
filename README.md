# Financial Stock Analysis Agent

基于大模型的智能金融分析平台。用户只需用自然语言描述需求，LLM 便会自动规划分析流程、调用数据获取 / 统计分析 / 可视化 / 回测 / 报告生成等 40+ 个专业工具，最终输出 PPT、HTML 或 PDF 格式的完整研究报告。

## 功能特性

### 智能分析引擎
- **自然语言交互** — 用日常语言描述分析需求，LLM 自动拆解为多步骤工作流并调度执行
- **多轮对话** — 支持上下文记忆，可逐步追问、细化分析维度
- **任务容错** — 步骤执行失败时自动调用 LLM 分析原因并尝试恢复，单个步骤失败不影响整体流程
- **演示模式** — 内置 Mock LLM，无需 API Key 即可体验完整交互流程

### 数据获取
- **A 股个股** — 历史行情（日/周/月）、实时报价、公司基本信息
- **行业板块** — 申万/东方财富行业分类、板块指数行情、成分股列表
- **大盘指数** — 上证综指、深证成指、沪深 300、创业板指等
- **宏观经济** — CPI、PPI、PMI、GDP、M2、社融、LPR 等
- **财务数据** — PE/PB 分位数、ROE、营收增速、利润预测（需 tushare token）

### 统计分析（参考华泰金工研报方法）
- **相关性分析** — Pearson / Spearman / Kendall，含显著性检验
- **回归分析** — 多元线性回归、逐步回归、主成分回归（PCA Regression）
- **多重共线性** — 方差膨胀因子（VIF）检测
- **显著性检验** — t 检验、F 检验、Breusch-Pagan 异方差检验、Durbin-Watson 自相关检验
- **多因子业绩归因** — Fama-French 风格归因分析
- **描述性统计** — 均值、标准差、偏度、峰度、夏普比率、最大回撤

### 周期分析（华泰金工三周期模型）
- **三周期提取** — 基钦周期（~42 月）/ 朱格拉周期（~100 月）/ 库兹涅茨周期（~200 月）
- **频谱分析** — 傅里叶变换、高斯滤波、Butterworth 滤波器
- **周期相位分析** — 识别行业在周期中的领先 / 滞后关系
- **投资时钟** — 基于三周期相位的行业配置建议

### 策略回测
- **分层回测** — 根据预测信号将标的分为 N 层，检验单调性
- **多空对冲回测** — 做多 Top N + 做空 Bottom N
- **滚动窗口回测** — 滑动训练 + 样本外测试
- **行业轮动策略** — 基于 PCA 主成分回归的行业轮动（华泰金工方法）
- **业绩指标** — 年化收益率、夏普比率、最大回撤、Calmar 比率、胜率、盈亏比

### 可视化
- **行情图表** — K 线图、价格走势对比、累计收益率曲线
- **技术指标** — MA 均线（含金叉死叉标注）、MACD、RSI、布林带、KDJ
- **分析图表** — 相关性热力图、因子暴露柱状图、收益率分布直方图
- **回测图表** — 净值曲线、回撤曲线、月度收益热力图、年度收益柱状图
- **配置图表** — 板块动力图、配置占比饼图、雷达图、堆叠面积图

### 报告导出
- **PPT 格式** — 自动生成封面、目录、图表嵌入、金融数字格式化，存至桌面
- **HTML 格式** — 交互式网页报告，支持图表嵌入
- **PDF 格式** — 通过 HTML 转换（可选）

### Web 界面
基于 Gradio 构建，4 个标签页：

| 标签页 | 功能 |
|--------|------|
| 智能分析 | 输入自然语言需求，实时查看执行日志，下载生成的报告 |
| 文件分析 | 上传 PDF / Excel / CSV 文件，LLM 自动解读并生成报告 |
| 工具浏览 | 浏览全部 40+ 工具，查看参数说明，支持单独测试 |
| 报告管理 | 列出历史报告、清理缓存、打开输出目录 |

### CLI 命令行
```bash
main_agent.py              # 交互 REPL 模式
main_agent.py -p "..."     # 单条命令模式
main_agent.py -f xxx.pdf   # 文件分析模式
main_agent.py --demo       # 演示模式（无需 API Key）
```

---

## 项目结构

```
Financial-Stock-Analysis-Agent/
│
├── financial_agent/              # 智能体引擎（核心）
│   ├── __init__.py               # 包入口，导出 FinancialReportAgent 等
│   ├── agent.py                  # 主智能体类，支持 run / stream / analyze_file
│   ├── orchestrator.py           # 任务编排器：LLM 规划 → 拓扑分层 → 并行执行 → 结果聚合
│   ├── llm_client.py             # LLM API 封装（DeepSeek / Kimi），含 Mock 模式
│   ├── data_cleaning.py          # 数据清洗：PDF/Excel/CSV 解析 + PaddleOCR
│   ├── code_interpreter.py       # 代码解释器：生成 → 执行 → 审查 → 自动修复
│   ├── config.py                 # 系统提示词、工具签名生成、PPT 输出路径
│   ├── serialization.py          # 安全 JSON 序列化（处理 DataFrame/ndarray）
│   └── logging_utils.py          # 结构化日志工具
│
├── finance_report_tools/         # 金融分析工具库（40+ 工具）
│   ├── __init__.py               # 自动注册全部工具到全局 ToolRegistry
│   ├── tool_registry.py          # 工具注册中心 + 执行器 + 缓存机制
│   ├── data_tools.py             # 数据获取：A股/板块/指数/基本面/宏观
│   ├── preprocess_tools.py       # 预处理：去极值/标准化/缺失填充/VIF/PCA
│   ├── analysis_tools.py         # 分析：相关/回归/逐步/主成分/显著性/归因
│   ├── cycle_analysis_tools.py   # 周期：三周期频谱分析/相位/投资时钟
│   ├── visualization_tools.py    # 可视化：净值/热力/技术指标/因子暴露
│   ├── backtest_tools.py         # 回测：分层/多空/滚动/行业轮动
│   └── report_tools.py           # 报告：PPT/HTML/PDF/表格/摘要
│
├── web_interface.py              # Gradio Web UI 入口（4 标签页）
├── main_agent.py                 # CLI 入口（5 种运行模式）
├── run_full_pipeline.py          # 全流程集成测试脚本
├── run_demo.bat                  # Windows 演示模式一键启动
├── run_web.bat / run_web.sh      # Web 界面一键启动
├── requirements.txt              # Python 依赖列表
├── .env.example                  # 环境变量配置模板
├── .gitignore
└── README.md
```

### 核心工作流

```
用户输入 (CLI / Web UI)
       │
       ▼
FinancialReportAgent.run()
       │
       ▼
TaskOrchestrator.plan_task()
  └─ LLM 分析需求 → 生成步骤序列（每个步骤指定工具 + 参数 + 依赖关系）
       │
       ▼
TaskOrchestrator.execute_workflow()
  └─ 拓扑分层 → 层内并行执行 → ToolExecutor 调用具体工具
       │
       ▼
结果聚合 + 上下文更新 ($output_N 引用链)
       │
       ▼
export_to_ppt / generate_html_report → 输出报告文件
```

---

## 快速开始

### ⚠️ 前置条件：必须配置 API 密钥

**本项目需要两个独立的 API 密钥才能正常运行全部功能：**

| 密钥 | 用途 | 获取地址 | 必需性 |
|------|------|----------|--------|
| LLM API Key | 驱动智能体思考和任务规划 | [DeepSeek](https://platform.deepseek.com/) 或 [Moonshot](https://platform.moonshot.cn/) | **必须** |
| Tushare Token | 获取 A 股行情、财务数据、资金流向 | [Tushare](https://tushare.pro/) | **强烈建议** |

> **为什么需要 Tushare Token？**
> 
> 项目的主力数据引擎 `akshare` 提供免费行情数据，但存在以下限制：
> - 东方财富 API 有访问频率限制，高频调用会被封 IP
> - PE/PB 分位数、资金流向、财务基本面等高级数据仅 tushare 支持
> - 当 akshare 请求失败时，系统会自动降级到 tushare
> 
> **没有 Tushare Token 也能跑**，但可能遇到数据获取失败或数据不全的问题。
> 注册 tushare.pro 账号后，在个人中心即可获取 token（免费），无需充值。

### 1. 环境要求

- Python 3.10 或更高版本
- Windows / macOS / Linux

### 2. 安装依赖

```bash
# 克隆仓库
git clone https://github.com/kakamiuu/Financial-Stock-Analysis-Agent.git
cd Financial-Stock-Analysis-Agent

# 安装依赖
pip install -r requirements.txt
```

> `paddleocr` 和 `paddlepaddle` 约 500MB+，**仅 PDF OCR 扫描件识别需要**。
> 如果只做股票分析不需要 OCR，可以跳过：
> ```bash
> pip install pandas numpy openpyxl akshare tushare scipy statsmodels scikit-learn matplotlib networkx requests python-dotenv pdfplumber PyMuPDF python-pptx python-docx Pillow gradio python-dateutil typing-extensions
> ```

### 3. 配置 .env 文件

```bash
# 复制配置模板
cp .env.example .env
```

编辑 `.env`，填入你的密钥：

```env
# ========== LLM 提供商（二选一） ==========
LLM_PROVIDER=deepseek

# DeepSeek（推荐）
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
DEEPSEEK_MODEL=deepseek-v4-pro

# 或者 Kimi
# LLM_PROVIDER=kimi
# KIMI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# KIMI_MODEL=moonshot-v1-8k

# ========== Tushare（强烈建议填写） ==========
TUSHARE_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# ========== 其他可选配置 ==========
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=4000
```

### 4. 启动

```bash
# Web 界面（推荐）
python web_interface.py
# 浏览器访问 http://localhost:7860

# 或命令行模式
python main_agent.py
```

---

## 使用示例

### Web 界面示例

在"智能分析"输入框中可以输入任意自然语言指令：

```
# 个股分析
分析600519贵州茅台近一年走势，K线图、均线交叉、MACD、RSI，计算收益率和波动率，生成PPT报告

# 行业轮动
PCA行业轮动策略分析A股周期板块（煤炭/有色/钢铁），配置建议

# 策略回测
对000001.SZ和000002.SZ构建动量策略回测，训练窗口242周，分层5层

# 风险评估
对600519进行风险评估：历史VaR/CVaR、最大回撤分析、压力测试

# 研报解读（上传PDF文件）
分析这份券商研报的核心观点和推荐逻辑
```

### 命令行示例

```bash
# 交互模式（逐轮对话）
python main_agent.py

# 单条命令
python main_agent.py -p "分析茅台近一年走势，均线/MACD/RSI/布林带，生成PPT报告"

# PDF 研报分析
python main_agent.py -f "/path/to/行业轮动策略研报.pdf"

# Excel 数据分析
python main_agent.py -f "/path/to/financial_data.xlsx"

# 演示模式（Mock LLM，无需任何密钥，体验完整流程）
python main_agent.py --demo
python web_interface.py --mock
```

---

## 完整工具列表

### 数据获取 (data_tools)
| 工具 | 说明 |
|------|------|
| `get_stock_data` | 获取 A 股个股历史行情（OHLCV） |
| `get_sector_data` | 获取行业板块指数行情 |
| `get_index_data` | 获取大盘指数行情 |
| `get_sector_mapping` | 获取行业分类与成分股映射 |
| `get_fundamental_data` | 获取 PE/PB/ROE 等基本面数据 |
| `get_macro_data` | 获取宏观经济指标（CPI/PMI/M2 等） |
| `get_stock_list` | 获取 A 股全量股票列表 |
| `get_sector_list` | 获取行业板块列表 |

### 预处理 (preprocess_tools)
| 工具 | 说明 |
|------|------|
| `winsorize` | 中位数去极值法（华泰金工标准方法） |
| `standardize` | Z-Score 标准化 / Min-Max 归一化 |
| `normalize` | 数据中心化（去均值） |
| `fill_missing` | 缺失值填充（前向/后向/插值） |
| `remove_outliers` | 异常值检测与删除 |
| `calculate_returns` | 计算收益率（简单/对数） |
| `resample_frequency` | 时间序列频率转换 |
| `calculate_vif` | 方差膨胀因子（多重共线性诊断） |
| `pca_transform` | 主成分分析降维 |

### 统计分析 (analysis_tools)
| 工具 | 说明 |
|------|------|
| `correlation_analysis` | Pearson/Spearman/Kendall 相关矩阵 |
| `regression_analysis` | 多元线性回归（含 t/F 检验） |
| `stepwise_regression` | 逐步回归（前向/后向/双向） |
| `pca_regression` | 主成分回归（处理共线性） |
| `significance_test` | 显著性检验 |
| `descriptive_stats` | 描述性统计（均值/标准差/偏度/峰度） |
| `rolling_regression` | 滚动窗口回归 |
| `performance_attribution` | 多因子业绩归因 |
| `factor_analysis` | 探索性因子分析 |

### 周期分析 (cycle_analysis_tools)
| 工具 | 说明 |
|------|------|
| `log_yoy_transform` | 对数同比变换（消除趋势） |
| `gaussian_filter` | 高斯滤波提取周期信号 |
| `fourier_transform` | 傅里叶频谱分析 |
| `three_cycle_regression` | 周期三因子定价模型 |
| `cycle_phase_analysis` | 周期相位领先/滞后分析 |
| `sector_rotation_clock` | 三周期投资时钟配置建议 |
| `z_domain_analysis` | Z 域幅度和相位分析 |
| `six_sector_clustering` | 六大板块聚类分析 |

### 回测 (backtest_tools)
| 工具 | 说明 |
|------|------|
| `layered_backtest` | 分层回测（检验预测单调性） |
| `long_short_backtest` | 多空对冲回测 |
| `calculate_performance_metrics` | 年化收益/夏普/最大回撤/Calmar |
| `rolling_backtest` | 滚动窗口样本外回测 |
| `parameter_sensitivity` | 参数敏感性分析 |
| `build_sector_rotation_strategy` | PCA 行业轮动策略构建 |
| `three_cycle_backtest` | 三周期投资时钟回测 |

### 可视化 (visualization_tools)
| 工具 | 说明 |
|------|------|
| `plot_price_chart` | K 线 / 收盘价走势图 |
| `plot_cumulative_returns` | 累计收益率对比曲线 |
| `plot_nav_curve` | 净值曲线图 |
| `plot_correlation_heatmap` | 相关性热力图 |
| `plot_factor_exposure` | 因子暴露柱状图 |
| `plot_drawdown` | 回撤分析图 |
| `plot_rolling_metrics` | 滚动夏普/波动率 |
| `plot_backtest_results` | 综合回测结果（净值+回撤+月度热力+年度柱状） |
| `plot_macd` / `plot_rsi` / `plot_bollinger` / `plot_kdj` | 技术指标图 |
| `plot_ma_cross` | 均线分析（含金叉死叉标注） |
| `plot_sector_momentum` | 板块动力图 |
| `plot_pie_chart` | 配置占比饼图 |
| `plot_radar` | 多维度雷达图 |

### 报告生成 (report_tools)
| 工具 | 说明 |
|------|------|
| `export_to_ppt` | 导出为 PPT（自动封面/目录/图表/数字格式化） |
| `generate_html_report` | 生成 HTML 交互式报告 |
| `generate_report_summary` | 生成执行摘要 |
| `generate_summary_table` | 生成汇总表格 |

---

## Web 界面详情

启动后打开 `http://localhost:7860`，四个标签页功能：

### Tab 1: 智能分析
- 输入框支持自然语言分析需求
- 快速示例按钮一键填充
- Provider / Model 下拉框实时切换
- 可填写自定义 API Key 和 Tushare Token（留空则使用 .env 配置）
- 实时日志输出 + PPT 下载链接

### Tab 2: 文件分析
- 支持 PDF / Excel / CSV / TXT 上传
- PDF 自动 OCR 识别扫描件
- 可选填写分析要求（提取数据 / 总结观点 / 生成报告）

### Tab 3: 工具浏览
- 按类别浏览全部 40+ 工具
- 查看每个工具的参数 schema 和说明
- 支持工具名称搜索

### Tab 4: 报告管理
- 列出历史生成的报告文件
- 一键清空缓存 / 打开输出目录

### 启动参数
```bash
python web_interface.py                    # 默认 localhost:7860
python web_interface.py --port 8080        # 自定义端口
python web_interface.py --share            # 生成公网分享链接
python web_interface.py --mock             # Mock LLM 模式（无需密钥）
```

---

## 数据来源说明

| 数据类型 | 主要来源 | 备用来源 | 需要 Token |
|----------|----------|----------|------------|
| 个股行情 | akshare (东方财富) | tushare / 腾讯 / 新浪 | 否 |
| 板块指数 | akshare (东方财富) | tushare | 否 |
| 大盘指数 | akshare (东方财富) | tushare | 否 |
| 宏观经济 | akshare | - | 否 |
| PE/PB 分位数 | tushare | - | **是** |
| 财务基本面 | tushare | - | **是** |
| 资金流向 | tushare | - | **是** |

---

## 常见问题

**Q: 启动报错 `API Key 未设置`？**
A: 在项目根目录创建 `.env` 文件并填入 `DEEPSEEK_API_KEY` 或 `KIMI_API_KEY`，或在 Web 界面 API Key 输入框中填写。

**Q: 数据获取失败 / 超时？**
A: akshare 底层访问东方财富 API，在国内网络环境下通常正常。如果失败，尝试在 `.env` 中配置 `TUSHARE_TOKEN` 作为备用数据源。

**Q: 东方财富 API 频繁报错？**
A: 触发了反爬限制。配置 `TUSHARE_TOKEN` 后系统会自动切换数据源，或等待几分钟后重试。

**Q: paddleocr 安装失败？**
A: OCR 仅用于扫描版 PDF，不是核心功能。可以注释掉 `requirements.txt` 中的 `paddleocr` 和 `paddlepaddle` 再安装。

**Q: PPT 生成后在哪里？**
A: 默认保存在桌面 `金融分析PPT` 文件夹。可在 `.env` 中通过 `REPORT_PPT_OUTPUT_DIR` 自定义路径。

**Q: 支持哪些 LLM 模型？**
A: DeepSeek (v4-pro / chat / coder) 和 Kimi Moonshot (v1-8k / 32k / 128k)。推荐 DeepSeek v4-pro，性价比最高。

**Q: Mock 模式是什么？**
A: 内置模拟 LLM 客户端，返回预设的金融分析响应，用于演示系统交互流程，无需任何 API Key。CLI 加 `--demo`，Web 加 `--mock`。

---

## 技术栈

`Python 3.10+` · `Gradio 4` · `DeepSeek API` · `Kimi API` · `pandas` · `numpy` · `scikit-learn` · `scipy` · `statsmodels` · `matplotlib` · `networkx` · `akshare` · `tushare` · `python-pptx` · `python-docx` · `PyMuPDF` · `pdfplumber` · `PaddleOCR`

---

## 免责声明

本工具仅供学习和研究参考，不构成任何投资建议。所有分析结果基于历史数据和统计模型，过往表现不代表未来收益。投资有风险，入市需谨慎。
