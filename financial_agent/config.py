"""
智能体配置模块
提供类型安全的配置管理和验证
"""
import os
import warnings
from typing import Optional

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal  # Python < 3.8
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# ==================== 代理配置（在网络请求前设置） ====================
# 设置系统代理环境变量，akshare/requests等库会自动读取
_proxy = os.getenv("HTTP_PROXY", "") or os.getenv("AKSHARE_PROXY", "")
if _proxy:
    os.environ["HTTP_PROXY"] = _proxy
    os.environ["HTTPS_PROXY"] = os.getenv("HTTPS_PROXY", _proxy)
    print(f"[PROXY] 已配置网络代理: {_proxy}")


class ConfigurationError(Exception):
    """配置错误异常"""
    pass


def get_env_float(key: str, default: float, min_val: float = None, max_val: float = None) -> float:
    """安全获取浮点数环境变量"""
    try:
        value = float(os.getenv(key, str(default)))
        if min_val is not None and value < min_val:
            warnings.warn(f"{key}={value} 小于最小值 {min_val}, 使用默认值 {default}")
            return default
        if max_val is not None and value > max_val:
            warnings.warn(f"{key}={value} 大于最大值 {max_val}, 使用默认值 {default}")
            return default
        return value
    except ValueError:
        warnings.warn(f"{key} 格式错误, 使用默认值 {default}")
        return default


def get_env_int(key: str, default: int, min_val: int = None, max_val: int = None) -> int:
    """安全获取整数环境变量"""
    try:
        value = int(os.getenv(key, str(default)))
        if min_val is not None and value < min_val:
            warnings.warn(f"{key}={value} 小于最小值 {min_val}, 使用默认值 {default}")
            return default
        if max_val is not None and value > max_val:
            warnings.warn(f"{key}={value} 大于最大值 {max_val}, 使用默认值 {default}")
            return default
        return value
    except ValueError:
        warnings.warn(f"{key} 格式错误, 使用默认值 {default}")
        return default


def get_env_bool(key: str, default: bool) -> bool:
    """安全获取布尔值环境变量"""
    return os.getenv(key, str(default)).lower() in ("true", "1", "yes")


# ==================== LLM 配置 ====================
# 当前使用的 LLM 提供商 (kimi / deepseek)
LLM_PROVIDER: Literal["kimi", "deepseek"] = os.getenv("LLM_PROVIDER", "kimi").lower()

# ---- Kimi (Moonshot) 配置 ----
KIMI_API_KEY: str = os.getenv("KIMI_API_KEY", "")
KIMI_API_BASE: str = os.getenv("KIMI_API_BASE", "https://api.moonshot.cn/v1")
KIMI_MODEL: str = os.getenv("KIMI_MODEL", "moonshot-v1-8k")

# ---- DeepSeek 配置 ----
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE: str = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")

# ---- tushare 配置 ----
TUSHARE_TOKEN: str = os.getenv("TUSHARE_TOKEN", "")

# ---- 根据提供商选择当前 LLM 配置 ----
if LLM_PROVIDER == "deepseek":
    LLM_API_KEY: str = DEEPSEEK_API_KEY
    LLM_API_BASE: str = DEEPSEEK_API_BASE
    LLM_MODEL: str = DEEPSEEK_MODEL
elif LLM_PROVIDER == "kimi":
    LLM_API_KEY: str = KIMI_API_KEY
    LLM_API_BASE: str = KIMI_API_BASE
    LLM_MODEL: str = KIMI_MODEL
else:
    warnings.warn(f"未知的 LLM_PROVIDER: {LLM_PROVIDER}, 使用默认值 kimi")
    LLM_API_KEY: str = KIMI_API_KEY
    LLM_API_BASE: str = KIMI_API_BASE
    LLM_MODEL: str = KIMI_MODEL

LLM_TEMPERATURE: float = get_env_float("LLM_TEMPERATURE", 0.7, min_val=0.0, max_val=2.0)
LLM_MAX_TOKENS: int = get_env_int("LLM_MAX_TOKENS", 4000, min_val=100, max_val=100000)

# ==================== 代码解释器配置 ====================
MAX_RETRIES: int = get_env_int("MAX_RETRIES", 3, min_val=0, max_val=10)
ENABLE_CODE_REVIEW: bool = get_env_bool("ENABLE_CODE_REVIEW", True)
CODE_TIMEOUT: int = get_env_int("CODE_TIMEOUT", 60, min_val=1, max_val=600)

# ==================== 数据清理配置 ====================
ENABLE_OCR: bool = get_env_bool("ENABLE_OCR", True)
OCR_LANG: str = os.getenv("OCR_LANG", "ch")

# ==================== 报告生成配置 ====================
REPORT_TEMPLATE_DIR: str = os.getenv("REPORT_TEMPLATE_DIR", "./templates")
REPORT_OUTPUT_DIR: str = os.getenv("REPORT_OUTPUT_DIR", "./output")
DEFAULT_REPORT_FORMAT: str = os.getenv("DEFAULT_REPORT_FORMAT", "markdown")


def get_ppt_output_dir() -> str:
    """获取PPT/报告输出目录（跨平台）
    优先级：环境变量 REPORT_PPT_OUTPUT_DIR > 桌面/金融分析PPT
    """
    env_dir = os.getenv("REPORT_PPT_OUTPUT_DIR", "")
    if env_dir and os.path.isdir(os.path.dirname(env_dir) or env_dir):
        return env_dir
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    if not os.path.isdir(desktop):
        desktop = os.path.expanduser("~")
    return os.path.join(desktop, "金融分析PPT")

# ==================== 系统提示词 ====================
AGENT_SYSTEM_PROMPT = """你是一个专业的金融分析报告生成智能体，整合了数据清理、代码解释和金融分析工具。

你的核心能力包括:
1. **数据清理**: 从PDF、Excel、CSV等格式提取和清洗财务数据
2. **代码生成与执行**: 自动生成Python代码进行数据分析，支持自动修复错误
3. **金融分析**: 股票分析、行业轮动、周期分析、回测等
4. **可视化**: 生成专业的金融图表
5. **报告生成**: 生成结构化的金融分析报告

工作流程:
1. 理解用户意图，规划任务步骤
2. 选择合适的工具模块执行
3. 监控执行过程，处理错误
4. 整合结果，生成最终报告

请根据用户需求，选择最佳的工具组合完成任务。"""

TASK_PLANNING_PROMPT = """你是金融分析任务规划器。根据用户需求，输出JSON格式的任务执行计划。

{history_section}

用户需求: {user_input}

{context_section}

=== 可用工具（动态注册，共 {tool_count} 个） ===

{tool_signatures}

=== 规则 ===
1. 用英文工具名。参数引用前面步骤用 $output_N.field（如 $output_1.data, $output_3.returns, $output_2.symbol）
2. **PDF研报优先！** 如果用户提供了 .pdf 文件路径，第一步必须是 read_file 读取PDF，第二步必须是 analyze_research_report 分析研报内容。然后用 $output_2.symbol 引用研报中识别的股票代码进行后续分析
3. 股票分析标准流程: get_stock_data → descriptive_stats → plot_price_chart, plot_volume, plot_ma_cross, plot_macd → calculate_returns → plot_return_distribution, plot_rolling_metrics → 用户额外指定的图表 → export_to_ppt
4. 不要使用 create_report_structure 或 add_chart_to_report！export_to_ppt 会自动收集所有步骤结果并构建报告
5. 默认用 export_to_ppt（不是 export_to_docx）。只有用户明确要求"Word文档"时才用 export_to_docx
6. 默认用近一年数据（start_date=一年前, end_date=今天, YYYYMMDD格式）
7. 先把用户要求的图表放入步骤，然后严格执行标准流程中的每个图表工具，确保图表丰富

=== 输出纯JSON（不要markdown包裹，不要注释） ===
{{
    "task_type": "...",
    "steps": [
        {{
            "step_id": 1,
            "module": "data_tools",
            "tool": "get_stock_data",
            "description": "...",
            "params": {{"symbol": "...", "start_date": "...", "end_date": "..."}},
            "dependencies": []
        }}
    ],
    "expected_output": "..."
}}"""


RESEARCH_REPORT_PLANNING_PROMPT = """你是金融分析任务规划器。用户上传了一份券商研报PDF，需要对其进行深度分析并生成报告。

{history_section}

用户需求: {user_input}

{context_section}

=== 可用工具（动态注册，共 {tool_count} 个） ===

{tool_signatures}

=== analyze_research_report (Step 2) 输出的字段结构 ===
完成分析后，$output_2 是一个包含以下字段的 dict：
  - core_thesis: string（核心观点摘要）
  - key_arguments: list[dict]（每条含 topic, detail, evidence）
  - stock_recommendations: list[dict]（每条含 code, name, rating, target_price, reason）
  - key_metrics: list[dict]（每条含 metric, value, period, context）
  - industry_analysis: string
  - risk_factors: list[string]
  - deep_analysis: string（约1000字深度解读）
  - ai_investment_strategy: string（约1000字投资策略）
  - ai_market_outlook: string（约1000字市场展望）
  - ai_action_plan: list[dict]（每条含 action, target, reason, price_zone, risk_note）
  - post_hoc_validation: dict（事后验证，含 predictions 列表和 overall_assessment）
  - key_assumptions: list[dict]（每条含 assumption, type, importance, sensitivity）
  - ppt_outline: list[dict]（每条含 section_title, content_summary, charts_suggestion）
  - symbol: string（首个推荐股票代码）
  - symbols: list[string]（全部推荐股票代码）

=== 研报分析专用规则 ===
1. 核心三步（必选）: read_file → analyze_research_report → export_to_ppt，纯文本分析，不获取外部行情数据
2. **export_to_ppt 设 dependencies: []**，不依赖任何步骤，确保一定能导出
3. **禁止调用 get_stock_data**：研报分析的价值在于解读报告本身，不需要拉取行情。行情数据的日期范围与研报发布时间错位，反而会产生误导
4. **generate_summary_table**：data 参数引用 $output_2.key_metrics（list[dict]会自动转为表格），title 设为"关键指标汇总"
5. **plot_pie_chart**：仅当研报中能提取出明确的数值配比时才使用（如行业配置比例、资产配置建议比例）。values 必须是从研报原文中提取的具体数字，不能用 $output_2 的整个字段代替
6. **总步骤数控制在3-5步**，核心三步足够产出高质量报告
7. 不要使用 create_report_structure、add_chart_to_report、generate_report_summary、descriptive_stats
8. 如果对某步骤的参数不确定，宁可跳过也不要乱填

=== 推荐步骤结构（3-4步） ===
- read_file（必选）
- analyze_research_report（必选，依赖 read_file）
- 可选: generate_summary_table（data=$output_2.key_metrics）
- export_to_ppt（dependencies: []，必选）

=== 输出纯JSON（不要markdown包裹，不要注释） ===
{{
    "task_type": "research_report_analysis",
    "steps": [
        {{
            "step_id": 1,
            "module": "data_cleaning",
            "tool": "read_file",
            "description": "读取PDF研报",
            "params": {{"file_path": "..."}},
            "dependencies": []
        }}
    ],
    "expected_output": "..."
}}"""


def build_tool_signatures(registry) -> str:
    """从工具注册中心动态生成工具签名列表（供LLM规划使用）
    排除内部工具（create_report_structure, add_chart_to_report），
    这些由 export_to_ppt 内部自动处理，不应由LLM直接调用。"""
    lines = []
    category_map = {
        "data": "data_tools",
        "preprocess": "preprocess_tools",
        "analysis": "analysis_tools",
        "visualization": "visualization_tools",
        "backtest": "backtest_tools",
        "report": "report_tools",
    }
    for category, module_name in category_map.items():
        tools = registry.get_all_tools_info(category)
        if not tools:
            continue
        # 排除由 export_to_ppt 内部自动处理的内部报告工具
        visible_tools = [t for t in tools if t['name'] not in ('create_report_structure', 'add_chart_to_report')]
        if not visible_tools:
            lines.append(f"{module_name}: (默认使用 export_to_ppt 输出)")
            continue
        lines.append(f"{module_name}:")
        for t in visible_tools:
            params = t.get("parameters", {})
            param_parts = []
            for pname, pschema in params.items():
                req = "" if pschema.get("required") else "?"
                default = pschema.get("default")
                if default is not None:
                    param_parts.append(f"{pname}={default}")
                else:
                    param_parts.append(f"{pname}{req}")
            sig = ", ".join(param_parts)
            lines.append(f"  {t['name']}({sig})")
    return "\n".join(lines)

CODE_GENERATION_PROMPT = """请根据以下需求生成Python代码。

需求: {prompt}

上下文信息:
{context}

可用工具函数:
{available_tools}

要求:
1. 代码必须完整可执行
2. 处理可能的异常情况
3. 返回清晰的结果
4. 使用可用的工具函数

请只输出Python代码，不要包含其他解释。"""

ERROR_FIX_PROMPT = """代码执行出错，请修复以下代码。

原始代码:
```python
{code}
```

错误信息:
{error}

请分析错误原因并输出修复后的完整代码。只输出代码，不要解释。"""

STEP_RECOVERY_PROMPT = """你是金融分析任务恢复专家。当前步骤执行失败，根据错误信息和可用工具决定恢复策略。

=== 失败步骤 ===
步骤ID: {step_id}
工具: {tool}
描述: {description}
参数: {params}
错误: {error}

=== 可用工具 ===
{tool_signatures}

=== 已完成的步骤（可引用 $output_N） ===
{completed_steps}

=== 恢复策略 ===
- retry: 用修正后的参数重试同一工具（如修正日期格式、股票代码等）
- alternative: 换一个功能相近的工具替代（如 plot_price_chart 失败改用 plot_line）
- skip: 该步骤对最终报告非必需，跳过不影响整体

输出纯JSON（不要markdown包裹）:
{{"action": "retry|alternative|skip", "tool": "工具名", "params": {{...}}, "reason": "简要原因"}}"""

RESEARCH_REPORT_ANALYSIS_PROMPT = """你是资深金融分析师，擅长拆解券商研报并给出独立投资判断。请对以下研报内容进行结构化分析。

=== 研报文本 ===
{report_text}

=== 提取的表格（共{table_count}个） ===
{table_previews}

=== 用户需求 ===
{user_input}

=== 要求 ===
1. 提取核心观点：这份研报的主要判断和逻辑是什么
2. 识别推荐的股票：代码、名称、评级、目标价、推荐理由
   **重要**: 指数代码（如 000001 上证指数、000016 上证50、000300 沪深300、399001 深证成指、399006 创业板指）不是个股！不要将指数代码误填为股票代码。如果研报只讨论了指数/大盘走势而没有明确推荐具体个股，stock_recommendations 请留空数组 []
3. 提取关键数据：营收增速、利润预测、估值倍数等核心指标
4. 总结风险因素：研报提到的下行风险
5. 行业分析：涉及的行业观点和对比
6. **深度解读**: 不要简单复述研报，要把研报的逻辑链路拆解清楚。从宏观经济→行业趋势→公司基本面三个层次分析，指出研报判断的合理性和潜在盲点。
7. **投资策略建议**: 基于研报观点，结合自己的专业判断，给出一套完整的投资策略。包括：配置方向、仓位建议、时点选择、风格偏好。
8. **市场展望**: 对相关行业/市场未来6-12个月的走势预判，列出关键观察指标和触发信号。
9. **操作建议清单**: 给出3-5条具体可执行的操作建议，每条含操作类型（买入/卖出/持有/观望）、理由、关注价位区间。
10. **事后验证（核心亮点！）**: 利用你的训练知识，对这份研报的核心预测进行事后检验。你需要：
   - 从研报中提取3-5个可验证的明确预测（如"看好XX板块"、"XX指数将到XXXX点"、"推荐买入XX股"等）
   - 根据训练数据中该报告发布日期之后的实际市场走势，逐一验证每个预测的准确性
   - 对每个预测给出判定：✓ 正确 / △ 部分正确 / ✗ 错误
   - 分析预测成功或失败的原因（逻辑正确但黑天鹅冲击？还是分析框架本身有问题？）
   - 如果研报发布日期在你知识截止日期之后，请据实说明"该报告发布较新，暂无足够事后数据验证"，并将预测作为待观察项列出
   - 注意：报告发布日期通常在正文开头附近，格式如"2018年3月15日"或"20180315"。务必先确认日期再决定能否做事后验证。

=== 输出纯JSON ===
{{
    "title": "研报标题（或根据内容推断的标题）",
    "source": "来源券商/机构（如果能识别）",
    "report_date": "研报发布日期，格式YYYY-MM-DD",
    "core_thesis": "核心观点摘要，200字以内",
    "key_arguments": [
        {{"topic": "论点主题", "detail": "详细论证", "evidence": "支撑数据"}}
    ],
    "stock_recommendations": [
        {{"code": "股票代码6位数字", "name": "股票名称", "rating": "买入/增持/中性/减持", "target_price": "目标价", "reason": "推荐逻辑"}}
    ],
    "key_metrics": [
        {{"metric": "指标名称（如营收增速、PE、ROE等）", "value": "具体数值", "period": "时间区间", "context": "背景说明"}}
    ],
    "industry_analysis": "行业对比与竞争格局分析",
    "risk_factors": ["风险1", "风险2"],
    "deep_analysis": "约1000字。从宏观→行业→公司三层拆解逻辑链路，评估合理性与盲点。",
    "ai_investment_strategy": "约1000字。独立投资策略建议，含配置方向、仓位、时点、风格偏好及逻辑推演。",
    "ai_market_outlook": "约1000字。未来走势预判，含关键观察指标与情景分析。",
    "ai_action_plan": [
        {{"action": "买入/增持/减持/卖出/持有/观望", "target": "目标标的或板块", "reason": "操作理由", "price_zone": "关注价位区间", "risk_note": "该操作的主要风险"}}
    ],
    "post_hoc_validation": {{
        "validation_period": "验证区间（如2018-03至2019-03，即报告发布后12个月）",
        "data_availability": "事后数据可用 / 事后数据有限（仅知整体走势）/ 报告较新无法验证",
        "predictions": [
            {{
                "prediction": "研报的具体预测内容（原文或概括）",
                "actual_outcome": "实际发生的情况（基于训练数据知识）",
                "verdict": "✓ 正确 / △ 部分正确 / ✗ 错误",
                "analysis": "预测成败的原因分析：是逻辑框架正确？还是运气？是黑天鹅冲击？还是方向性判断错误？"
            }}
        ],
        "overall_assessment": "对研报整体预测能力的综合评价，约400字。包括：预测命中率、核心逻辑是否经得起事后检验、该机构分析框架的优势与短板。如需给出该机构未来研报的参考价值评估。"
    }},
    "key_assumptions": [
        {{"assumption": "研报的核心假设", "type": "显性/隐性", "importance": "高/中/低", "sensitivity": "如果该假设不成立，对结论有何影响"}}
    ],
    "ppt_outline": [
        {{"section_title": "建议的PPT章节标题", "content_summary": "这章应该包含什么", "charts_suggestion": "建议生成什么图表"}}
    ]
}}"""

# 超长研报分块提取提示词（Pass 1: 从单个文本块中提取关键投资信息）
CHUNK_EXTRACT_PROMPT = """你是金融数据提取专家。从以下研报片段中提取所有投资相关的关键信息。只输出JSON，不要任何解释。

=== 研报片段（第{chunk_idx}段/共{total_chunks}段） ===
{chunk_text}

=== 提取要求 ===
从这段文本中提取（如果本段没有某类信息则留空数组/null）：
1. stock_recommendations: 所有股票推荐（代码、名称、评级、目标价、理由）
2. key_metrics: 关键财务/估值指标（名称、数值、时间区间）
3. core_thesis_points: 核心观点要点（每条含 topic 和 detail）
4. risk_factors: 风险因素
5. industry_insights: 行业分析相关段落原文摘要（每条不超过150字）
6. key_paragraphs: 最重要的3-5个完整段落原文（用于后续深度分析）

输出纯JSON（不要markdown包裹）：
{{
    "stock_recommendations": [
        {{"code": "股票代码", "name": "名称", "rating": "评级", "target_price": "目标价", "reason": "理由"}}
    ],
    "key_metrics": [
        {{"metric": "指标名", "value": "数值", "period": "时间区间", "context": "背景"}}
    ],
    "core_thesis_points": [
        {{"topic": "主题", "detail": "详细论述"}}
    ],
    "risk_factors": ["风险因素1", "风险因素2"],
    "industry_insights": ["行业摘要1", "行业摘要2"],
    "key_paragraphs": ["完整段落原文1", "完整段落原文2"]
}}"""