"""
任务编排器模块 - 智能体的核心大脑
功能: 任务规划、工具调度、结果整合、工作流管理
"""
import json
import os
import re
import time
import threading
import traceback
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, as_completed

from .llm_client import LLMClient
from .data_cleaning import DataCleaningModule, CleaningResult
from .code_interpreter import CodeInterpreterModule, ExecutionResult
from .logging_utils import setup_logger, log_event
from .config import get_ppt_output_dir, build_tool_signatures, STEP_RECOVERY_PROMPT, RESEARCH_REPORT_ANALYSIS_PROMPT, CHUNK_EXTRACT_PROMPT, RESEARCH_REPORT_PLANNING_PROMPT
from finance_report_tools import tool_registry, ToolExecutor


def _fuzzy_dict_key(target: str, keys: List[str]) -> Optional[str]:
    """LLM生成的字段名可能与实际key不完全一致，尝试模糊匹配。返回匹配到的key或None。"""
    if not keys:
        return None
    # 1) 完全匹配（调用方已检查，此处冗余但安全）
    if target in keys:
        return target
    # 2) 大小写不敏感
    target_lower = target.lower().strip()
    for k in keys:
        if k.lower() == target_lower:
            return k
    # 3) target 是 key 的子串 或 key 是 target 的子串
    for k in keys:
        kl = k.lower()
        if target_lower in kl or kl in target_lower:
            return k
    # 4) 单词级匹配（sectors ≈ sector）
    target_words = set(target_lower.split('_'))
    for k in keys:
        key_words = set(k.lower().split('_'))
        if target_words & key_words:
            return k
    # 5) 序列相似度匹配（LLM 可能生成完全不相关的字段名）
    try:
        import difflib
        best = max(keys, key=lambda k: difflib.SequenceMatcher(None, target_lower, k.lower()).ratio())
        if difflib.SequenceMatcher(None, target_lower, best.lower()).ratio() >= 0.25:
            return best
    except Exception:
        pass
    return None


def _retry_http_call(fn, *args, max_retries=3, **kwargs):
    """带重试的 HTTP 数据调用，应对 tushare/东方财富/新浪等数据源连接不稳定"""
    _retryable_types = ()
    try:
        from urllib3.exceptions import HTTPError as _U3H, ProtocolError as _U3P
        _retryable_types = (_U3H, _U3P)
    except ImportError:
        pass
    try:
        from requests.exceptions import RequestException as _ReqExc
        _retryable_types = _retryable_types + (_ReqExc,)
    except ImportError:
        pass
    _retryable_types = _retryable_types + (ConnectionError, TimeoutError)

    last_err = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            msg = str(e)
            is_retryable = (
                isinstance(e, _retryable_types)
                or any(kw in msg for kw in ('Connection', 'RemoteDisconnected', 'Remote end closed',
                                              'Timeout', 'timed out', 'ProtocolError', 'ProxyError'))
            )
            if is_retryable:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"  [RETRY] 连接错误，{wait}s后重试({attempt+2}/{max_retries}): {msg[:80]}")
                    time.sleep(wait)
                    continue
            raise
    raise last_err


def _normalize_symbol(symbol) -> str:
    """将 symbol 安全转为纯字符串，处理 LLM 可能返回 dict/list 的情况。"""
    if isinstance(symbol, str):
        return symbol.strip()
    if isinstance(symbol, dict):
        for key in ("code", "symbol", "stock_code", "ts_code"):
            v = symbol.get(key, "")
            if isinstance(v, str) and v.strip():
                return v.strip()
        for v in symbol.values():
            if isinstance(v, str) and v.strip().isdigit() and len(v.strip()) == 6:
                return v.strip()
        return ""
    if isinstance(symbol, (list, tuple)) and len(symbol) > 0:
        return _normalize_symbol(symbol[0])
    return str(symbol).strip() if symbol else ""


# 已知的A股指数代码（6位数字格式，易被LLM误识别为个股）
_INDEX_CODE_BLACKLIST = {
    "000001",  # 上证指数
    "000002",  # 上证A股指数
    "000003",  # 上证B股指数
    "000010",  # 上证180
    "000016",  # 上证50
    "000300",  # 沪深300
    "000688",  # 科创50
    "000852",  # 中证1000
    "000905",  # 中证500
    "000906",  # 中证800
    "399001",  # 深证成指
    "399005",  # 中小100
    "399006",  # 创业板指
    "399300",  # 沪深300(深)
    "399905",  # 中证500(深)
    "399852",  # 中证1000(深)
}


def _is_index_code(code: str) -> bool:
    """判断一个6位代码是否为指数代码而非个股代码"""
    if not code or not code.strip().isdigit():
        return False
    return code.strip() in _INDEX_CODE_BLACKLIST


class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    RETRYING = "retrying"


@dataclass
class TaskStep:
    """任务步骤"""
    step_id: int
    module: str
    tool: str
    description: str
    params: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[int] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str = ""
    execution_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "module": self.module,
            "tool": self.tool,
            "description": self.description,
            "params": self.params,
            "dependencies": self.dependencies,
            "status": self.status.value,
            "error": self.error,
            "execution_time": self.execution_time
        }


@dataclass
class WorkflowResult:
    """工作流执行结果"""
    success: bool
    task_id: str
    steps: List[TaskStep]
    final_output: Any = None
    total_time: float = 0.0
    error: str = ""

    def get_step_results(self) -> Dict[int, Any]:
        """获取所有步骤的结果"""
        return {step.step_id: step.result for step in self.steps if step.result is not None}


class TaskOrchestrator:
    """任务编排器 - 管理和执行任务流程"""

    def __init__(
        self,
        llm_client: LLMClient = None,
        data_cleaning: DataCleaningModule = None,
        code_interpreter: CodeInterpreterModule = None,
        tool_executor: ToolExecutor = None
    ):
        self.llm_client = llm_client
        self.data_cleaning = data_cleaning or DataCleaningModule()
        self.code_interpreter = code_interpreter
        self.tool_executor = tool_executor or ToolExecutor(tool_registry)

        # 执行上下文
        self.context: Dict[str, Any] = {}
        self._context_lock = threading.Lock()  # 保护 context 并发写入
        self._max_context_keys = 50  # 限制上下文最大条目数，防止内存泄漏
        self.execution_history: List[Dict] = []
        self._max_history = 10  # 限制历史记录最大条数

        # 日志
        self.logger = setup_logger()

        # 回调函数
        self.on_step_start: Optional[Callable[[TaskStep], None]] = None
        self.on_step_end: Optional[Callable[[TaskStep], None]] = None
        self.on_workflow_complete: Optional[Callable[[WorkflowResult], None]] = None

    @staticmethod
    def _remap_output_refs(params: dict, id_map: dict) -> dict:
        """将参数中的 $output_N 引用重新映射为新的步骤 ID"""
        if not params:
            return params
        result = {}
        for k, v in params.items():
            if isinstance(v, str) and v.startswith('$'):
                # Match $output_N.field or $output_N patterns
                m = re.match(r'^\$output_(\d+)(?:\.(.+))?$', v)
                if m:
                    old_id = int(m.group(1))
                    field_path = m.group(2)
                    if old_id in id_map:
                        new_ref = f"$output_{id_map[old_id]}"
                        if field_path:
                            new_ref += f".{field_path}"
                        result[k] = new_ref
                    else:
                        result[k] = v
                else:
                    result[k] = v
            elif isinstance(v, dict):
                # Don't remap nested structures (report_structure etc.), they're passed as-is
                result[k] = v
            else:
                result[k] = v
        return result

    @staticmethod
    def _normalize_llm_params(params: dict, tool: str) -> dict:
        """标准化 LLM 生成的参数，修复常见格式问题"""
        if not params:
            return params
        p = params.copy()
        # 修复 symbol: "600519.SH" → "600519"
        if "symbol" in p and isinstance(p["symbol"], str):
            sym = p["symbol"].strip()
            if "." in sym:
                sym = sym.split(".")[0]
            p["symbol"] = sym
        # 修复 chart_type: "candlestick" → "candle"
        if "chart_type" in p and isinstance(p["chart_type"], str):
            if p["chart_type"].lower() == "candlestick":
                p["chart_type"] = "candle"
        # 修复日期格式: "2023-01-01" → "20230101"
        for date_key in ("start_date", "end_date"):
            if date_key in p and isinstance(p[date_key], str):
                p[date_key] = p[date_key].replace("-", "")
        return p

    def _summarize_context_for_llm(self, stock_code: str = "") -> str:
        """生成当前上下文的摘要，供 LLM 在后续对话中参考
        ref 使用 $output_N.field 格式，与工具参数引用保持一致
        """
        import pandas as pd
        import re as _re
        seen_nums = set()
        parts = []
        for key, val in self.context.items():
            if key.startswith("_") or not isinstance(val, dict):
                continue
            # 只处理 output_N 格式（去重，避免 step_N_result 重复）
            m = _re.match(r'^output_(\d+)$', key)
            if not m:
                continue
            output_num = m.group(1)
            if output_num in seen_nums:
                continue
            seen_nums.add(output_num)

            inner = val.get("result", val) if "result" in val else val
            data = inner.get("data") if isinstance(inner, dict) else None
            symbol = inner.get("symbol", "") if isinstance(inner, dict) else ""
            src = inner.get("source", "") if isinstance(inner, dict) else ""
            date_range = inner.get("date_range", ("", "")) if isinstance(inner, dict) else ("", "")
            has_img = bool(inner.get("image_base64", "")) if isinstance(inner, dict) else False

            if isinstance(data, pd.DataFrame) and not data.empty:
                if "close" in data.columns and "high" in data.columns:
                    parts.append(f"$output_{output_num}.data = 股价数据({symbol}, {src}, {data.shape[0]}行, "
                               f"日期={date_range[0]}~{date_range[1] if isinstance(date_range, tuple) else ''})")
                elif "return" in data.columns:
                    parts.append(f"$output_{output_num}.data = 收益率数据({data.shape[0]}条)")
                    if inner.get("returns") is not None:
                        try:
                            parts.append(f"$output_{output_num}.returns = 收益率序列({len(inner['returns'])}个值)")
                        except TypeError:
                            pass
                else:
                    parts.append(f"$output_{output_num}.data = DataFrame({data.shape[0]}x{data.shape[1]})")
            elif has_img:
                chart_type = inner.get("type", "chart") if isinstance(inner, dict) else "chart"
                chart_title = inner.get("title", key) if isinstance(inner, dict) else key
                parts.append(f"$output_{output_num} = 图表({chart_type}: {chart_title})")
            elif isinstance(inner, dict) and inner.get("statistics"):
                parts.append(f"$output_{output_num} = 统计结果")

        if not parts:
            return "（空，无缓存数据）"
        return "\n".join(parts)

    def plan_task(self, user_input: str,
                  conversation_history: List[str] = None,
                  context_summary: str = "") -> List[TaskStep]:
        """规划任务步骤 — LLM 主导，规则引擎兜底"""
        rule_steps = self._rule_based_planning(user_input)

        if not self.llm_client:
            return rule_steps

        try:
            # 动态构建工具签名传给 LLM
            tool_signatures = build_tool_signatures(tool_registry)
            # 检测PDF研报输入，使用专用的精简规划提示词
            is_research_report = bool(re.search(r'\.pdf\b', user_input, re.IGNORECASE))
            planning_prompt = RESEARCH_REPORT_PLANNING_PROMPT if is_research_report else None
            plan = self.llm_client.generate_task_plan(
                user_input,
                conversation_history=conversation_history,
                context_summary=context_summary,
                tool_signatures=tool_signatures,
                planning_prompt=planning_prompt,
            )

            llm_steps = []
            for step_data in plan.get("steps", []):
                raw_params = step_data.get("params", {})
                tool_name = step_data.get("tool", "")
                raw_deps = step_data.get("dependencies", [])
                clean_deps = []
                for d in (raw_deps or []):
                    if isinstance(d, int):
                        clean_deps.append(d)
                    elif isinstance(d, str):
                        m = re.match(r'^\$?output_(\d+)$', d.strip())
                        if m:
                            clean_deps.append(int(m.group(1)))
                step = TaskStep(
                    step_id=step_data.get("step_id", len(llm_steps) + 1),
                    module=step_data.get("module", "unknown"),
                    tool=tool_name,
                    description=step_data.get("description", ""),
                    params=self._normalize_llm_params(raw_params, tool_name),
                    dependencies=clean_deps
                )
                llm_steps.append(step)

            if not llm_steps:
                return rule_steps

            # LLM plan is primary. Only fill missing params from rule engine (don't override).
            for llm_step in llm_steps:
                if not llm_step.params:
                    for rule_step in rule_steps:
                        if rule_step.tool == llm_step.tool and rule_step.params:
                            llm_step.params = rule_step.params.copy()
                            llm_step.dependencies = rule_step.dependencies
                            break

            # ---- Minimum safety nets (LLM plans autonomously otherwise) ----

            # 1) Strip internal tools that export_to_ppt handles internally
            llm_steps = [s for s in llm_steps
                         if s.tool not in ('create_report_structure', 'add_chart_to_report', 'create_report_section')]

            # 2) PDF analysis safety net: if user provided a .pdf, MUST include read_file + analyze_research_report
            has_pdf_input = bool(re.search(r'\.pdf\b', user_input, re.IGNORECASE))
            has_research_step = any(s.tool == 'analyze_research_report' for s in llm_steps)
            if has_pdf_input and not has_research_step:
                pdf_steps = [s for s in rule_steps if s.tool in ('read_file', 'analyze_research_report')]
                if not pdf_steps:
                    file_match = re.search(r'([A-Za-z]:[^\s"\'"]*\.pdf)', user_input)
                    pdf_path = file_match.group(1) if file_match else user_input
                    read_step = TaskStep(
                        step_id=0, module="data_cleaning", tool="read_file",
                        description="读取PDF研报文件",
                        params={"file_path": pdf_path}, dependencies=[])
                    analyze_step = TaskStep(
                        step_id=0, module="data_cleaning", tool="analyze_research_report",
                        description="LLM分析研报内容",
                        params={"user_input": user_input}, dependencies=[0])
                    pdf_steps = [read_step, analyze_step]
                # Normalize to temporary negative IDs to avoid collision with LLM step IDs
                temp_id_map = {}
                for i, s in enumerate(pdf_steps):
                    temp_id_map[s.step_id] = -(i + 1)
                for s in pdf_steps:
                    s.step_id = temp_id_map.get(s.step_id, s.step_id)
                    s.dependencies = [temp_id_map.get(d, d) for d in s.dependencies]
                llm_steps = pdf_steps + llm_steps
                print(f"[SAFETY] Added {len(pdf_steps)} research analysis steps for PDF input")

            # 3) Ensure data fetch exists
            has_data_fetch = any(s.tool in ('get_stock_data', 'read_file', 'generate_and_execute')
                                 for s in llm_steps)
            if not has_data_fetch:
                for rs in rule_steps:
                    if rs.tool in ('get_stock_data', 'read_file'):
                        llm_steps.insert(0, rs)
                        break

            # 4) Ensure report output exists（多轮会话追加图表后也必须生成PPT）
            has_report = any(s.tool in ('export_to_ppt', 'export_to_docx') for s in llm_steps)
            if not has_report:
                found_in_rules = False
                for rs in rule_steps:
                    if rs.tool in ('export_to_ppt', 'export_to_docx'):
                        rs.dependencies = [llm_steps[-1].step_id] if llm_steps else []
                        llm_steps.append(rs)
                        found_in_rules = True
                        break
                if not found_in_rules:
                    # 规则引擎也没有 PPT 步骤时，直接构造一个（覆盖多轮追加场景）
                    ppt_step = TaskStep(
                        step_id=0, module="report", tool="export_to_ppt",
                        description="生成金融分析PPT报告",
                        params={"report_structure": {}, "output_path": ""},
                        dependencies=[llm_steps[-1].step_id] if llm_steps else []
                    )
                    llm_steps.append(ppt_step)

            # 5) Renumber steps and remap references
            id_map = {}
            for i, s in enumerate(llm_steps):
                id_map[s.step_id] = i + 1

            for i, s in enumerate(llm_steps):
                s.step_id = i + 1
                new_deps = []
                for dep in s.dependencies:
                    if dep in id_map:
                        new_deps.append(id_map[dep])
                    else:
                        new_deps.append(i)
                s.dependencies = list(dict.fromkeys(new_deps))
                s.params = self._remap_output_refs(s.params, id_map)

            # 6) Fix export step dependencies: depends on ALL preceding steps
            for s in llm_steps:
                if s.tool in ('export_to_ppt', 'export_to_docx'):
                    s.dependencies = list(range(1, s.step_id))
                    break

            return llm_steps

        except Exception as e:
            print(f"[WARN] LLM task planning failed, using rule-based fallback: {e}")
            return rule_steps

    # 知名A股名称→代码映射表
    STOCK_NAME_MAP = {
        # 白酒
        "茅台": "600519", "贵州茅台": "600519", "五粮液": "000858", "泸州老窖": "000568",
        "洋河": "002304", "洋河股份": "002304", "山西汾酒": "600809", "古井贡酒": "000596",
        # 金融
        "平安": "601318", "中国平安": "601318", "招商银行": "600036", "工商银行": "601398",
        "建设银行": "601939", "兴业银行": "601166", "中信证券": "600030",
        "中国人寿": "601628", "中国太保": "601601",
        # 科技
        "腾讯": "00700", "阿里巴巴": "09988", "百度": "09888", "京东": "09618",
        "网易": "09999", "小米": "01810", "美团": "03690", "快手": "01024",
        "宁德时代": "300750", "比亚迪": "002594", "海康威视": "002415",
        "中芯国际": "688981", "科大讯飞": "002230", "北方华创": "002371",
        # 医药
        "恒瑞医药": "600276", "药明康德": "603259", "迈瑞医疗": "300760",
        "片仔癀": "600436", "长春高新": "000661", "爱尔眼科": "300015",
        # 消费
        "格力电器": "000651", "美的集团": "000333", "海尔智家": "600690",
        "伊利股份": "600887", "海天味业": "603288", "金龙鱼": "300999",
        "中国中免": "601888", "牧原股份": "002714",
        # 新能源
        "隆基绿能": "601012", "阳光电源": "300274", "通威股份": "600438",
        "赣锋锂业": "002460", "天齐锂业": "002466", "亿纬锂能": "300014",
        # 地产/基建
        "万科": "000002", "万科A": "000002", "保利发展": "600048",
        "中国建筑": "601668", "海螺水泥": "600585",
        # 汽车
        "上汽集团": "600104", "长城汽车": "601633", "吉利汽车": "00175",
        # 其他蓝筹
        "中国石油": "601857", "中国石化": "600028", "中国神华": "601088",
        "长江电力": "600900", "中国中车": "601766", "中兴通讯": "000063",
        "京东方": "000725", "京东方A": "000725", "立讯精密": "002475",
        "顺丰控股": "002352", "中远海控": "601919",
        # 指数
        "沪深300": "000300", "上证指数": "000001", "上证50": "000016",
        "中证500": "000905", "创业板指": "399006", "科创50": "000688",
    }

    @staticmethod
    def _resolve_stock_code(user_input: str) -> str:
        """从用户输入中解析股票代码，支持名称模糊匹配"""
        # 策略1: 直接提取6位数字代码
        stock_match = re.search(r'\b(\d{6})\b', user_input)
        if stock_match:
            code = stock_match.group(1)
            print(f"[RESOLVE] 从输入中提取到数字代码: {code}")
            return code

        # 策略2: 精确匹配名称映射表
        for name, code in TaskOrchestrator.STOCK_NAME_MAP.items():
            if name in user_input:
                print(f"[RESOLVE] 名称匹配: '{name}' -> {code}")
                return code

        # 策略3: 模糊匹配（用较短的名称关键词匹配）
        fuzzy_keywords = {
            "茅台": "600519", "五粮液": "000858", "平安": "601318",
            "比亚迪": "002594", "万科": "000002", "格力": "000651",
            "美的": "000333", "伊利": "600887", "宁德": "300750",
            "隆基": "601012", "恒瑞": "600276", "药明": "603259",
        }
        for kw, code in fuzzy_keywords.items():
            if kw in user_input:
                print(f"[RESOLVE] 模糊匹配: '{kw}' -> {code}")
                return code

        print(f"[RESOLVE] 无法从输入中解析股票代码，使用默认值 000001")
        return "000001"

    def _rule_based_planning(self, user_input: str) -> List[TaskStep]:
        """基于规则的任务规划"""
        user_input_lower = user_input.lower()
        steps = []

        # 检测文件处理需求
        file_ext_match = re.search(r'\.(pdf|csv|xlsx|xls|txt)\b', user_input, re.IGNORECASE)
        read_file_id = None  # 供后面的步骤引用
        if file_ext_match:
            file_path = self._extract_file_path(user_input)
            if file_path:
                file_ext = file_ext_match.group(1).lower()
                read_file_id = len(steps) + 1
                steps.append(TaskStep(
                    step_id=read_file_id,
                    module="data_cleaning",
                    tool="read_file",
                    description=f"读取并清理数据文件: {os.path.basename(file_path)}",
                    params={"file_path": file_path}
                ))
                if file_ext in ('csv', 'xlsx', 'xls'):
                    steps.append(TaskStep(
                        step_id=len(steps) + 1,
                        module="analysis",
                        tool="descriptive_stats",
                        description="对提取的数据进行统计分析",
                        params={"data": f"$output_{read_file_id}.data"},
                        dependencies=[read_file_id]
                    ))
                    steps.append(TaskStep(
                        step_id=len(steps) + 1,
                        module="visualization",
                        tool="plot_price_chart",
                        description="生成数据可视化图表",
                        params={"data": f"$output_{read_file_id}.data", "title": f"{os.path.basename(file_path)} 数据可视化"},
                        dependencies=[read_file_id]
                    ))
                else:
                    steps.append(TaskStep(
                        step_id=len(steps) + 1,
                        module="data_cleaning",
                        tool="analyze_research_report",
                        description="LLM分析研报内容：提取核心观点、推荐标的、关键数据、风险因素",
                        params={"user_input": user_input},
                        dependencies=[read_file_id]
                    ))

        # 检测股票分析需求 - 使用具体工具而不是代码解释器
        stock_keywords = ['股票', '个股', '走势', '行情', '股价', 'stock', 'analyze',
                          '茅台', '平安', '银行', '证券',
                          '比亚迪', '五粮液', '格力', '美的', '伊利', '万科', '宁德', '隆基', '恒瑞',
                          '泸州老窖', '洋河', '海天', '牧原', '长江电力', '中兴', '立讯',
                          '中国石油', '中国石化', '中国神华', '中国建筑', '中国中车', '中国中免',
                          '招商银行', '兴业银行', '中信证券', '中国人寿', '中国太保',
                          '药明康德', '迈瑞医疗', '片仔癀', '长春高新', '爱尔眼科',
                          '阳光电源', '通威股份', '赣锋锂业', '天齐锂业', '亿纬锂能',
                          '保利发展', '海螺水泥', '长城汽车', '顺丰控股', '中远海控',
                          '海康威视', '科大讯飞', '北方华创', '京东方', '中芯国际']
        is_stock_analysis = any(kw in user_input_lower for kw in stock_keywords)

        if is_stock_analysis:
            stock_code = self._resolve_stock_code(user_input)

            # 确定时间范围
            if '一年' in user_input or '1年' in user_input:
                days = 365
            elif '三年' in user_input or '3年' in user_input:
                days = 365 * 3
            elif '五年' in user_input or '5年' in user_input:
                days = 365 * 5
            else:
                days = 365

            from datetime import datetime, timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)

            # 获取股票数据
            data_step_id = len(steps) + 1
            steps.append(TaskStep(
                step_id=data_step_id,
                module="data_tools",
                tool="get_stock_data",
                description=f"获取股票 {stock_code} 历史数据",
                params={
                    "symbol": stock_code,
                    "start_date": start_date.strftime('%Y%m%d'),
                    "end_date": end_date.strftime('%Y%m%d'),
                    "fields": ["open", "high", "low", "close", "volume"],
                    "adjust": "qfq"
                }
            ))

            # 描述性统计
            steps.append(TaskStep(
                step_id=len(steps) + 1,
                module="analysis_tools",
                tool="descriptive_stats",
                description="统计分析",
                params={"data": f"$output_{data_step_id}.data", "columns": ["close", "volume"]},
                dependencies=[data_step_id]
            ))

            # 基础图表：价格走势 + 量价分析 + 均线分析（始终生成）
            for chart_tool, chart_desc in [
                ("plot_price_chart", "价格走势图"),
                ("plot_volume", "量价分析图"),
                ("plot_ma_cross", "均线分析图"),
                ("plot_macd", "MACD指标图"),
            ]:
                steps.append(TaskStep(
                    step_id=len(steps) + 1, module="visualization_tools", tool=chart_tool,
                    description=f"绘制 {stock_code} {chart_desc}",
                    params={"data": f"$output_{data_step_id}.data", "title": f"{stock_code} {chart_desc}"},
                    dependencies=[data_step_id]
                ))

            # 用户指定的额外图表（基于关键词匹配，去重）
            keyword_charts = self._select_charts_for_user_input(user_input, step_deps=[data_step_id])
            already_added = {'plot_price_chart', 'plot_volume', 'plot_ma_cross', 'plot_macd'}
            for cs in keyword_charts:
                if cs.tool not in already_added and cs.tool not in {'plot_return_distribution', 'plot_rolling_metrics', 'plot_box'}:
                    cs.step_id = len(steps) + 1
                    steps.append(cs)
                    already_added.add(cs.tool)

            # 计算收益率（后续图表依赖此步骤）
            returns_step_id = len(steps) + 1
            steps.append(TaskStep(
                step_id=returns_step_id, module="preprocess_tools",
                tool="calculate_returns", description="计算日收益率",
                params={"data": f"$output_{data_step_id}.data", "price_col": "close", "method": "log"},
                dependencies=[data_step_id]
            ))

            # 收益相关图表（始终生成收益率分布 + 滚动指标）
            steps.append(TaskStep(
                step_id=len(steps) + 1, module="visualization_tools",
                tool="plot_return_distribution",
                description="绘制收益率分布图",
                params={"returns": f"$output_{returns_step_id}.returns",
                        "title": f"{stock_code} 收益率分布"},
                dependencies=[returns_step_id]
            ))
            steps.append(TaskStep(
                step_id=len(steps) + 1, module="visualization_tools",
                tool="plot_rolling_metrics",
                description="绘制滚动指标图（收益率/波动率/夏普比率）",
                params={"returns": f"$output_{returns_step_id}.returns",
                        "title": f"{stock_code} 滚动指标", "window": 63,
                        "metrics": ["mean", "volatility", "sharpe"]},
                dependencies=[returns_step_id]
            ))
            for cs in self._select_charts_for_user_input(user_input, step_deps=[returns_step_id]):
                if cs.tool in ('plot_box', 'plot_waterfall'):
                    cs.step_id = len(steps) + 1
                    steps.append(cs)

            # 最后一步: 生成 PPT 报告
            all_dep_ids = [s.step_id for s in steps]
            ppt_step_id = max(all_dep_ids) + 1
            steps.append(TaskStep(
                step_id=ppt_step_id,
                module="report",
                tool="export_to_ppt",
                description="生成金融分析PPT报告",
                params={
                    "report_structure": {
                        "title": f"金融分析报告 - {'分析' + stock_code if stock_code else '股票分析'}",
                        "sections": [
                            {
                                "id": "1", "title": "分析概述",
                                "content": f"股票代码: {stock_code}\n分析区间: {start_date.strftime('%Y-%m-%d')} 至 {end_date.strftime('%Y-%m-%d')}",
                                "subsections": []
                            },
                            {
                                "id": "2", "title": "分析详情",
                                "content": "",
                                "items": [
                                    f"步骤1: 获取股票 {stock_code} 历史数据",
                                    "步骤2: 统计分析",
                                    f"步骤3: 绘制 {stock_code} 价格走势图",
                                    "步骤4: 计算收益率",
                                ]
                            },
                            {"id": "3", "title": "最终结果", "content": ""},
                            {"id": "4", "title": "免责声明", "content": "本报告由金融分析报告智能体自动生成，仅供参考，不构成投资建议。"}
                        ]
                    },
                    "output_path": os.path.join(
                        get_ppt_output_dir(),
                        f"金融分析报告_{stock_code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pptx"
                    )
                },
                dependencies=all_dep_ids
            ))

        # 检测通用数据分析需求（非股票专用）
        if not is_stock_analysis and any(kw in user_input_lower for kw in ['分析', '统计', '计算', '指标', 'analysis', 'calculate']):
            steps.append(TaskStep(
                step_id=len(steps) + 1,
                module="code_interpreter",
                tool="generate_and_execute",
                description="执行数据分析",
                params={"prompt": user_input},
                dependencies=[s.step_id for s in steps]
            ))

        # 检测可视化需求（独立于股票分析时）
        if not is_stock_analysis and any(kw in user_input_lower for kw in ['画图', '图表', '可视化', 'plot', 'chart', 'visualization']):
            steps.append(TaskStep(
                step_id=len(steps) + 1,
                module="code_interpreter",
                tool="generate_and_execute",
                description="生成可视化图表",
                params={"prompt": f"绘制图表: {user_input}"},
                dependencies=[s.step_id for s in steps]
            ))

        # 检测回测需求
        if any(kw in user_input_lower for kw in ['回测', '策略', 'backtest', 'strategy']):
            steps.append(TaskStep(
                step_id=len(steps) + 1,
                module="backtest_tools",
                tool="layered_backtest",
                description="执行策略回测",
                params={"user_input": user_input},
                dependencies=[s.step_id for s in steps]
            ))

        # 如果没有匹配到任何步骤，使用代码解释器作为默认
        if not steps:
            steps.append(TaskStep(
                step_id=1,
                module="code_interpreter",
                tool="generate_and_execute",
                description="执行用户请求",
                params={"prompt": user_input}
            ))

        # 重新编号所有步骤（避免文件分析+股票分析两套步骤的ID冲突）
        old_to_new = {}
        for i, s in enumerate(steps):
            old_to_new[s.step_id] = i + 1
            s.step_id = i + 1
        for s in steps:
            new_deps = []
            for dep in s.dependencies:
                new_deps.append(old_to_new.get(dep, dep))
            s.dependencies = new_deps

        return steps

    def _select_charts_for_user_input(self, user_input: str, step_deps: List[int]) -> List[TaskStep]:
        """根据用户输入智能选择要生成的图表类型"""
        user_lower = user_input.lower()
        chart_steps = []
        step_id_start = 100  # 使用高编号避免与核心步骤冲突

        # 技术指标类图表（关键词匹配）
        if any(kw in user_lower for kw in ['macd', 'dif', 'dea']):
            chart_steps.append(TaskStep(step_id=step_id_start+1, module="visualization_tools", tool="plot_macd",
                description="生成MACD指标图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['rsi', '相对强弱', '超买', '超卖']):
            chart_steps.append(TaskStep(step_id=step_id_start+2, module="visualization_tools", tool="plot_rsi",
                description="生成RSI相对强弱指标图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['布林', 'bollinger', 'boll', '通道']):
            chart_steps.append(TaskStep(step_id=step_id_start+3, module="visualization_tools", tool="plot_bollinger",
                description="生成布林带图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['kdj', '随机指标']):
            chart_steps.append(TaskStep(step_id=step_id_start+4, module="visualization_tools", tool="plot_kdj",
                description="生成KDJ随机指标图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['均线', '金叉', '死叉', 'ma交叉', '移动平均']):
            chart_steps.append(TaskStep(step_id=step_id_start+5, module="visualization_tools", tool="plot_ma_cross",
                description="生成均线分析图（含金叉死叉标注）", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['成交量', '量价', '放量', '缩量']):
            chart_steps.append(TaskStep(step_id=step_id_start+6, module="visualization_tools", tool="plot_volume",
                description="生成量价分析图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['信号', '买卖', '交易点', '买入', '卖出']):
            chart_steps.append(TaskStep(step_id=step_id_start+7, module="visualization_tools", tool="plot_trading_signals",
                description="生成交易信号标注图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['资金流', '主力', '净流入', '净流出']):
            chart_steps.append(TaskStep(step_id=step_id_start+8, module="visualization_tools", tool="plot_money_flow",
                description="生成资金流向图", params={"data": "$output_1.data"}, dependencies=step_deps))

        # 收益/风险分析类
        if any(kw in user_lower for kw in ['回撤', 'drawdown', '最大回撤']):
            chart_steps.append(TaskStep(step_id=step_id_start+11, module="visualization_tools", tool="plot_drawdown",
                description="生成回撤分析图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['分布', '正态', 'qq', '直方图']):
            chart_steps.append(TaskStep(step_id=step_id_start+12, module="visualization_tools", tool="plot_return_distribution",
                description="生成收益率分布图", params={"returns": "$output_4.returns"}, dependencies=step_deps + [4]))
        if any(kw in user_lower for kw in ['滚动', '窗口', '夏普', '波动率']):
            chart_steps.append(TaskStep(step_id=step_id_start+13, module="visualization_tools", tool="plot_rolling_metrics",
                description="生成滚动指标图", params={"returns": "$output_4.returns"}, dependencies=step_deps + [4]))
        if any(kw in user_lower for kw in ['箱线', '箱型', 'boxplot', '对比']):
            chart_steps.append(TaskStep(step_id=step_id_start+14, module="visualization_tools", tool="plot_box",
                description="生成箱线图（收益率分布对比）", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['瀑布', '归因', '分解', '贡献']):
            chart_steps.append(TaskStep(step_id=step_id_start+15, module="visualization_tools", tool="plot_waterfall",
                description="生成收益归因瀑布图", params={"data": "$output_1.data"}, dependencies=step_deps))

        # 配置/分布类
        if any(kw in user_lower for kw in ['饼图', '占比', '配置', 'pie', '分配', '持仓']):
            chart_steps.append(TaskStep(step_id=step_id_start+21, module="visualization_tools", tool="plot_pie_chart",
                description="生成配置占比饼图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['堆叠', '面积', 'stack', '构成']):
            chart_steps.append(TaskStep(step_id=step_id_start+22, module="visualization_tools", tool="plot_stacked_area",
                description="生成堆叠面积图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['雷达', 'radar', '多维', '多因子', '评分']):
            chart_steps.append(TaskStep(step_id=step_id_start+23, module="visualization_tools", tool="plot_radar",
                description="生成雷达图（多维度对比）", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['散点图', '散点矩阵', 'pairplot', 'scatter']):
            chart_steps.append(TaskStep(step_id=step_id_start+24, module="visualization_tools", tool="plot_scatter_matrix",
                description="生成配对散点图矩阵", params={"data": "$output_1.data"}, dependencies=step_deps))

        # 相关性/因子类
        if any(kw in user_lower for kw in ['相关性', '热力图', '相关系数', 'heatmap', 'correlation']):
            chart_steps.append(TaskStep(step_id=step_id_start+31, module="visualization_tools", tool="plot_correlation_heatmap",
                description="生成相关性热力图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['因子暴露', 'factor', '载荷']):
            chart_steps.append(TaskStep(step_id=step_id_start+32, module="visualization_tools", tool="plot_factor_exposure",
                description="生成因子暴露图", params={"data": "$output_1.data"}, dependencies=step_deps))
        if any(kw in user_lower for kw in ['板块动力', '传导', '板块联动']):
            chart_steps.append(TaskStep(step_id=step_id_start+33, module="visualization_tools", tool="plot_sector_momentum",
                description="生成板块动力图", params={"data": "$output_1.data"}, dependencies=step_deps))

        # 回测/综合类
        if any(kw in user_lower for kw in ['回测', 'backtest']):
            chart_steps.append(TaskStep(step_id=step_id_start+41, module="visualization_tools", tool="plot_backtest_results",
                description="生成综合回测结果图", params={"data": "$output_1.data"}, dependencies=step_deps))

        return chart_steps

    def _extract_file_path(self, text: str) -> str:
        """从文本中提取文件路径（支持中文、空格、Windows路径）"""
        # 策略1: 引号包裹的路径（最可靠）
        quoted = re.search(r'["\']([^"\']+\.(pdf|csv|xlsx|xls|txt))["\']', text, re.IGNORECASE)
        if quoted:
            return quoted.group(1)

        # 策略2: 从 "文件路径:" 后提取（run_file_analysis 格式）
        path_prefix = re.search(r'文件路径[：:]\s*(\S+\.(pdf|csv|xlsx|xls|txt))', text, re.IGNORECASE)
        if path_prefix:
            return path_prefix.group(1)

        # 策略3: 匹配包含盘符的Windows路径
        drive_path = re.search(r'[A-Za-z]:[^\s"\'<>]+\.(pdf|csv|xlsx|xls|txt)', text, re.IGNORECASE)
        if drive_path:
            return drive_path.group(0)

        # 策略4: 匹配任意非空白字符组成的路径（兼容中文目录名）
        loose = re.search(r'[^\s"\'<>]+\.(pdf|csv|xlsx|xls|txt)', text, re.IGNORECASE)
        if loose:
            return loose.group(0)

        return ""

    def execute_workflow(
        self,
        user_input: str,
        steps: List[TaskStep] = None,
        conversation_history: List[str] = None
    ) -> WorkflowResult:
        """执行工作流（支持多轮对话）"""
        task_id = f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_time = datetime.now()

        log_event(self.logger, "workflow.start", "Starting task", metadata={"task_id": task_id, "user_input": user_input})

        print(f"\n{'='*60}")
        print(f"[LAUNCH] Starting task: {task_id}")
        print(f"[USER] Request: {user_input}")
        print(f"{'='*60}\n")

        # 清理上一轮任务残留，防止 LLM 引用过期的 $output_N
        self._reset_task_context()

        # 如果没有提供步骤，先规划任务（传入对话历史）
        if steps is None:
            context_summary = self._summarize_context_for_llm()
            steps = self.plan_task(
                user_input,
                conversation_history=conversation_history,
                context_summary=context_summary
            )

        print(f"[PLAN] Task plan ({len(steps)} steps):")
        for step in steps:
            print(f"  Step {step.step_id}: [{step.module}] {step.description}")
        print()

        # 保存步骤描述到上下文，供 export_to_ppt 动态构建报告时使用
        self.context["_workflow_step_descriptions"] = {
            s.step_id: s.description for s in steps
        }

        log_event(
            self.logger,
            "workflow.plan",
            "Task plan created",
            metadata={"task_id": task_id, "steps": [s.to_dict() for s in steps]},
        )

        # 执行步骤 — 拓扑分层 + 层内并行（容错模式：失败不中断）
        completed_steps = set()
        attempted_steps = set()
        failed_step_count = 0

        levels = self._topological_levels(steps)
        print(f"[PARALLEL] Steps grouped into {len(levels)} topological levels")
        for i, level in enumerate(levels):
            step_ids = [s.step_id for s in level]
            print(f"  Level {i+1}: {step_ids} {'(parallel)' if len(level) > 1 else ''}")

        for level_idx, level in enumerate(levels):
            if len(level) <= 1:
                # 单步骤 — 串行执行
                for step in level:
                    # 报告导出步骤始终执行（_build_report_from_context 会扫描上下文，容错已有数据）
                    is_report_tool = step.tool in ('export_to_ppt', 'export_to_docx', 'generate_html_report')
                    if not is_report_tool:
                        missing_deps = [d for d in step.dependencies
                                        if d not in completed_steps and f"output_{d}" not in self.context]
                        if missing_deps:
                            step.status = TaskStatus.FAILED
                            step.error = f"依赖步骤未执行: {missing_deps}"
                            print(f"[SKIP] Step {step.step_id} skipped (missing deps: {missing_deps})")
                            attempted_steps.add(step.step_id)
                            continue

                    success = self._execute_step(step, user_input)
                    attempted_steps.add(step.step_id)
                    if success:
                        completed_steps.add(step.step_id)
                    else:
                        recovered = self._recover_step(step, completed_steps)
                        if recovered:
                            print(f"[RECOVER] 尝试恢复步骤{step.step_id}: {recovered.tool}")
                            retry_success = self._execute_step(recovered, user_input)
                            if retry_success:
                                completed_steps.add(step.step_id)
                                step.result = recovered.result
                                step.status = TaskStatus.SUCCESS
                                step.description += f" (LLM恢复: {recovered.tool})"
                                continue
                        failed_step_count += 1
                        print(f"[FAIL] Step {step.step_id} failed: {step.error}, continuing...")
            else:
                # 多步骤 — 层内并行执行
                print(f"[PARALLEL] Level {level_idx+1}: running {len(level)} steps in parallel")
                valid_steps = []
                for step in level:
                    is_report_tool = step.tool in ('export_to_ppt', 'export_to_docx', 'generate_html_report')
                    if not is_report_tool:
                        missing_deps = [d for d in step.dependencies
                                        if d not in completed_steps and f"output_{d}" not in self.context]
                        if missing_deps:
                            step.status = TaskStatus.FAILED
                            step.error = f"依赖步骤未执行: {missing_deps}"
                            print(f"[SKIP] Step {step.step_id} skipped (missing deps: {missing_deps})")
                            attempted_steps.add(step.step_id)
                            continue
                    valid_steps.append(step)

                if valid_steps:
                    max_workers = min(len(valid_steps), 4)
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {executor.submit(self._execute_step, step, user_input): step
                                   for step in valid_steps}
                        for future in as_completed(futures):
                            step = futures[future]
                            try:
                                success = future.result()
                            except Exception as e:
                                success = False
                                step.error = str(e)
                            attempted_steps.add(step.step_id)
                            if success:
                                completed_steps.add(step.step_id)
                            else:
                                # 并行步骤失败不尝试恢复（避免恢复引入额外串行化）
                                failed_step_count += 1
                                print(f"[FAIL] Step {step.step_id} failed (parallel): {step.error}, continuing...")

        total_time = (datetime.now() - start_time).total_seconds()

        # 构建结果（有任何成功步骤即为部分成功）
        overall_success = len(completed_steps) > 0
        result = WorkflowResult(
            success=overall_success,
            task_id=task_id,
            steps=steps,
            total_time=total_time,
            error=f"{failed_step_count} step(s) failed" if failed_step_count else ""
        )

        # 设置最终输出
        if result.success and steps:
            result.final_output = steps[-1].result

        print(f"\n{'='*60}")
        if result.success:
            print(f"[OK] Task completed! Total time: {total_time:.2f}s")
        else:
            print(f"[FAIL] Task failed: {result.error}")
        print(f"{'='*60}\n")

        # 保存到历史
        self.execution_history.append({
            "task_id": task_id,
            "user_input": user_input,
            "result": result
        })

        # 裁剪上下文，防止内存泄漏
        self._trim_context()

        if self.on_workflow_complete:
            log_event(
                self.logger,
                "workflow.complete",
                "Task completed",
                metadata={"task_id": task_id, "success": result.success, "total_time": total_time, "error": result.error},
            )

            self.on_workflow_complete(result)

        return result

    def execute_workflow_stream(
        self,
        user_input: str,
        steps: List[TaskStep] = None,
        conversation_history: List[str] = None
    ):
        """流式执行工作流 — 生成器，yield (event_type, data) 供 Web UI 实时更新"""
        task_id = f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_time = datetime.now()

        log_event(self.logger, "workflow.start", "Starting task (stream)", metadata={"task_id": task_id, "user_input": user_input})

        yield ("status", "正在分析需求并规划执行步骤...")

        # 清理上一轮任务残留
        self._reset_task_context()

        # 规划任务
        if steps is None:
            context_summary = self._summarize_context_for_llm()
            steps = self.plan_task(
                user_input,
                conversation_history=conversation_history,
                context_summary=context_summary
            )

        self.context["_workflow_step_descriptions"] = {
            s.step_id: s.description for s in steps
        }

        yield ("plan", f"规划完成，共 {len(steps)} 个步骤:")
        for step in steps:
            yield ("step_plan", f"  Step {step.step_id}: [{step.module}] {step.description}")

        # 执行步骤
        completed_steps = set()
        attempted_steps = set()
        failed_step_count = 0

        for step in steps:
            # 检查依赖：必须已完成（completed_steps）或有上下文数据
            # 报告导出步骤始终执行 — _build_report_from_context 会扫描全部上下文，不依赖单步输出
            is_report_tool = step.tool in ('export_to_ppt', 'export_to_docx', 'generate_html_report')
            if not is_report_tool:
                missing_deps = []
                for dep in step.dependencies:
                    data_key = f"output_{dep}"
                    if dep in completed_steps or data_key in self.context:
                        continue
                    missing_deps.append(dep)

                if missing_deps:
                    step.status = TaskStatus.FAILED
                    step.error = f"依赖步骤失败或未执行: {missing_deps}"
                    yield ("step_skip", f"Step {step.step_id} 跳过 (依赖步骤 {missing_deps} 未成功)")
                    attempted_steps.add(step.step_id)
                    continue

            # 执行步骤
            yield ("step_start", f"[{step.module}] {step.description}")
            success = self._execute_step(step, user_input)
            attempted_steps.add(step.step_id)

            if success:
                completed_steps.add(step.step_id)
                time_str = f"{step.execution_time:.1f}s" if step.execution_time > 0 else ""
                yield ("step_done", f"  ✅ Step {step.step_id} 完成 {time_str}")
            else:
                # 尝试恢复
                recovered = self._recover_step(step, completed_steps)
                if recovered:
                    yield ("step_retry", f"  🔄 尝试恢复 Step {step.step_id}: {recovered.tool}")
                    retry_success = self._execute_step(recovered, user_input)
                    if retry_success:
                        completed_steps.add(step.step_id)
                        step.result = recovered.result
                        step.status = TaskStatus.SUCCESS
                        step.description += f" (LLM恢复: {recovered.tool})"
                        yield ("step_done", f"  ✅ Step {step.step_id} 恢复成功")
                        continue

                failed_step_count += 1
                err_msg = step.error[:80] if step.error else "未知错误"
                yield ("step_fail", f"  ❌ Step {step.step_id} 失败: {err_msg}")

        total_time = (datetime.now() - start_time).total_seconds()
        overall_success = len(completed_steps) > 0

        result = WorkflowResult(
            success=overall_success,
            task_id=task_id,
            steps=steps,
            total_time=total_time,
            error=f"{failed_step_count} step(s) failed" if failed_step_count else ""
        )

        if result.success and steps:
            result.final_output = steps[-1].result

        # 保存到历史
        self.execution_history.append({
            "task_id": task_id,
            "user_input": user_input,
            "result": result
        })

        self._trim_context()

        yield ("done", result)

    def _recover_step(self, step: TaskStep, completed_steps: set) -> Optional[TaskStep]:
        """步骤失败后使用LLM分析原因并尝试恢复，返回替换步骤或None（跳过）"""
        if not self.llm_client:
            return None

        try:
            tool_signatures = build_tool_signatures(tool_registry)

            # 列出已完成步骤
            completed_lines = []
            for sid in sorted(completed_steps):
                completed_lines.append(f"  output_{sid}: {self.context.get(f'output_{sid}', '已执行')}")

            prompt = STEP_RECOVERY_PROMPT.format(
                step_id=step.step_id,
                tool=step.tool,
                description=step.description,
                params=json.dumps(step.params, ensure_ascii=False),
                error=step.error[:500],
                tool_signatures=tool_signatures,
                completed_steps="\n".join(completed_lines) if completed_lines else "（无）",
            )

            response = self.llm_client.chat([
                {"role": "system", "content": "你是金融分析任务恢复专家。只输出JSON，不要解释。"},
                {"role": "user", "content": prompt}
            ], temperature=0.3, max_tokens=2000)

            recovery = self.llm_client._extract_json(response)
            if not recovery or not isinstance(recovery, dict):
                print(f"[RECOVER] LLM恢复响应无法解析: {response[:200]}")
                return None

            action = recovery.get("action", "skip")
            reason = recovery.get("reason", "")

            if action == "skip":
                print(f"[RECOVER] LLM决定跳过步骤{step.step_id}: {reason}")
                return None

            if action in ("retry", "alternative"):
                new_tool = recovery.get("tool", step.tool)
                new_params = recovery.get("params", step.params)
                print(f"[RECOVER] LLM建议{action}: 工具={new_tool}, 原因={reason}")
                recovered = TaskStep(
                    step_id=step.step_id,
                    module=self._infer_module(new_tool),
                    tool=new_tool,
                    description=f"[恢复] {step.description} → {new_tool}",
                    params=self._normalize_llm_params(new_params, new_tool),
                    dependencies=step.dependencies,
                )
                return recovered

            print(f"[RECOVER] 未知action={action}，跳过步骤{step.step_id}")
            return None

        except Exception as e:
            print(f"[RECOVER] 恢复过程异常: {e}")
            return None

    @staticmethod
    def _topological_levels(steps: List[TaskStep]) -> List[List[TaskStep]]:
        """将步骤按拓扑依赖关系分层 — 同层步骤无相互依赖，可并行执行"""
        remaining = list(steps)
        levels = []
        completed_ids = set()

        while remaining:
            current_level = []
            for step in remaining[:]:
                deps = set(step.dependencies)
                if deps.issubset(completed_ids):
                    current_level.append(step)
                    remaining.remove(step)
            if not current_level:
                # 存在循环依赖或所有剩余步骤的依赖都不满足，将剩余的全部放入一层串行执行
                for step in remaining:
                    current_level.append(step)
                remaining.clear()
            levels.append(current_level)
            for s in current_level:
                completed_ids.add(s.step_id)

        return levels

    @staticmethod
    def _infer_module(tool_name: str) -> str:
        """根据工具名推断所属模块"""
        module_map = {
            "get_stock_data": "data", "read_file": "data_cleaning",
            "analyze_research_report": "data_cleaning",
            "calculate_returns": "preprocess", "winsorize": "preprocess",
            "descriptive_stats": "analysis", "correlation_analysis": "analysis",
            "regression_analysis": "analysis", "calculate_vif": "analysis",
            "plot_price_chart": "visualization", "plot_volume": "visualization",
            "plot_ma_cross": "visualization", "plot_macd": "visualization",
            "plot_rsi": "visualization", "plot_bollinger": "visualization",
            "plot_kdj": "visualization", "plot_return_distribution": "visualization",
            "plot_rolling_metrics": "visualization", "plot_drawdown": "visualization",
            "plot_box": "visualization", "plot_waterfall": "visualization",
            "plot_pie_chart": "visualization", "plot_stacked_area": "visualization",
            "plot_radar": "visualization", "plot_scatter_matrix": "visualization",
            "plot_correlation_heatmap": "visualization", "plot_factor_exposure": "visualization",
            "plot_sector_momentum": "visualization", "plot_trading_signals": "visualization",
            "plot_money_flow": "visualization", "plot_backtest_results": "visualization",
            "plot_line": "visualization", "plot_nav_curve": "visualization",
            "layered_backtest": "backtest",
            "export_to_ppt": "report", "export_to_docx": "report",
            "create_report_structure": "report",
        }
        return module_map.get(tool_name, "unknown")

    def _execute_step(self, step: TaskStep, original_input: str) -> bool:
        """执行单个步骤"""
        step.status = TaskStatus.RUNNING
        start_time = datetime.now()

        # 模块名称映射：将LLM返回的模块名映射到内部模块名
        module_mapping = {
            "data_tools": "data",
            "analysis_tools": "analysis",
            "preprocess_tools": "preprocess",
            "visualization_tools": "visualization",
            "backtest_tools": "backtest",
            "report_tools": "report"
        }

        # 转换模块名称
        original_module = step.module
        if step.module in module_mapping:
            step.module = module_mapping[step.module]

        # 根据工具名覆盖模块（LLM可能给错模块，如把 read_file 分到 data_tools）
        corrected_module = self._infer_module(step.tool)
        if corrected_module != "unknown" and corrected_module != step.module:
            print(f"[MODULE] Corrected: {original_module} -> {corrected_module} (tool={step.tool})")
            step.module = corrected_module

        print(f"[RUN] Executing step {step.step_id}: [{original_module}] {step.description}")

        if self.on_step_start:
            self.on_step_start(step)

        try:
            if step.tool == "analyze_research_report":
                result = self._execute_research_analysis(step)
            elif step.module == "data_cleaning":
                result = self._execute_data_cleaning(step)
            elif step.module == "code_interpreter":
                result = self._execute_code_interpreter(step, original_input)
            elif step.module in ["data", "preprocess", "analysis", "visualization", "backtest", "report"]:
                result = self._execute_tool(step)
            else:
                step.error = f"Unknown module: {step.module}"
                step.status = TaskStatus.FAILED
                return False

            step.result = result
            # Check if the result indicates a failure
            is_error = isinstance(result, dict) and ("error" in result and result.get("success") is not True)
            if is_error:
                step.error = result.get("error", "Unknown error")
                step.status = TaskStatus.FAILED
                step.execution_time = (datetime.now() - start_time).total_seconds()
                print(f"[FAIL] Step {step.step_id} returned error: {step.error[:120]}")
                if self.on_step_end:
                    self.on_step_end(step)
                return False

            step.status = TaskStatus.SUCCESS
            step.execution_time = (datetime.now() - start_time).total_seconds()

            print(f"[OK] Step {step.step_id} completed (time: {step.execution_time:.2f}s)")

            if self.on_step_end:
                self.on_step_end(step)

            return True

        except Exception as e:
            step.error = str(e)
            step.status = TaskStatus.FAILED
            step.execution_time = (datetime.now() - start_time).total_seconds()
            print(f"[FAIL] Step {step.step_id} failed: {e}")
            return False

    def _chunk_text(self, text: str, chunk_size: int = 30000, overlap: int = 3000) -> list:
        """将长文本按段落/页面边界分割成块，每块不超过 chunk_size 字符

        overlap: 相邻块之间的重叠字符数，用于保持跨块上下文
        """
        # 优先按页面边界分割（read_pdf 输出中已包含 "--- Page N ---" 标记）
        pages = text.split("--- Page ")
        if len(pages) <= 2:
            # 没有页面标记，按段落分割
            paragraphs = text.split("\n\n")
            chunks = []
            current = ""
            for para in paragraphs:
                if len(current) + len(para) + 2 > chunk_size and current:
                    chunks.append(current.strip())
                    # 保留最后 overlap 字符作为下一块的上下文
                    if len(current) > overlap:
                        current = current[-overlap:] + "\n\n" + para
                    else:
                        current = para
                else:
                    current = current + "\n\n" + para if current else para
            if current.strip():
                chunks.append(current.strip())
            return chunks

        # 按页面分组，多页合并到同一块直到接近 chunk_size
        chunks = []
        current = pages[0]  # 第一个元素是 "--- Page " 之前的内容（如果有）
        for page_text in pages[1:]:
            page_block = "--- Page " + page_text
            if len(current) + len(page_block) > chunk_size and current.strip():
                chunks.append(current.strip())
                # 保留最后 overlap 字符作为下一块的上下文桥梁
                if len(current) > overlap:
                    current = "[前文续]\n" + current[-overlap:] + "\n" + page_block
                else:
                    current = page_block
            else:
                current += page_block
        if current.strip():
            chunks.append(current.strip())
        return chunks

    @staticmethod
    def _build_minimal_analysis_from_pass1(stocks, thesis, metrics, risks, insights, key_paras, user_input):
        """当 Pass 2（深度分析）失败时，从 Pass 1 提取结果构造最小有效的分析 dict"""
        thesis_text = "\n".join([f"- {t.get('topic', '')}: {t.get('detail', '')}" for t in thesis]) if thesis else ""
        risks_list = list(set(risks))[:10] if risks else []
        keywords = user_input[:100] if user_input else "研报分析"
        title = keywords if ("策略" in keywords or "研报" in keywords or "年度" in keywords) else f"研报分析: {keywords}"
        return {
            "title": title,
            "source": "",
            "report_date": "",
            "core_thesis": thesis_text[:200] if thesis_text else "（深度分析未完成，以下为从研报片段提取的关键信息）",
            "key_arguments": thesis if thesis else [],
            "stock_recommendations": stocks if stocks else [],
            "key_metrics": metrics if metrics else [],
            "industry_analysis": "; ".join(insights[:3]) if insights else "",
            "risk_factors": risks_list,
            "deep_analysis": f"## 深度分析\n\n（注：由于模型响应解析失败，以下基于 {len(stocks)} 个推荐标的、{len(metrics)} 个关键指标、{len(insights)} 条行业洞察的片段拼接）\n\n"
                             + ("\n\n".join(key_paras[:3]) if key_paras else "未能生成完整深度分析，请参考上方关键论点与推荐标的。"),
            "ai_investment_strategy": "（深度分析未完成，策略建议请参考推荐标的与风险因素章节）",
            "ai_market_outlook": "（市场展望未生成，请结合风险因素与行业分析自行判断）",
            "ai_action_plan": [],
            "post_hoc_validation": {},
            "key_assumptions": [],
            "ppt_outline": [],
            "symbol": _normalize_symbol(stocks[0].get("code", "")) if stocks else "",
            "symbols": [_normalize_symbol(s.get("code", "")) for s in stocks if s.get("code")] if stocks else [],
        }

    def _execute_chunked_research_analysis(self, report_text: str, tables: list, user_input: str, step: TaskStep) -> Any:
        """两轮分块分析：Pass 1 逐块提取关键信息（带跨块上下文） → Pass 2 合成深度分析"""
        chunks = self._chunk_text(report_text, chunk_size=30000, overlap=3000)
        total = len(chunks)
        print(f"[RESEARCH] 研报共 {len(report_text)} 字符，分为 {total} 块（overlap=3000），启动两轮分析...")

        # ====== Pass 1: 逐块提取关键信息（带跨块上下文） ======
        if not chunks:
            print("[RESEARCH] 分块结果为空（文本内容不足），回退到截断模式")
            return None  # 调用方会 fallback 到 FULL/HEAD+TAIL 策略

        all_stocks = []
        all_metrics = []
        all_thesis = []
        all_risks = []
        all_industries = []
        all_key_paras = []
        # 跨块上下文：累积已提取的核心信息摘要
        cross_chunk_context = ""

        for i, chunk in enumerate(chunks):
            print(f"[RESEARCH] Pass 1: 分析第 {i+1}/{total} 块 ({len(chunk)} 字符)...")

            # 构建跨块上下文提示
            context_hint = ""
            if cross_chunk_context:
                context_hint = (
                    f"\n=== 前文已提取的关键信息（用于保持跨块一致性） ===\n"
                    f"{cross_chunk_context}\n"
                    f"注意：上文已识别的股票/指标/观点请勿重复提取，仅提取本块新增内容。"
                )

            prompt = CHUNK_EXTRACT_PROMPT.format(
                chunk_idx=i + 1,
                total_chunks=total,
                chunk_text=context_hint + "\n" + chunk,
            )
            try:
                response = self.llm_client.chat([
                    {"role": "system", "content": "你是金融数据提取专家。只输出JSON，不要markdown包裹。"
                     "如果本段内容与前文重复，返回空值即可，不要重复提取。"},
                    {"role": "user", "content": prompt}
                ], temperature=0.2, max_tokens=4000)

                extracted = self.llm_client._extract_json(response)
                if extracted and isinstance(extracted, dict):
                    new_stocks = extracted.get("stock_recommendations", [])
                    new_metrics = extracted.get("key_metrics", [])
                    new_thesis = extracted.get("core_thesis_points", [])
                    new_risks = extracted.get("risk_factors", [])
                    new_industries = extracted.get("industry_insights", [])
                    new_paras = extracted.get("key_paragraphs", [])

                    all_stocks.extend(new_stocks)
                    all_metrics.extend(new_metrics)
                    all_thesis.extend(new_thesis)
                    all_risks.extend(new_risks)
                    all_industries.extend(new_industries)
                    all_key_paras.extend(new_paras)

                    # 更新跨块上下文（传递关键发现到下一块）
                    ctx_parts = []
                    if new_stocks:
                        stocks_summary = "; ".join(
                            f"{s.get('code','?')} {s.get('name','?')} {s.get('rating','?')}"
                            for s in new_stocks[:5]
                        )
                        ctx_parts.append(f"新增股票: {stocks_summary}")
                    if new_thesis:
                        thesis_summary = "; ".join(
                            t.get("topic", "") for t in new_thesis[:5]
                        )
                        ctx_parts.append(f"新增观点: {thesis_summary}")
                    if new_risks:
                        ctx_parts.append(f"新增风险: {'; '.join(new_risks[:3])}")
                    cross_chunk_context = "\n".join(ctx_parts)

                    print(f"[RESEARCH]   第 {i+1} 块提取完成: "
                          f"{len(new_stocks)} 股票, {len(new_metrics)} 指标, "
                          f"{len(new_thesis)} 观点, {len(new_risks)} 风险")
                else:
                    print(f"[RESEARCH]   第 {i+1} 块提取失败，跳过")
            except Exception as e:
                print(f"[RESEARCH]   第 {i+1} 块出错: {e}")

        # 去重股票推荐（按code去重）
        seen_codes = set()
        deduped_stocks = []
        for s in all_stocks:
            code = s.get("code", "")
            if code and code not in seen_codes:
                seen_codes.add(code)
                deduped_stocks.append(s)
            elif not code:
                deduped_stocks.append(s)

        # 去重风险因素（按文本相似度简单去重）
        deduped_risks = list(dict.fromkeys(all_risks))

        # 去重核心观点
        seen_topics = set()
        deduped_thesis = []
        for t in all_thesis:
            topic = t.get("topic", "")
            if topic and topic not in seen_topics:
                seen_topics.add(topic)
                deduped_thesis.append(t)
            elif not topic:
                deduped_thesis.append(t)

        print(f"[RESEARCH] Pass 1 汇总: {len(deduped_stocks)} 股票, {len(all_metrics)} 指标, "
              f"{len(deduped_thesis)} 观点, {len(deduped_risks)} 风险, "
              f"{len(all_key_paras)} 关键段落")

        # ====== Pass 2: 基于提取的精华做深度分析 ======
        # 构建精简但全面的输入
        merged_parts = []

        if deduped_stocks:
            merged_parts.append("=== 提取的股票推荐 ===")
            for s in deduped_stocks:
                merged_parts.append(f"{s.get('code','?')} {s.get('name','?')}: {s.get('rating','?')} "
                                    f"目标价{s.get('target_price','?')} - {s.get('reason','?')}")

        if deduped_thesis:
            merged_parts.append("\n=== 提取的核心观点 ===")
            for t in deduped_thesis[:20]:
                merged_parts.append(f"【{t.get('topic','?')}】{t.get('detail','?')}")

        if all_metrics:
            merged_parts.append("\n=== 提取的关键指标 ===")
            for m in all_metrics[:30]:
                merged_parts.append(f"{m.get('metric','?')}: {m.get('value','?')} "
                                    f"({m.get('period','?')}) - {m.get('context','?')}")

        if all_industries:
            merged_parts.append("\n=== 提取的行业分析 ===")
            merged_parts.extend(all_industries[:10])

        if deduped_risks:
            merged_parts.append("\n=== 提取的风险因素 ===")
            merged_parts.extend(deduped_risks[:15])

        if all_key_paras:
            merged_parts.append("\n=== 关键原文段落 ===")
            merged_parts.extend(all_key_paras[:15])

        condensed_text = "\n".join(merged_parts)

        # 如果合并后仍超过上限，截断
        max_pass2 = 45000
        if len(condensed_text) > max_pass2:
            condensed_text = condensed_text[:max_pass2]
            print(f"[RESEARCH] Pass 2 输入过长，截断至 {max_pass2} 字符")

        table_previews = []
        for i, tbl in enumerate(tables[:5]):
            tbl_type = self.data_cleaning.classify_financial_table(tbl)
            tbl_type_hint = f" [类型: {self.data_cleaning.FINANCIAL_TABLE_PATTERNS.get(tbl_type, {}).get('type_cn', '未知')}]" if tbl_type != "unknown" else ""
            if hasattr(tbl, 'to_string'):
                tbl_str = str(tbl.to_string())[:2000]
            else:
                tbl_str = str(tbl)[:2000]
            table_previews.append(f"--- 表格{i+1}{tbl_type_hint} ---\n{tbl_str}")

        print(f"[RESEARCH] Pass 2: 发送 {len(condensed_text)} 字符精华内容进行深度分析...")

        prompt = RESEARCH_REPORT_ANALYSIS_PROMPT.format(
            report_text=condensed_text,
            table_count=len(table_previews),
            table_previews="\n".join(table_previews) if table_previews else "（无表格数据）",
            user_input=user_input,
        )

        try:
            response = self.llm_client.chat([
                {"role": "system", "content": "你是资深金融分析师，擅长拆解券商研报。只输出JSON，不要markdown包裹。"},
                {"role": "user", "content": prompt}
            ], temperature=0.3, max_tokens=8000)

            analysis = self.llm_client._extract_json(response)
            if analysis and isinstance(analysis, dict):
                # 预填充 Pass 1 已提取的股票推荐（Pass 2 可能遗漏部分）
                if deduped_stocks and not analysis.get("stock_recommendations"):
                    analysis["stock_recommendations"] = deduped_stocks
                if deduped_metrics and not analysis.get("key_metrics"):
                    analysis["key_metrics"] = deduped_metrics
                print(f"[RESEARCH] Pass 2 深度分析完成: "
                      f"{len(analysis.get('core_thesis', ''))} chars thesis, "
                      f"{len(analysis.get('stock_recommendations', []))} stocks")
                return analysis
            else:
                # Pass 2 JSON解析失败 — 用 Pass 1 结果构造最小有效分析
                print(f"[RESEARCH] Pass 2 JSON解析失败，使用 Pass 1 提取结果构建报告")
                return _build_minimal_analysis_from_pass1(
                    deduped_stocks, deduped_thesis, deduped_metrics,
                    deduped_risks, deduped_insights, deduped_key_paras,
                    user_input
                )
        except Exception as e:
            print(f"[RESEARCH] Pass 2 调用失败: {e}")
            return _build_minimal_analysis_from_pass1(
                deduped_stocks, deduped_thesis, deduped_metrics,
                deduped_risks, deduped_insights, deduped_key_paras,
                user_input
            )

    def _get_model_max_input(self) -> int:
        """根据当前模型返回安全的单轮输入上限（字符数）"""
        from .config import LLM_MODEL, LLM_PROVIDER
        model_lower = LLM_MODEL.lower()
        # DeepSeek 系列: 128K+ 上下文 → 安全输入 ~100K 字符
        if "deepseek" in LLM_PROVIDER.lower() or "deepseek" in model_lower:
            if "v4" in model_lower or "v3" in model_lower or "r1" in model_lower:
                return 100000
            return 80000
        # Kimi/Moonshot 系列: 根据模型名称判断
        if "128k" in model_lower:
            return 100000
        if "32k" in model_lower:
            return 25000
        if "8k" in model_lower:
            return 6000
        # 默认保守值
        return 50000

    def _execute_research_analysis(self, step: TaskStep) -> Any:
        """执行研报分析 — 将提取的文本喂给LLM，产出结构化分析

        根据模型上下文窗口自动选择策略：
        - 大窗口模型（DeepSeek v4/v3/R1, Kimi 128K）：直送全文，上限 100K 字符
        - 小窗口模型（Kimi 8K/32K）：相应限制，超长报告用两轮分块
        """
        if not self.llm_client:
            return {"success": False, "error": "LLM客户端未设置，无法分析研报", "analysis": None}

        # 从前置步骤获取数据：read_file 的结果
        report_text = ""
        tables = []

        for dep_id in step.dependencies:
            for key in [f"output_{dep_id}", f"step_{dep_id}_result"]:
                ctx_val = self.context.get(key, {})
                if isinstance(ctx_val, dict):
                    report_text = ctx_val.get("text", report_text)
                    tables = ctx_val.get("tables", tables)

        if not report_text and not tables:
            return {"success": False, "error": "未找到研报文本数据，请确认 read_file 步骤已成功执行", "analysis": None}

        user_input = step.params.get("user_input", "")
        max_input = self._get_model_max_input()

        # === 判断策略 ===
        # 策略A：全文 ≤ 模型上限 → 直接发送完整内容
        if len(report_text) <= max_input:
            text_to_send = report_text
            strategy = "FULL"

        # 策略B：全文 > 模型上限但模型窗口很大(≥80K) → 截断发送（保留头部和尾部关键信息）
        elif max_input >= 80000:
            # 保留前80%和后10%的内容，确保覆盖研报摘要和风险提示
            head_size = int(max_input * 0.88)
            tail_size = int(max_input * 0.12)
            text_to_send = report_text[:head_size] + "\n\n...（中间内容省略）...\n\n" + report_text[-tail_size:]
            strategy = f"HEAD+TAIL (头部{head_size}+尾部{tail_size})"

        # 策略C：模型窗口较小(< 80K)且报告太长 → 两轮分块
        else:
            strategy = "CHUNKED"

        # === 执行分析 ===
        if strategy == "CHUNKED":
            print(f"[RESEARCH] 分块模式：研报 {len(report_text)} 字符，模型上限 {max_input}，启动两轮分析...")
            analysis = self._execute_chunked_research_analysis(report_text, tables, user_input, step)
        else:
            table_previews = []
            for i, tbl in enumerate(tables[:5]):
                tbl_type = self.data_cleaning.classify_financial_table(tbl)
                tbl_type_hint = f" [类型: {self.data_cleaning.FINANCIAL_TABLE_PATTERNS.get(tbl_type, {}).get('type_cn', '未知')}]" if tbl_type != "unknown" else ""
                if hasattr(tbl, 'to_string'):
                    tbl_str = str(tbl.to_string())[:2000]
                else:
                    tbl_str = str(tbl)[:2000]
                table_previews.append(f"--- 表格{i+1}{tbl_type_hint} ---\n{tbl_str}")

            prompt = RESEARCH_REPORT_ANALYSIS_PROMPT.format(
                report_text=text_to_send,
                table_count=len(table_previews),
                table_previews="\n".join(table_previews) if table_previews else "（无表格数据）",
                user_input=user_input,
            )

            pct = len(text_to_send) / len(report_text) * 100
            print(f"[RESEARCH] {strategy}模式：研报 {len(report_text)} 字符 → 发送 {len(text_to_send)} 字符 ({pct:.0f}%) 给LLM"
                  + (" [完整发送]" if strategy == "FULL" else ""))

            try:
                response = self.llm_client.chat([
                    {"role": "system", "content": "你是资深金融分析师，擅长拆解券商研报。只输出JSON，不要markdown包裹。"},
                    {"role": "user", "content": prompt}
                ], temperature=0.3, max_tokens=8000)

                analysis = self.llm_client._extract_json(response)
            except Exception as e:
                return {"success": False, "error": f"研报分析失败: {str(e)}", "analysis": None}

        # === 统一后处理 ===
        if analysis and isinstance(analysis, dict):
            # 诊断：检查各字段是否生成
            deep_len = len(analysis.get("deep_analysis", "") or "")
            strategy_len = len(analysis.get("ai_investment_strategy", "") or "")
            outlook_len = len(analysis.get("ai_market_outlook", "") or "")
            action_count = len(analysis.get("ai_action_plan", []) or [])
            print(f"[RESEARCH] 分析完成: thesis={len(analysis.get('core_thesis', ''))}chars, "
                  f"deep_analysis={deep_len}chars, strategy={strategy_len}chars, "
                  f"outlook={outlook_len}chars, actions={action_count}条")
            stocks = analysis.get("stock_recommendations", [])
            if stocks:
                codes = [_normalize_symbol(s.get("code", "")) for s in stocks if s.get("code")]
                codes = [c for c in codes if c]  # 过滤空字符串
                # 过滤指数代码（上证/深证指数常被LLM误识别为个股）
                codes = [c for c in codes if not _is_index_code(c)]
                print(f"[RESEARCH] 识别股票: {codes}" if codes else "[RESEARCH] 未识别到个股（LLM可能提取了指数代码，已过滤）")
                analysis["symbol"] = codes[0] if codes else ""
                analysis["symbols"] = codes
            else:
                print(f"[RESEARCH] 未识别到股票代码（LLM可能未提取或研报不含推荐标的）")
                analysis["symbol"] = ""
                analysis["symbols"] = []
            with self._context_lock:
                self.context[f"output_{step.step_id}"] = analysis
                self.context[f"step_{step.step_id}_result"] = analysis
                self.context["_research_analysis"] = analysis
            return {"success": True, "analysis": analysis}
        else:
            return {"success": False, "error": "LLM返回的分析无法解析为JSON", "analysis": None}

    def _execute_data_cleaning(self, step: TaskStep) -> Any:
        """执行数据清理步骤"""
        if step.tool == "read_file":
            file_path = step.params.get("file_path", "")
            if not file_path:
                raise ValueError("未指定文件路径")

            result = self.data_cleaning.read_file(file_path)

            # 保存到上下文（兼容多种引用格式）
            if result.success:
                self.context[f"step_{step.step_id}_data"] = result
                # 表格类型分类
                table_classification = self.data_cleaning.classify_all_tables(result.tables) if result.tables else {}
                # 转换为类dict格式，供工具变量引用使用（$output_1.data, $output_1.text等）
                dict_result = {
                    "text": result.text,
                    "tables": result.tables,
                    "table_count": len(result.tables),
                    "metadata": result.metadata,
                    "data": result.tables[0] if result.tables else None,
                    "table_types": table_classification,
                    "images": result.images if hasattr(result, 'images') else [],
                }
                self.context[f"step_{step.step_id}_result"] = dict_result
                self.context[f"output_{step.step_id}"] = dict_result
                # 如果有表格，保存第一个到data变量（供代码解释器使用）
                if result.tables:
                    self.context['data'] = result.tables[0]

            return result

        elif step.tool == "clean_text":
            text = step.params.get("text", "")
            return self.data_cleaning.clean_text(text)

        elif step.tool == "clean_table":
            df = step.params.get("dataframe")
            return self.data_cleaning.clean_table(df)

        else:
            raise ValueError(f"未知的数据清理工具: {step.tool}")

    def _execute_code_interpreter(self, step: TaskStep, original_input: str) -> Any:
        """执行代码解释器步骤"""
        if not self.code_interpreter:
            raise ValueError("代码解释器未初始化")

        if step.tool == "generate_and_execute":
            prompt = step.params.get("prompt", original_input)

            # 获取可用工具信息 — 可视化工具全部传入，其他类别取前5个
            all_tools = tool_registry.get_all_tools_info()
            viz_tools = [t for t in all_tools if t.get('category') == 'visualization']
            other_tools = [t for t in all_tools if t.get('category') != 'visualization']
            selected_tools = viz_tools + other_tools[:5]
            tools_str = json.dumps(selected_tools, ensure_ascii=False, indent=2)

            # 清理 context 中的不可序列化对象（如 DataFrame），避免 json.dumps 失败
            safe_context = self._make_context_safe(self.context)

            result = self.code_interpreter.generate_and_execute(
                prompt=prompt,
                context=safe_context,
                available_tools=tools_str,
                auto_fix=True
            )

            # 更新上下文
            if result.success and result.variables:
                self.context.update(result.variables)
                # 跟踪代码解释器注入的变量，供 _reset_task_context 清理
                tracked = self.context.setdefault("_code_interpreter_vars", set())
                tracked.update(result.variables.keys())

            return result

        elif step.tool == "execute_code":
            code = step.params.get("code", "")
            result = self.code_interpreter.execute_code(code, self.context)

            if result.success and result.variables:
                self.context.update(result.variables)
                tracked = self.context.setdefault("_code_interpreter_vars", set())
                tracked.update(result.variables.keys())

            return result

        else:
            raise ValueError(f"未知的代码解释器工具: {step.tool}")

    def _generate_chart_analysis(self, chart_type: str, chart_title: str,
                                 stock_code: str, price_info: str,
                                 stats_info: str, returns_info: str,
                                 generic_data_info: str = "") -> Dict[str, str]:
        """使用LLM对单个图表内容进行详细分析并给出投资建议"""
        if not self.llm_client:
            return {"analysis": "", "suggestion": ""}

        chart_type_names = {
            "line": "价格走势图", "candle": "K线图", "volume": "量价分析图",
            "macd": "MACD指标图", "rsi": "RSI相对强弱指标图",
            "bollinger": "布林带图", "kdj": "KDJ随机指标图",
            "ma_cross": "均线分析图(含金叉死叉)", "return_distribution": "收益率分布图",
            "rolling_metrics": "滚动指标图(收益率/波动率/夏普比率)",
            "drawdown": "回撤分析图", "nav_curve": "净值曲线图",
            "box": "箱线图", "waterfall": "收益归因瀑布图",
            "pie_chart": "配置占比饼图", "stacked_area": "堆叠面积图",
            "radar": "雷达图(多维度对比)", "scatter_matrix": "配对散点图矩阵",
            "correlation_heatmap": "相关性热力图", "factor_exposure": "因子暴露图",
            "sector_momentum": "板块动力图", "trading_signals": "交易信号标注图",
            "money_flow": "资金流向图", "backtest_results": "综合回测结果图",
            "cumulative_returns": "累计收益图",
        }
        type_cn = chart_type_names.get(chart_type, chart_type)

        data_block = ""
        if price_info:
            data_block += f"价格数据:\n{price_info}\n"
        if stats_info:
            # 压缩统计信息
            stats_short = stats_info[:600] + ("..." if len(stats_info) > 600 else "")
            data_block += f"统计数据:\n{stats_short}\n"
        if returns_info:
            data_block += f"收益率数据:\n{returns_info}\n"
        if generic_data_info and not price_info:
            data_block += f"数据概况:\n{generic_data_info}\n"
        if not data_block:
            data_block = "（数据暂缺）"

        prompt = f"""你是资深A股金融分析师，请对以下图表进行专业解读。

股票代码: {stock_code or "待定"}
图表类型: {type_cn}
图表标题: {chart_title}

【相关数据】
{data_block}

【分析维度】
请从该图表对应的技术分析角度解读，参考以下框架：

价格走势类图表（价格走势/K线/均线）：
- 趋势形态：上涨/下跌/震荡，单边还是区间
- 关键位：上方压力位、下方支撑位、均线排列（多头/空头）
- 形态信号：金叉/死叉、突破/破位、顶底形态

指标类图表（MACD/RSI/KDJ/布林带）：
- 当前指标读数及所处区域（超买/超卖/中性）
- 与价格的背离/确认关系
- 交叉信号或突破信号的可靠性评估

量价类图表（成交量/资金流向/交易信号）：
- 量价配合关系：价升量增/价升量减/价跌量增/价跌量减
- 放量/缩量特征及含义
- 主力资金动向判断

收益与风险类图表（收益分布/回撤/滚动指标/净值曲线）：
- 收益分布形态（偏度/峰度）反映的市场特征
- 最大回撤幅度与持续时间
- 滚动指标稳定性（夏普比率、波动率变化趋势）

统计与对比类图表（箱线图/瀑布图/饼图/雷达图/散点图/热力图等）：
- 数据分布特征与异常值
- 各维度对比的强弱项
- 相关性或归因分析中的关键发现

【输出格式——严格遵守，否则解析失败】
请严格按以下格式输出，用「===ANALYSIS===」和「===SUGGESTION===」作为分隔标记：

===ANALYSIS===
（在此撰写图表分析，100-150字，引用具体数据，术语用「」号）
===SUGGESTION===
（在此撰写投资建议，40-60字，给出明确操作参考）
===END===

注意：三个标记各自独占一行，不要混在一起。"""

        try:
            response = self.llm_client.chat([
                {"role": "system", "content": "你是资深金融分析师，擅长技术面分析。严格按 ===ANALYSIS=== / ===SUGGESTION=== / ===END=== 分隔格式输出，不要添加其他内容。"},
                {"role": "user", "content": prompt}
            ], temperature=0.4, max_tokens=1200)

            # 按分隔标记提取 analysis 和 suggestion
            analysis_text = ""
            suggestion_text = ""

            # 匹配 ===ANALYSIS=== ... ===SUGGESTION===
            a_match = re.search(r'===ANALYSIS===\s*\n?(.*?)\s*===SUGGESTION===', response, re.DOTALL)
            if a_match:
                analysis_text = a_match.group(1).strip()
            else:
                # 降级: 尝试匹配 ===ANALYSIS=== ... ===END===
                a_match = re.search(r'===ANALYSIS===\s*\n?(.*?)\s*===END===', response, re.DOTALL)
                if a_match:
                    analysis_text = a_match.group(1).strip()

            s_match = re.search(r'===SUGGESTION===\s*\n?(.*?)\s*===END===', response, re.DOTALL)
            if s_match:
                suggestion_text = s_match.group(1).strip()

            if analysis_text:
                return {
                    "analysis": analysis_text[:250],
                    "suggestion": suggestion_text[:100]
                }

            # 分隔标记也失败 → 尝试JSON (兜底)
            result = self.llm_client._extract_json(response)
            if result and isinstance(result, dict) and result.get("analysis"):
                return {
                    "analysis": result.get("analysis", "")[:250],
                    "suggestion": result.get("suggestion", "")[:100]
                }

            # 完全失败：把原始响应当analysis
            print(f"  ⚠️ 图表分析解析失败 ({chart_title})，使用原始响应兜底")
            print(f"     原始响应(前300): {response[:300]}")
            if response and len(response) > 20:
                return {"analysis": response[:200], "suggestion": ""}
        except Exception as e:
            print(f"  ❌ 图表分析生成异常 ({chart_title}): {e}")
        return {"analysis": "", "suggestion": ""}

    # 股票代码到名称的映射（扩展版）
    STOCK_CODE_TO_NAME = {
        "601857": "中国石油", "600028": "中国石化", "601088": "中国神华",
        "600519": "贵州茅台", "000858": "五粮液", "000568": "泸州老窖",
        "002304": "洋河股份", "600809": "山西汾酒", "000596": "古井贡酒",
        "601318": "中国平安", "600036": "招商银行", "601398": "工商银行",
        "601939": "建设银行", "601166": "兴业银行", "600030": "中信证券",
        "601628": "中国人寿", "601601": "中国太保",
        "300750": "宁德时代", "002594": "比亚迪", "002415": "海康威视",
        "688981": "中芯国际", "002230": "科大讯飞", "002371": "北方华创",
        "600276": "恒瑞医药", "603259": "药明康德", "300760": "迈瑞医疗",
        "600436": "片仔癀", "000661": "长春高新", "300015": "爱尔眼科",
        "000651": "格力电器", "000333": "美的集团", "600690": "海尔智家",
        "600887": "伊利股份", "603288": "海天味业", "300999": "金龙鱼",
        "601888": "中国中免", "002714": "牧原股份",
        "601012": "隆基绿能", "300274": "阳光电源", "600438": "通威股份",
        "002460": "赣锋锂业", "002466": "天齐锂业", "300014": "亿纬锂能",
        "000002": "万科A", "600048": "保利发展", "601668": "中国建筑",
        "600585": "海螺水泥", "600104": "上汽集团", "601633": "长城汽车",
        "600900": "长江电力", "601766": "中国中车", "000063": "中兴通讯",
        "000725": "京东方A", "002475": "立讯精密", "002352": "顺丰控股",
        "601919": "中远海控",
    }

    @classmethod
    def _get_stock_name(cls, code: str) -> str:
        """根据股票代码获取名称"""
        return cls.STOCK_CODE_TO_NAME.get(str(code), "")

    def _compute_technical_metrics(self, df: 'pd.DataFrame') -> Dict[str, Any]:
        """从价格数据计算各类技术指标"""
        import pandas as pd
        import numpy as np
        metrics = {}
        try:
            close = df['close'].values.astype(float)
            high = df['high'].values.astype(float)
            low = df['low'].values.astype(float)
            volume = df['volume'].values.astype(float)
            n = len(close)

            # ---- 均线 ----
            for period in [5, 10, 20, 60, 120]:
                if n >= period:
                    ma = pd.Series(close).rolling(period).mean().iloc[-1]
                    metrics[f"MA{period}"] = round(float(ma), 2)

            # ---- MACD ----
            if n >= 26:
                ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
                ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
                dif = ema12 - ema26
                dea = dif.ewm(span=9, adjust=False).mean()
                macd_bar = 2 * (dif - dea)
                metrics["MACD_DIF"] = round(float(dif.iloc[-1]), 3)
                metrics["MACD_DEA"] = round(float(dea.iloc[-1]), 3)
                metrics["MACD_BAR"] = round(float(macd_bar.iloc[-1]), 3)
                metrics["MACD_SIGNAL"] = "金叉(多头)" if dif.iloc[-1] > dea.iloc[-1] else "死叉(空头)"
                # 统计近20日交叉次数
                cross_count = 0
                for i in range(max(0, n - 20), n - 1):
                    if (dif.iloc[i] - dea.iloc[i]) * (dif.iloc[i + 1] - dea.iloc[i + 1]) < 0:
                        cross_count += 1
                metrics["MACD_CROSS_20D"] = cross_count

            # ---- RSI (14日) ----
            if n >= 15:
                delta = pd.Series(close).diff()
                gain = delta.where(delta > 0, 0.0)
                loss = (-delta).where(delta < 0, 0.0)
                avg_gain = gain.rolling(14).mean()
                avg_loss = loss.rolling(14).mean()
                rs = avg_gain / avg_loss.replace(0, np.nan)
                rsi = 100 - (100 / (1 + rs))
                metrics["RSI_14"] = round(float(rsi.iloc[-1]), 1)

            # ---- 布林带 (20日, 2σ) ----
            if n >= 20:
                ma20 = pd.Series(close).rolling(20).mean()
                std20 = pd.Series(close).rolling(20).std()
                metrics["BOLL_UPPER"] = round(float(ma20.iloc[-1] + 2 * std20.iloc[-1]), 2)
                metrics["BOLL_MID"] = round(float(ma20.iloc[-1]), 2)
                metrics["BOLL_LOWER"] = round(float(ma20.iloc[-1] - 2 * std20.iloc[-1]), 2)
                boll_width = (metrics["BOLL_UPPER"] - metrics["BOLL_LOWER"]) / metrics["BOLL_MID"] * 100
                metrics["BOLL_WIDTH_PCT"] = round(boll_width, 1)
                boll_pos = (close[-1] - metrics["BOLL_LOWER"]) / (metrics["BOLL_UPPER"] - metrics["BOLL_LOWER"]) * 100
                metrics["BOLL_POSITION"] = round(boll_pos, 0)

            # ---- 成交量 ----
            if n >= 5:
                avg_vol_5d = np.mean(volume[-5:])
                avg_vol_20d = np.mean(volume[-20:]) if n >= 20 else avg_vol_5d
                metrics["VOL_AVG_5D"] = round(float(avg_vol_5d), 0)
                metrics["VOL_AVG_20D"] = round(float(avg_vol_20d), 0)
                metrics["VOL_RATIO"] = round(float(avg_vol_5d / avg_vol_20d), 2) if avg_vol_20d > 0 else 1.0

            # ---- 价格位置 ----
            if n >= 60:
                high_60d = np.max(high[-60:])
                low_60d = np.min(low[-60:])
                metrics["HIGH_60D"] = round(float(high_60d), 2)
                metrics["LOW_60D"] = round(float(low_60d), 2)
                price_pos_60 = (close[-1] - low_60d) / (high_60d - low_60d) * 100 if high_60d != low_60d else 50
                metrics["PRICE_POS_60D"] = round(price_pos_60, 0)

            # ---- 历史极值 ----
            metrics["ALL_TIME_HIGH"] = round(float(np.max(high)), 2)
            metrics["ALL_TIME_LOW"] = round(float(np.min(low)), 2)

            # ---- 收益率统计 ----
            if n >= 2:
                daily_ret = np.diff(close) / close[:-1]
                metrics["RET_MEAN"] = round(float(np.mean(daily_ret)) * 100, 4)  # 百分比
                metrics["RET_STD_DAILY"] = round(float(np.std(daily_ret)) * 100, 2)  # 日波动率(%)
                metrics["RET_STD_ANNUAL"] = round(float(np.std(daily_ret)) * np.sqrt(252) * 100, 2)  # 年化(%)
                sharpe = np.mean(daily_ret) / np.std(daily_ret) * np.sqrt(252) if np.std(daily_ret) > 0 else 0
                metrics["SHARPE"] = round(float(sharpe), 2)
                metrics["WIN_RATE"] = round(float(np.sum(daily_ret > 0) / len(daily_ret)) * 100, 1)
                win_ret = daily_ret[daily_ret > 0]
                loss_ret = daily_ret[daily_ret < 0]
                metrics["WIN_AVG_RET"] = round(float(np.mean(win_ret)) * 100, 2) if len(win_ret) > 0 else 0
                metrics["LOSS_AVG_RET"] = round(float(np.mean(loss_ret)) * 100, 2) if len(loss_ret) > 0 else 0
                metrics["SKEWNESS"] = round(float(pd.Series(daily_ret).skew()), 2)
                metrics["KURTOSIS"] = round(float(pd.Series(daily_ret).kurtosis()), 2)
                # 最大回撤
                cummax = np.maximum.accumulate(close)
                drawdowns = (close - cummax) / cummax
                metrics["MAX_DRAWDOWN"] = round(float(np.min(drawdowns)) * 100, 2)
                max_dd_idx = np.argmin(drawdowns)
                # 找回撤开始位置
                dd_start_idx = np.argmax(close[:max_dd_idx + 1]) if max_dd_idx > 0 else 0
                metrics["MAX_DD_START_IDX"] = int(dd_start_idx)
                metrics["MAX_DD_END_IDX"] = int(max_dd_idx)
                # 当前63日波动率
                if n >= 63:
                    recent_ret = daily_ret[-63:]
                    metrics["VOL_63D"] = round(float(np.std(recent_ret)) * np.sqrt(252) * 100, 1)

                # ---- 总涨跌幅 ----
                total_return = (close[-1] / close[0] - 1) * 100
                metrics["TOTAL_RETURN"] = round(float(total_return), 2)
                metrics["ANNUAL_RETURN"] = round(float(total_return) / (n / 252), 2) if n > 0 else 0

                # ---- 5日自相关性 ----
                if n > 5:
                    autocorr_5 = pd.Series(daily_ret).autocorr(lag=5)
                    metrics["AUTOCORR_5"] = round(float(autocorr_5), 3) if not np.isnan(autocorr_5) else 0

                # ---- 历史波动率分位数 ----
                if n >= 63:
                    rolling_vol = pd.Series(daily_ret).rolling(63).std() * np.sqrt(252) * 100
                    vol_percentile = (rolling_vol.iloc[-1] - rolling_vol.min()) / (rolling_vol.max() - rolling_vol.min()) * 100
                    metrics["VOL_PERCENTILE"] = round(float(vol_percentile), 1)

        except Exception as e:
            print(f"[METRICS] 技术指标计算异常: {e}")
            metrics["_error"] = str(e)
        return metrics

    def _compute_phased_analysis(self, df: 'pd.DataFrame') -> List[Dict[str, Any]]:
        """将数据按时间等分为4个阶段进行分析"""
        import pandas as pd
        import numpy as np
        phases = []
        n = len(df)
        if n < 20:
            return phases
        phase_size = n // 4
        for i in range(4):
            start_idx = i * phase_size
            end_idx = (i + 1) * phase_size - 1 if i < 3 else n - 1
            chunk = df.iloc[start_idx:end_idx + 1]
            if len(chunk) < 5:
                continue
            close = chunk['close'].values.astype(float)
            open_price = close[0]
            close_price = close[-1]
            chg = (close_price / open_price - 1) * 100
            daily_ret = np.diff(close) / close[:-1]
            annual_vol = float(np.std(daily_ret)) * np.sqrt(252) * 100
            cummax = np.maximum.accumulate(close)
            dd = float(np.min((close - cummax) / cummax)) * 100
            high_price = float(np.max(chunk['high'].values))
            low_price = float(np.min(chunk['low'].values))
            # 趋势判断
            if chg > 5:
                trend = "强势上涨"
            elif chg > 0:
                trend = "温和上涨"
            elif chg > -5:
                trend = "横盘整理"
            elif chg > -15:
                trend = "持续下跌"
            else:
                trend = "大幅下跌"
            try:
                start_date = str(chunk.index[0])[:10] if hasattr(chunk.index[0], 'strftime') else str(chunk.index[0])[:10]
                end_date = str(chunk.index[-1])[:10] if hasattr(chunk.index[-1], 'strftime') else str(chunk.index[-1])[:10]
            except Exception:
                start_date = f"阶段{i+1}开始"
                end_date = f"阶段{i+1}结束"
            phases.append({
                "phase": i + 1,
                "start_date": start_date,
                "end_date": end_date,
                "days": len(chunk),
                "open": round(float(open_price), 2),
                "close": round(float(close_price), 2),
                "change_pct": round(float(chg), 2),
                "annual_vol": round(annual_vol, 1),
                "max_drawdown": round(dd, 2),
                "high": round(high_price, 2),
                "low": round(low_price, 2),
                "trend": trend,
            })
        return phases

    def _fetch_tushare_enrichment(self, symbol: str, start_date: str, end_date: str) -> str:
        """从tushare获取深度分析所需的补充数据：PE/PB、资金流向、融资融券等。
        返回格式化的文本块，失败时返回空字符串。"""
        import os as _os
        parts = []
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = _os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            return ""

        ts_code = _normalize_symbol(symbol).zfill(6)
        if ts_code.startswith(('6', '9')):
            ts_code += ".SH"
        elif ts_code.startswith(('0', '3', '2')):
            ts_code += ".SZ"
        else:
            ts_code += ".SH"

        try:
            import tushare as ts
            ts.set_token(token)
            pro = ts.pro_api()
        except Exception:
            return ""

        # 1. 每日指标：PE、PB、市值、换手率
        try:
            df_basic = _retry_http_call(
                pro.daily_basic, ts_code=ts_code, start_date=start_date, end_date=end_date,
                fields='trade_date,pe,pe_ttm,pb,total_mv,turnover_rate,volume_ratio')
            if df_basic is not None and not df_basic.empty:
                df_basic = df_basic.sort_values('trade_date')
                latest = df_basic.iloc[-1]
                pe_vals = df_basic['pe'].dropna()
                pb_vals = df_basic['pb'].dropna()
                parts.append("【估值数据(来自tushare daily_basic)】")
                parts.append(f"最新PE: {latest.get('pe','N/A')} | PE_TTM: {latest.get('pe_ttm','N/A')} | PB: {latest.get('pb','N/A')}")
                if len(pe_vals) > 1:
                    pe_high = float(pe_vals.max())
                    pe_low = float(pe_vals.min())
                    pe_latest = float(pe_vals.iloc[-1])
                    pe_pct = (pe_latest - pe_low) / (pe_high - pe_low) * 100 if pe_high > pe_low else 50
                    parts.append(f"PE区间: 最高{pe_high:.1f} / 最低{pe_low:.1f} | 当前PE分位: {pe_pct:.0f}%（近{len(pe_vals)}个交易日）")
                if len(pb_vals) > 1:
                    pb_high = float(pb_vals.max())
                    pb_low = float(pb_vals.min())
                    pb_latest = float(pb_vals.iloc[-1])
                    pb_pct = (pb_latest - pb_low) / (pb_high - pb_low) * 100 if pb_high > pb_low else 50
                    parts.append(f"PB区间: 最高{pb_high:.2f} / 最低{pb_low:.2f} | 当前PB分位: {pb_pct:.0f}%")
                parts.append(f"最新总市值: {latest.get('total_mv','N/A')}万元 | 换手率: {latest.get('turnover_rate','N/A')}% | 量比: {latest.get('volume_ratio','N/A')}")
            else:
                parts.append("【估值数据】tushare daily_basic 无数据（可能接口权限不足）")
        except Exception as e:
            parts.append(f"【估值数据】获取失败: {str(e)[:80]}")

        # 2. 个股资金流向
        try:
            df_mf = _retry_http_call(pro.moneyflow, ts_code=ts_code, start_date=start_date, end_date=end_date)
            if df_mf is not None and not df_mf.empty:
                df_mf = df_mf.sort_values('trade_date')
                recent = df_mf.tail(20)
                total_net = float(recent['buy_elg_amount'].sum() - recent['sell_elg_amount'].sum()) if 'buy_elg_amount' in recent.columns else 0
                # 统计净流入/流出天数
                if 'buy_elg_amount' in recent.columns and 'sell_elg_amount' in recent.columns:
                    inflow_days = int((recent['buy_elg_amount'] > recent['sell_elg_amount']).sum())
                    outflow_days = len(recent) - inflow_days
                    parts.append("【资金流向(近20日主力资金，来自tushare moneyflow)】")
                    parts.append(f"主力净流入天数: {inflow_days} | 净流出天数: {outflow_days}")
                    total_main_net = float((recent['buy_elg_amount'] - recent['sell_elg_amount']).sum())
                    direction = "净流入" if total_main_net > 0 else "净流出"
                    parts.append(f"近20日超大单累计: {direction} {abs(total_main_net)/10000:.1f}万元")
                # 最近5天详情
                last5 = df_mf.tail(5)
                mf_lines = []
                for _, row in last5.iterrows():
                    dt = str(row.get('trade_date', ''))
                    net = (float(row.get('buy_elg_amount', 0)) - float(row.get('sell_elg_amount', 0))) / 10000
                    mf_lines.append(f"  {dt}: 主力净{'流入' if net >= 0 else '流出'} {abs(net):.1f}万元")
                if mf_lines:
                    parts.append("近5日主力资金明细:")
                    parts.extend(mf_lines)
            else:
                parts.append("【资金流向】tushare moneyflow 无数据（可能接口权限不足）")
        except Exception as e:
            parts.append(f"【资金流向】获取失败: {str(e)[:80]}")

        # 3. 融资融券
        try:
            df_margin = _retry_http_call(pro.margin_detail, ts_code=ts_code, start_date=start_date, end_date=end_date)
            if df_margin is not None and not df_margin.empty:
                df_margin = df_margin.sort_values('trade_date')
                latest_m = df_margin.iloc[-1]
                parts.append("【融资融券数据(来自tushare margin_detail)】")
                parts.append(f"最新融资余额: {latest_m.get('rzye','N/A')}万元 | 融券余额: {latest_m.get('rqye','N/A')}万元")
                if len(df_margin) > 5:
                    rzye = df_margin['rzye'].dropna().astype(float)
                    if len(rzye) > 1:
                        rzye_chg = (float(rzye.iloc[-1]) / float(rzye.iloc[-2]) - 1) * 100
                        parts.append(f"融资余额近期变化: {rzye_chg:+.1f}%")
                    # 融资余额趋势
                    rzye_first = float(rzye.iloc[0])
                    rzye_last = float(rzye.iloc[-1])
                    if rzye_first > 0:
                        rzye_trend = (rzye_last / rzye_first - 1) * 100
                        parts.append(f"区间融资余额趋势: {rzye_trend:+.1f}% ({'增加' if rzye_trend > 0 else '减少'})")
            else:
                parts.append("【融资融券】tushare margin_detail 无数据（可能接口权限不足）")
        except Exception as e:
            parts.append(f"【融资融券】获取失败: {str(e)[:80]}")

        # 4. 期权隐含波动率与情绪指标
        try:
            # 先查是否有该标的的个股期权合约（上交所个股期权试点）
            df_opt_basic = _retry_http_call(
                pro.opt_basic, exchange='SSE', fields='ts_code,name,exercise_price,maturity_date,call_put')
            if df_opt_basic is not None and not df_opt_basic.empty:
                # 筛选与该股票相关的期权（通过合约名称匹配股票简称）
                stock_name = self._get_stock_name(symbol)
                if stock_name:
                    opt_filter = df_opt_basic[df_opt_basic['name'].str.contains(
                        stock_name, na=False, regex=False)]
                else:
                    opt_filter = pd.DataFrame()
                # 如果按名称找不到，尝试按 ts_code 前缀匹配（上交所个股期权代码格式）
                if opt_filter.empty:
                    opt_filter = df_opt_basic

                # 进一步筛选：只保留未到期且与当前日期相关的合约
                today_str = datetime.now().strftime('%Y%m%d')
                opt_filter = opt_filter[opt_filter['maturity_date'] >= today_str]

                if not opt_filter.empty:
                    opt_count = len(opt_filter)
                    near_dates = sorted(opt_filter['maturity_date'].unique())[:4]
                    calls = opt_filter[opt_filter['call_put'] == 'C']
                    puts = opt_filter[opt_filter['call_put'] == 'P']
                    atm_strike = sorted(opt_filter['exercise_price'].unique())
                    parts.append("【期权数据(来自tushare opt_basic)】")
                    parts.append(f"可用个股期权合约数: {opt_count} (认购{len(calls)} / 认沽{len(puts)})")
                    parts.append(f"最近到期月份: {', '.join(str(d) for d in near_dates)}")
                    if atm_strike:
                        parts.append(f"行权价范围: {atm_strike[0]} ~ {atm_strike[-1]}")

                    # 尝试获取期权日线行情（需要2000积分以上）
                    try:
                        sample_contracts = opt_filter['ts_code'].head(20).tolist()
                        df_opt_daily = _retry_http_call(
                            pro.opt_daily, ts_code=','.join(sample_contracts),
                            start_date=start_date, end_date=end_date)
                        if df_opt_daily is not None and not df_opt_daily.empty:
                            df_opt_daily = df_opt_daily.sort_values(['ts_code', 'trade_date'])
                            latest_opt = df_opt_daily.drop_duplicates('ts_code', keep='last')
                            avg_close = float(latest_opt['close'].mean())
                            total_vol = int(latest_opt['vol'].sum())
                            total_oi = int(latest_opt['oi'].sum()) if 'oi' in latest_opt.columns else 0
                            parts.append("【期权行情(来自tushare opt_daily)】")
                            parts.append(f"样本合约最新均价: {avg_close:.4f} | 总成交量: {total_vol}手 | 总持仓: {total_oi}手")

                            # 简单隐含波动率估算：用近月平值期权价格反推
                            near_expiry = near_dates[0] if near_dates else today_str
                            days_to_expiry = max(1, (datetime.strptime(str(near_expiry), '%Y%m%d') - datetime.now()).days)
                            t = days_to_expiry / 365.0
                            # 取最接近平值的认购/认沽合约
                            if calls is not None and not calls.empty:
                                atm_calls = calls.iloc[
                                    (calls['exercise_price'] - atm_strike[len(atm_strike)//2]).abs().argsort()[:2]]
                                atm_call_codes = atm_calls['ts_code'].tolist()
                                atm_call_data = latest_opt[latest_opt['ts_code'].isin(atm_call_codes)]
                                if not atm_call_data.empty:
                                    opt_price = float(atm_call_data['close'].mean())
                                    strike = float(atm_calls['exercise_price'].mean())
                                    # 用BS公式反推隐含波动率（简化：假设无风险利率2%，标的价格接近行权价）
                                    parts.append(f"近月平值认购均价: {opt_price:.4f} | 行权价: {strike:.2f} | 距到期: {days_to_expiry}天")
                                    parts.append(f"（注：隐含波动率精确计算需标的现价，此处展示期权市场原始数据供LLM分析）")
                    except Exception as e_opt_daily:
                        msg = str(e_opt_daily)[:80]
                        if '权限' in msg or 'permission' in msg.lower():
                            parts.append("【期权行情】tushare opt_daily 权限不足（需2000积分以上）")
                        else:
                            parts.append(f"【期权行情】获取失败: {msg}")
                else:
                    parts.append("【期权数据】该标的暂无可用的未到期个股期权合约")
            else:
                parts.append("【期权数据】tushare opt_basic 无数据（可能接口权限不足）")
        except Exception as e:
            msg = str(e)[:80]
            if '权限' in msg or 'permission' in msg.lower():
                parts.append("【期权数据】tushare opt 接口权限不足（opt_basic为免费接口，opt_daily需2000积分）")
            else:
                parts.append(f"【期权数据】获取失败: {msg}")

        return "\n".join(parts) if parts else ""

    def _fetch_stock_news(self, symbol: str) -> str:
        """获取个股相关新闻：优先 tushare，回退 akshare，最终回退东方财富搜索API"""
        import os as _os
        import json as _json
        parts = []
        got_news = False

        # ---- 优先: tushare get_latest_news ----
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = _os.environ.get("TUSHARE_TOKEN", "")
        if token:
            try:
                import tushare as ts
                import io as _io
                import contextlib as _cl
                ts.set_token(token)
                # 拦截 tushare 内部 eval() 失败时的 print 输出，避免污染日志
                _tushare_capture = _io.StringIO()
                with _cl.redirect_stdout(_tushare_capture), _cl.redirect_stderr(_tushare_capture):
                    df = _retry_http_call(ts.get_latest_news, top=80, show_content=False)
                _tushare_err = _tushare_capture.getvalue().strip()
                if _tushare_err and df is None:
                    parts.append(f"【tushare新闻】{_tushare_err[:80]}")
                if df is not None and not df.empty:
                    code6 = _normalize_symbol(symbol).zfill(6)
                    title_col = None
                    for c in df.columns:
                        if 'title' in c.lower():
                            title_col = c
                    if title_col:
                        keyword_matches = df[df[title_col].astype(str).str.contains(
                            code6, na=False, regex=False)]
                        if keyword_matches.empty:
                            stock_name = self._get_stock_name(symbol)
                            if stock_name and len(stock_name) > 1:
                                keyword_matches = df[df[title_col].astype(str).str.contains(
                                    stock_name, na=False, regex=False)]
                        recent = keyword_matches.head(15) if not keyword_matches.empty else df.head(10)
                        parts.append("【个股新闻(来自tushare)】")
                        for _, row in recent.iterrows():
                            title = str(row.get(title_col, ''))
                            time_col = next((c for c in df.columns if 'time' in c.lower()), None)
                            dt = str(row.get(time_col, '') if time_col else '')[:10]
                            if title and len(title) > 5:
                                parts.append(f"  [{dt}] {str(title)[:120]}")
                        got_news = True
            except Exception as e:
                parts.append(f"【tushare新闻】获取失败: {str(e)[:60]}")

        # ---- 回退: akshare stock_news_em ----
        if not got_news:
            try:
                import pandas as _pd
                # 解决 akshare 与 pyarrow 的 　 正则兼容性问题
                _old_infer = getattr(_pd.options.future, 'infer_string', None)
                if _old_infer is not None:
                    _pd.options.future.infer_string = False
                try:
                    import akshare as ak
                    df = ak.stock_news_em(symbol=symbol)
                finally:
                    if _old_infer is not None:
                        _pd.options.future.infer_string = _old_infer
                if df is not None and not df.empty:
                    recent = df.head(15)
                    parts.append("【个股新闻(近15条，来自东方财富)】")
                    for _, row in recent.iterrows():
                        title = str(row.get('title', '')) if 'title' in row else str(row.iloc[1]) if len(row) > 1 else ''
                        dt = str(row.get('datetime', '')) if 'datetime' in row else str(row.iloc[0]) if len(row) > 0 else ''
                        if title and len(title) > 5:
                            parts.append(f"  [{str(dt)[:10]}] {str(title)[:120]}")
                    got_news = True
                else:
                    parts.append("【个股新闻】暂无相关新闻数据")
            except Exception as e:
                parts.append(f"【akshare新闻】获取失败: {str(e)[:80]}")

        # ---- 最终回退: 东方财富搜索API ----
        if not got_news:
            try:
                import urllib.request as _ur
                import json as _json
                inner_param = _json.dumps({
                    "uid": "",
                    "keyword": symbol,
                    "type": ["cmsArticleWebOld"],
                    "client": "web",
                    "clientType": "web",
                    "clientVersion": "curr",
                    "param": {
                        "cmsArticleWebOld": {
                            "searchScope": "default",
                            "sort": "default",
                            "pageIndex": 1,
                            "pageSize": 15,
                            "preTag": "<em>",
                            "postTag": "</em>",
                        }
                    },
                }, ensure_ascii=False)
                import time as _time
                cb = f"jQuery{int(_time.time() * 1000)}"
                url = (
                    f"https://search-api-web.eastmoney.com/search/jsonp"
                    f"?cb={cb}&param={_ur.quote(inner_param)}&_={int(_time.time() * 1000)}"
                )
                req = _ur.Request(url, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Referer': f'https://so.eastmoney.com/news/s?keyword={symbol}',
                })
                with _ur.urlopen(req, timeout=15) as resp:
                    raw = resp.read().decode('utf-8', errors='replace')
                # 解析 JSONP: jQuery123456(...)
                json_str = raw[raw.index('(') + 1:raw.rindex(')')]
                data = _json.loads(json_str)
                items = data.get('result', {}).get('cmsArticleWebOld', [])
                if items:
                    parts.append("【个股新闻(来自东方财富搜索)】")
                    for item in items[:15]:
                        title = item.get('title', '')
                        title = title.replace('<em>', '').replace('</em>', '')
                        dt = item.get('date', '')[:10]
                        if title and len(title) > 5:
                            parts.append(f"  [{dt}] {str(title)[:120]}")
                    got_news = True
                else:
                    parts.append("【个股新闻】暂无相关新闻数据")
            except Exception as e:
                parts.append(f"【东方财富搜索】获取失败: {str(e)[:80]}")

        return "\n".join(parts) if parts else ""

    def _generate_company_overview(self, stock_code: str, stock_name: str,
                                    price_info: str, tech_metrics: dict,
                                    enrichment_text: str) -> str:
        """生成约300字的公司概况介绍"""
        display = stock_name or stock_code
        # 获取行业/公司信息：优先 tushare stock_basic，回退 akshare
        industry_info = ""
        got_info = False
        try:
            import os as _os
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = _os.environ.get("TUSHARE_TOKEN", "")
        if token:
            try:
                import tushare as ts
                ts.set_token(token)
                pro = ts.pro_api()
                ts_code = _normalize_symbol(stock_code).zfill(6)
                if ts_code.startswith(('6', '9')):
                    ts_code += ".SH"
                elif ts_code.startswith(('0', '3', '2')):
                    ts_code += ".SZ"
                else:
                    ts_code += ".SH"
                df_info = _retry_http_call(
                    pro.stock_basic, ts_code=ts_code,
                    fields='ts_code,name,industry,area,list_date')
                if df_info is not None and not df_info.empty:
                    row = df_info.iloc[0]
                    industry_info = f"所属行业：{row.get('industry', '未知')}；"
                    industry_info += f"地区：{row.get('area', '未知')}；"
                    industry_info += f"上市日期：{row.get('list_date', '未知')}。"
                    got_info = True
                    print(f"[OVERVIEW] tushare stock_basic 已获取: {row.get('name','')} {row.get('industry','')}")
            except Exception as e:
                print(f"[OVERVIEW] tushare stock_basic 失败: {str(e)[:60]}")

        # 回退: akshare
        if not got_info:
            try:
                import akshare as ak
                df_info = ak.stock_individual_info_em(symbol=stock_code)
                if df_info is not None and not df_info.empty:
                    info_dict = dict(zip(df_info['item'], df_info['value']))
                    industry_info = f"所属行业：{info_dict.get('industry', '未知')}；"
                    industry_info += f"总市值：{info_dict.get('total_market_value', '未知')}；"
                    industry_info += f"上市时间：{info_dict.get('listing_date', '未知')}。"
            except Exception:
                pass

        prompt = f"""请基于以下信息，为{display}（{stock_code}）撰写一段约300字的公司概况介绍。

{industry_info}

【股价概况】
{price_info}

【补充数据】
{enrichment_text[:1500] if enrichment_text else '无额外数据'}

【撰写要求】
1. 简要介绍公司主营业务与行业地位（约50字）
2. 描述公司在所属行业中的竞争优势与特点（约80字）
3. 概述近年经营表现与市场关注度（约80字）
4. 分析当前估值水平与投资关注要点（约90字）
5. 语言风格：专业客观，类似券商研报风格
6. 如无具体数据，可基于A股同行业公司的普遍情况合理推断
7. 纯文本输出，不要标题，不要编号"""

        try:
            overview = self.llm_client.chat([
                {"role": "system", "content": "你是资深A股研究分析师，擅长撰写专业的公司概况介绍。输出简洁、客观、有深度。"},
                {"role": "user", "content": prompt}
            ], temperature=0.3, max_tokens=800).strip()
            if overview:
                print(f"[OVERVIEW] 公司概况已生成 ({len(overview)} 字符)")
                return overview
        except Exception as e:
            print(f"[WARN] 公司概况生成失败: {e}")

        # 降级：生成一个基础描述
        fallback = f"{display}（{stock_code}）是A股市场的重要上市公司。"
        if industry_info:
            fallback += industry_info
        fallback += (
            "公司作为所属行业的代表性企业，其股价表现受到市场广泛关注。"
            "从公开市场数据来看，该股在分析区间内展现了A股标的典型的波动特征。"
            "投资者在关注该公司时，应综合考虑宏观经济环境、行业政策变化、公司基本面及技术面等多维度因素。"
        )
        return fallback

    def _build_report_from_context(self, step_descriptions: Dict[int, str]) -> Dict[str, Any]:
        """从 self.context 中收集所有分析结果，动态构建富文本报告结构"""
        import pandas as pd
        import numpy as np

        ctx = self.context
        stock_code = ""
        stock_name = ""
        price_data = None  # 原始股价DataFrame
        price_info = ""
        stats_info = ""
        returns_info = ""
        all_charts = []
        date_range = ""
        data_source = ""
        generic_data_info = ""

        stock_data_found = False
        stats_data_found = False
        returns_data_found = False
        generic_data_found = False
        seen_chart_types = set()

        # ---- 步骤1: 从context扫描所有数据 ----
        for ctx_key, ctx_val in ctx.items():
            if not isinstance(ctx_val, dict):
                continue
            inner = ctx_val.get("result", ctx_val) if "result" in ctx_val else ctx_val
            data = inner.get("data") if isinstance(inner, dict) else None

            # 收益率数据
            if not returns_data_found and data is not None and isinstance(data, pd.DataFrame) and not data.empty and "return" in data.columns:
                rets = data["return"].dropna()
                if len(rets) > 0:
                    ret_mean = rets.mean()
                    ret_std = rets.std()
                    sharpe = ret_mean / ret_std * (252 ** 0.5) if ret_std > 0 else 0
                    returns_info = (
                        f"日收益率均值: {ret_mean*100:.4f}% | 日波动率: {ret_std*100:.2f}%\n"
                        f"年化波动率: {ret_std*np.sqrt(252)*100:.2f}% | 年化夏普比率: {sharpe:.2f}\n"
                        f"正收益天数: {(rets > 0).sum()} | 负收益天数: {(rets < 0).sum()} | 胜率: {(rets > 0).sum()/len(rets)*100:.1f}%"
                    )
                    returns_data_found = True

            # 股票价格数据 (OHLCV)
            if not stock_data_found and isinstance(data, pd.DataFrame) and not data.empty \
                    and "close" in data.columns and "high" in data.columns:
                price_data = data.copy()
                stock_code = str(inner.get("symbol", stock_code or ""))
                stock_name = self._get_stock_name(stock_code)
                src = inner.get("source", "")
                if src:
                    data_source = src
                dr = inner.get("date_range", ("", ""))
                if isinstance(dr, tuple) and len(dr) == 2:
                    date_range = f"{dr[0]} 至 {dr[1]}"
                close = pd.to_numeric(data['close'], errors='coerce').values
                close = close[~np.isnan(close)]
                if len(close) < 2:
                    price_info = f"价格数据不足（有效数据点: {len(close)}）"
                else:
                    high_vals = pd.to_numeric(data['high'], errors='coerce').values
                    low_vals = pd.to_numeric(data['low'], errors='coerce').values
                    high_vals = high_vals[~np.isnan(high_vals)]
                    low_vals = low_vals[~np.isnan(low_vals)]
                    price_info = (
                        f"最新收盘价: {close[-1]:.2f} 元 | 期初: {close[0]:.2f} 元\n"
                        f"涨跌幅: {(close[-1]/close[0]-1)*100:+.2f}% | "
                        f"最高: {np.max(high_vals):.2f} 元 | 最低: {np.min(low_vals):.2f} 元\n"
                        f"交易日数: {len(data)} 天"
                    )
                stock_data_found = True

            # 通用数据
            if not generic_data_found and isinstance(data, (pd.DataFrame, pd.Series)) \
                    and not data.empty \
                    and not ("close" in data.columns and "high" in data.columns) \
                    and not ("return" in data.columns):
                if isinstance(data, pd.Series):
                    data = data.to_frame()
                numeric_cols = data.select_dtypes(include=['number']).columns.tolist()
                generic_data_info = f"数据规模: {data.shape[0]}x{data.shape[1]} | 数值列: {', '.join(numeric_cols[:10])}"
                generic_data_found = True

            # 描述性统计
            if not stats_data_found:
                stats = inner.get("statistics", {}) if isinstance(inner, dict) else {}
                if stats:
                    close_stats = stats.get("close", {})
                    if close_stats:
                        stats_info = (
                            f"收盘价 | 均值:{close_stats.get('mean',0):.2f} "
                            f"中位数:{close_stats.get('median',0):.2f} "
                            f"标准差:{close_stats.get('std',0):.2f}\n"
                            f"偏度:{close_stats.get('skewness',0):.2f} "
                            f"峰度:{close_stats.get('kurtosis',0):.2f} "
                            f"最小:{close_stats.get('min',0):.2f} 最大:{close_stats.get('max',0):.2f}"
                        )
                    stats_data_found = True

            # 图表
            img = inner.get("image_base64", "") if isinstance(inner, dict) else ""
            chart_title = inner.get("title", "") if isinstance(inner, dict) else ""
            chart_type = inner.get("type", "chart") if isinstance(inner, dict) else "chart"
            if img and chart_type not in seen_chart_types:
                all_charts.append({"title": chart_title or f"图表{len(all_charts)+1}",
                                   "type": chart_type, "image_base64": img})
                seen_chart_types.add(chart_type)

        # ---- 步骤2: 计算技术指标 ----
        tech_metrics = {}
        phased_data = []
        if price_data is not None and not price_data.empty:
            tech_metrics = self._compute_technical_metrics(price_data)
            phased_data = self._compute_phased_analysis(price_data)
            print(f"[METRICS] 技术指标计算完成: {len(tech_metrics)} 项")
            print(f"[PHASES] 阶段分析: {len(phased_data)} 个阶段")

        # ---- 步骤3: 对图表生成分析 ----
        if self.llm_client and all_charts:
            print(f"[ANALYZE] 正在为 {len(all_charts)} 张图表生成分析...")
            for chart in all_charts:
                try:
                    analysis_result = self._generate_chart_analysis(
                        chart_type=chart.get("type", "chart"),
                        chart_title=chart.get("title", ""),
                        stock_code=stock_code,
                        price_info=price_info,
                        stats_info=stats_info,
                        returns_info=returns_info,
                        generic_data_info=generic_data_info,
                    )
                    chart["analysis"] = analysis_result.get("analysis", "")
                    chart["suggestion"] = analysis_result.get("suggestion", "")
                except Exception as e:
                    print(f"  ❌ 图表分析失败 ({chart.get('title', '?')[:30]}): {e}")
                    chart["analysis"] = ""
                    chart["suggestion"] = ""

        # ---- 步骤4: 研报模式检测 ----
        research = ctx.get("_research_analysis", {})
        has_research = bool(research and research.get("core_thesis"))

        # ---- 步骤5: LLM综合摘要 ----
        ai_summary = ""
        if self.llm_client and price_data is not None and not price_data.empty:
            try:
                # 准备技术指标文本
                tech_lines = []
                if tech_metrics:
                    ma_keys = [k for k in sorted(tech_metrics) if k.startswith("MA") and k[2:].isdigit()]
                    if ma_keys:
                        ma_str = " | ".join(f"{k}:{tech_metrics[k]}" for k in ma_keys)
                        tech_lines.append(f"均线: {ma_str}")
                    if "MACD_DIF" in tech_metrics:
                        tech_lines.append(f"MACD: DIF={tech_metrics.get('MACD_DIF','?')} "
                                         f"DEA={tech_metrics.get('MACD_DEA','?')} "
                                         f"柱={tech_metrics.get('MACD_BAR','?')} "
                                         f"信号={tech_metrics.get('MACD_SIGNAL','?')}")
                    if "RSI_14" in tech_metrics:
                        tech_lines.append(f"RSI(14): {tech_metrics['RSI_14']}")
                    if "BOLL_MID" in tech_metrics:
                        tech_lines.append(f"布林带: 上={tech_metrics.get('BOLL_UPPER','?')} "
                                         f"中={tech_metrics.get('BOLL_MID','?')} "
                                         f"下={tech_metrics.get('BOLL_LOWER','?')} "
                                         f"带宽={tech_metrics.get('BOLL_WIDTH_PCT','?')}%")
                    tech_lines.append(f"年化波动率: {tech_metrics.get('RET_STD_ANNUAL','?')}%")
                    tech_lines.append(f"最大回撤: {tech_metrics.get('MAX_DRAWDOWN','?')}%")
                    tech_lines.append(f"胜率: {tech_metrics.get('WIN_RATE','?')}% | "
                                     f"夏普比率: {tech_metrics.get('SHARPE','?')}")
                    tech_lines.append(f"总涨跌幅: {tech_metrics.get('TOTAL_RETURN','?')}% | "
                                     f"年化收益率: {tech_metrics.get('ANNUAL_RETURN','?')}%")

                # 阶段分析文本
                phase_lines = []
                for p in phased_data:
                    phase_lines.append(
                        f"第{p['phase']}阶段({p['start_date']}~{p['end_date']}): "
                        f"涨跌{p['change_pct']:+.2f}% 波动率{p['annual_vol']:.1f}% "
                        f"最大回撤{p['max_drawdown']:.2f}% [{p['trend']}]"
                    )

                display_name = stock_name or stock_code
                summary_prompt = f"""你是资深A股金融分析师。请基于以下数据对{display_name}({stock_code})进行全面分析，撰写一份专业的研究报告摘要。

【价格数据】
{price_info}

【技术指标】
{chr(10).join(tech_lines) if tech_lines else '暂缺'}

【阶段表现】
{chr(10).join(phase_lines) if phase_lines else '暂缺'}

【分析要求】
请撰写一份约600字的综合摘要，包含：
1. 整体表现概述：累计涨跌幅、年化收益、波动率水平
2. 技术面研判：均线排列、MACD信号、RSI区域、布林带位置、趋势判断
3. 风险特征：最大回撤幅度与持续时间、波动率历史分位、偏度与峰度含义
4. 阶段特征：各阶段表现差异，最佳和最差阶段
5. 综合评估：用1-5分制对趋势、技术信号、估值位置、成交量、波动率、风险收益比等维度打分
6. 核心结论：一句话总结投资价值

用专业分析师口吻，引用具体数据。末尾标注「以上分析基于历史数据，不构成投资建议。」"""

                ai_summary = self.llm_client.chat([
                    {"role": "system", "content": "你是资深金融分析师，擅长A股技术面分析。用专业中文撰写报告摘要，约600字。"},
                    {"role": "user", "content": summary_prompt}
                ], temperature=0.4, max_tokens=3000).strip()
                print(f"[SUMMARY] AI综合摘要已生成 ({len(ai_summary)} 字符)")

                # ---- 步骤5.5: 生成多维度深度分析（PPT用，分多个维度展开） ----
                deep_analysis = ""
                enrichment_text = ""  # 确保变量始终有定义
                try:
                    # 从tushare获取补充数据：PE/PB分位、资金流向、融资融券
                    start_d = price_data.index[0].strftime('%Y%m%d') if hasattr(price_data.index[0], 'strftime') else str(price_data.index[0])[:10].replace('-', '')
                    end_d = price_data.index[-1].strftime('%Y%m%d') if hasattr(price_data.index[-1], 'strftime') else str(price_data.index[-1])[:10].replace('-', '')
                    enrichment_text = self._fetch_tushare_enrichment(stock_code, start_d, end_d)
                    if enrichment_text:
                        print(f"[ENRICH] tushare补充数据已获取 ({len(enrichment_text)} 字符)")
                    else:
                        print("[ENRICH] tushare补充数据不可用（未配置token或接口权限不足）")

                    deep_prompt = f"""你是资深A股金融分析师。请基于以下数据对{display_name}({stock_code})进行深度多维度分析。

【价格数据】
{price_info}

【技术指标】
{chr(10).join(tech_lines) if tech_lines else '暂缺'}

【阶段表现】
{chr(10).join(phase_lines) if phase_lines else '暂缺'}

【tushare补充数据】
{enrichment_text if enrichment_text else 'tushare数据不可用，以下维度请结合公开信息与行业常识合理推断并标注"[数据受限]"'}

【分析要求】从以下7个维度展开深度分析，每维度150-250字。优先引用上述tushare补充数据中的具体数字（PE分位、资金流向、融资余额等）。只有tushare未覆盖的数据才标注"[数据受限]"。

一、资金面与主力行为分析
- 主力资金动向：引用tushare资金流向数据中的主力净流入/流出天数和金额
- 融资融券余额变化：引用融资余额趋势和近期变化百分比
- 综合资金面判断：结合股价走势判断主力是吸筹、派发还是观望

二、估值与股息维度的动态比较
- 历史估值分位：引用PE/PB分位数据，分析当前估值在历史区间的位置
- 估值修复空间：对比PE中位数与当前PE，判断低估/高估程度
- 股息率与国债收益率对比：如无股息率数据可合理推断

三、关键支撑/阻力的技术细化
- 均线系统：引用具体均线数值，分析多头/空头排列形态
- 布林带位置：分析股价在布林带中的位置和带宽含义
- 背离信号：结合RSI与价格走势判断是否有背离
- 密集成交区与量价异常：结合换手率和成交量变化

四、基本面与行业政策的交叉验证
- 市值与换手率：引用总市值和换手率数据，判断市场关注度
- 行业属性分析：结合个股所属行业分析核心驱动因素
- 政策敏感点：行业政策变化对估值的潜在影响

五、市场环境与风格轮动
- 量比分析：引用量比数据判断当前交投活跃度
- 风格适配：结合市值规模和估值水平判断当前市场风格下的相对优势
- 机构行为推断：从资金流向数据推断机构配置意愿

六、情景分析与交易应对计划
- 乐观情景：突破布林上轨后的目标价区域
- 中性情景：在MA20与布林上轨间震荡的波段策略
- 悲观情景：跌破MA60的止损方案与下方支撑位
- 仓位建议：基于当前RSI和波动率水平的仓位参考

七、期权隐含波动率与情绪指标
- 情绪综合判断：从RSI、换手率、资金流向综合判断市场情绪
- 波动率预期：从历史波动率和布林带宽推断市场预期
- 恐慌/贪婪信号：当前处于哪个情绪区间

【输出格式】
- 每个维度用小标题"一、...""二、..."等标注
- 维度内分2-3个自然段，务必引用具体数字
- 仅期权相关或确实无法获取的数据标注"[数据受限]"
- 末尾标注「以上深度分析基于历史数据和公开信息推断，不构成投资建议。」
- 总字数控制在1500-2000字"""

                    deep_analysis = self.llm_client.chat([
                        {"role": "system", "content": "你是资深金融分析师，擅长A股多维度深度分析。按七个维度展开，数据充足处精析，数据受限处明标。1500-2000字。"},
                        {"role": "user", "content": deep_prompt}
                    ], temperature=0.4, max_tokens=4000).strip()
                    print(f"[DEEP] AI深度分析已生成 ({len(deep_analysis)} 字符)")
                except Exception as e:
                    print(f"[WARN] AI深度分析生成失败: {e}")
            except Exception as e:
                print(f"[WARN] AI摘要生成失败: {e}")

        # ---- 步骤5.6~5.7: 新闻与舆情分析（研报模式跳过） ----
        news_text = ""
        news_analysis = ""
        social_sentiment = ""
        if has_research:
            print("[SOCIAL] 研报模式，跳过新闻与舆情分析")
        else:
            _disp = stock_name or stock_code
            try:
                news_text = self._fetch_stock_news(stock_code)
                if news_text:
                    print(f"[NEWS] 个股新闻已获取 ({len(news_text)} 字符)")
                    news_prompt = f"""你是资深A股分析师。请基于以下新闻数据对{_disp}({stock_code})进行新闻事件影响分析。

【个股近期新闻】
{news_text[:3000]}

【股价数据】
{price_info}

【分析要求】
1. 从上述新闻中筛选出3-5条对股价可能产生重要影响的新闻事件
2. 分析每条新闻可能对股价的影响方向和程度（利好/利空/中性）
3. 综合判断近期新闻事件对股价的总体影响倾向
4. 给出短期（1-2周）新闻面驱动下的操作建议
5. 总字数控制在400-600字"""
                    news_analysis = self.llm_client.chat([
                        {"role": "system", "content": "你是资深A股分析师，擅长从新闻事件中提取对股价有实质影响的信息并给出独立判断。"},
                        {"role": "user", "content": news_prompt}
                    ], temperature=0.4, max_tokens=1500).strip()
                    print(f"[NEWS] 新闻事件分析已生成 ({len(news_analysis)} 字符)")
            except Exception as e:
                print(f"[WARN] 新闻分析生成失败: {e}")

            try:
                sentiment_prompt = f"""你是A股市场情绪分析专家。请基于以下数据对{_disp}({stock_code})进行社交媒体舆情与市场情绪综合分析。

【股价表现】
{price_info}

【技术指标摘要】
{chr(10).join(tech_lines[:20]) if tech_lines else '暂缺'}

【近期新闻摘要】
{news_text[:2000] if news_text else '暂无新闻数据'}

【分析要求】
由于无法直接获取社交媒体实时数据，请基于以上公开数据合理推断当前该股在投资者社区中的舆情态势，从以下角度展开：

1. 散户情绪推断：从成交量变化、换手率水平、股价波动特征推断散户参与热情与情绪倾向
2. 机构关注度：从量比、大单资金流向推断机构对该股的关注程度
3. 网络舆论热度推断：从新闻数量与密度推断该股在财经社区的讨论热度
4. 情绪指标综合判断：当前处于"恐慌-谨慎-中性-乐观-狂热"中的哪个区间
5. 舆情风险提示：当前舆情环境下投资者应注意的风险点

标注「基于公开数据合理推断，非社交媒体实时数据」。
总字数控制在400-500字。"""

                social_sentiment = self.llm_client.chat([
                    {"role": "system", "content": "你是A股市场情绪分析专家，擅长从公开数据推断投资者情绪与舆情态势。"},
                    {"role": "user", "content": sentiment_prompt}
                ], temperature=0.4, max_tokens=1200).strip()
                print(f"[SOCIAL] 社交媒体舆情分析已生成 ({len(social_sentiment)} 字符)")
            except Exception as e:
                print(f"[WARN] 社交媒体舆情分析生成失败: {e}")

        # ---- 步骤6: 构建报告 ----
        display_name = stock_name or stock_code
        trade_days = len(price_data) if price_data is not None else 0

        # ---- 研报模式 ----
        if has_research:
            return self._build_research_report(
                research, stock_code, stock_name, price_info, stats_info,
                returns_info, ai_summary, all_charts, step_descriptions,
                tech_metrics, phased_data, price_data
            )

        # ---- 股票分析模式 ----
        sections = []

        # 构建数据概要表格
        if price_data is not None and not price_data.empty:
            close_arr = price_data['close'].values.astype(float)
            high_arr = price_data['high'].values.astype(float)
            low_arr = price_data['low'].values.astype(float)
            vol_arr = price_data['volume'].values.astype(float)
            start_date_str = str(price_data.index[0])[:10]
            end_date_str = str(price_data.index[-1])[:10]
            avg_vol = np.mean(vol_arr) if len(vol_arr) > 0 else 0
            data_table = [
                ["指标", "数值", "说明"],
                ["股票代码", stock_code, "上海证券交易所" if stock_code.startswith('6') else "深圳证券交易所"],
                ["股票简称", display_name or stock_code, "A股"],
                ["分析起始日", start_date_str, f"近{max(1, trade_days//252)}年({trade_days}个交易日)"],
                ["数据截止日", end_date_str, "最新交易日"],
                ["期初收盘价", f"{close_arr[0]:.2f} 元", "前复权"],
                ["期末收盘价", f"{close_arr[-1]:.2f} 元", "前复权"],
                ["期间涨跌幅", f"{tech_metrics.get('TOTAL_RETURN', (close_arr[-1]/close_arr[0]-1)*100):+.2f}%", "含分红再投资(前复权)"],
                ["期间最高价", f"{np.max(high_arr):.2f} 元", str(price_data.index[np.argmax(high_arr)])[:10] if len(high_arr) > 0 else ""],
                ["期间最低价", f"{np.min(low_arr):.2f} 元", str(price_data.index[np.argmin(low_arr)])[:10] if len(low_arr) > 0 else ""],
                ["日均成交量", f"{avg_vol/10000:.1f} 万手", "流动性充裕" if avg_vol > 100000 else "流动性一般"],
                ["日均成交额", f"{avg_vol * np.mean(close_arr) / 1e8:.1f} 亿元", ""],
            ]
        else:
            data_table = []

        # 第1节：报告摘要
        summary_content = ai_summary or "暂无AI分析摘要。"
        sections.append({
            "id": "1", "title": "报告摘要",
            "content": summary_content,
            "subsections": []
        })
        next_sec = 2

        # 公司概括（含~300字公司简介 + 数据概要）
        company_overview = self._generate_company_overview(
            stock_code, display_name, price_info, tech_metrics,
            enrichment_text
        )
        overview_content = company_overview
        if date_range:
            overview_content += f"\n\n**数据说明**：本次分析采用前复权价格数据，数据来源于{data_source or '公开市场数据'}，"
            overview_content += f"时间区间为{date_range}，共覆盖{max(1, trade_days)}个交易日。"
        if data_table:
            overview_content += f"\n\n**数据概要**：\n" + "\n".join(
                f"- {r[0]}：{r[1]}（{r[2]}）" for r in data_table[1:8] if len(r) >= 3
            )
        sections.append({
            "id": str(next_sec), "title": "公司概括",
            "content": overview_content,
            "subsections": []
        })
        next_sec += 1

        # 价格走势与技术分析
        trend_content = ""
        if price_data is not None and not price_data.empty:
            close_final = close_arr[-1]
            close_start = close_arr[0]
            chg = (close_final / close_start - 1) * 100
            trend_content = (
                f"{display_name or stock_code}在分析期间（{date_range}），共{max(1, trade_days)}个交易日。"
                f"期间股价从{close_start:.2f}元变动至{close_final:.2f}元，累计涨跌幅为{chg:+.2f}%。\n\n"
            )
            if tech_metrics:
                if tech_metrics.get("ALL_TIME_HIGH"):
                    trend_content += f"期间最高价出现在相关时段，为{tech_metrics['ALL_TIME_HIGH']:.2f}元；"
                if tech_metrics.get("ALL_TIME_LOW"):
                    trend_content += f"最低价为{tech_metrics['ALL_TIME_LOW']:.2f}元。"
                trend_content += f"价格波动区间为{tech_metrics.get('ALL_TIME_LOW', 0):.2f}-{tech_metrics.get('ALL_TIME_HIGH', 0):.2f}元。\n\n"
                # 均线分析
            ma_keys = sorted([k for k in tech_metrics if k.startswith("MA") and k[2:].isdigit()], key=lambda x: int(x[2:]))
            if ma_keys:
                current_price = close_arr[-1]
                trend_content += "均线系统方面：\n"
                for mk in ma_keys:
                    ma_val = tech_metrics[mk]
                    rel = "上方" if current_price > ma_val else "下方"
                    diff = abs(current_price - ma_val)
                    trend_content += f"- {mk}（{ma_val:.2f}元）：当前股价位于均线{rel}，偏离{diff:.2f}元\n"
                # 均线排列判断
                ma_vals = [tech_metrics[k] for k in ma_keys]
                if len(ma_vals) >= 3:
                    if all(ma_vals[i] > ma_vals[i+1] for i in range(len(ma_vals)-1)):
                        trend_content += "均线呈多头排列，中长期趋势向好。\n"
                    elif all(ma_vals[i] < ma_vals[i+1] for i in range(len(ma_vals)-1)):
                        trend_content += "均线呈空头排列，中长期趋势偏弱。\n"
                    else:
                        trend_content += "均线交织缠绕，市场处于方向选择阶段，趋势不明确。\n"

            # 均线表格
            ma_table = [["均线", "数值（元）", "与现价关系", "参考意义"]]
            ma_descriptions = {
                "MA5": ("短期趋势", "短线参考"),
                "MA10": ("短期趋势线", "短线防守"),
                "MA20": ("中短期趋势", "波段操作参考"),
                "MA60": ("中期趋势", "市场生命线"),
                "MA120": ("中长期趋势", "牛熊分界线"),
            }
            for mk in ma_keys:
                ma_val = tech_metrics[mk]
                rel = "股价上方" if close_arr[-1] > ma_val else "股价下方"
                desc1, desc2 = ma_descriptions.get(mk, ("参考均线", ""))
                ma_table.append([mk, f"{ma_val:.2f}", f"{rel}{abs(close_arr[-1]-ma_val):.2f}元", desc1])

        sections.append({
            "id": str(next_sec), "title": "价格走势与技术分析",
            "content": trend_content,
            "subsections": []
        })
        next_sec += 1

        # 技术指标量化分析
        tech_content = ""
        if tech_metrics:
            # MACD
            if "MACD_DIF" in tech_metrics:
                tech_content += (
                    f"**MACD指标**\n"
                    f"DIF（快线）: {tech_metrics['MACD_DIF']:.3f}  |  "
                    f"DEA（慢线）: {tech_metrics['MACD_DEA']:.3f}  |  "
                    f"MACD柱: {tech_metrics['MACD_BAR']:.3f}\n"
                    f"当前状态: {tech_metrics.get('MACD_SIGNAL', 'N/A')}\n"
                )
                if tech_metrics.get('MACD_CROSS_20D', 0) > 0:
                    tech_content += f"近20个交易日发生{tech_metrics['MACD_CROSS_20D']}次交叉，信号切换频繁。\n"
                tech_content += "\n"
            # RSI
            if "RSI_14" in tech_metrics:
                rsi_v = tech_metrics['RSI_14']
                if rsi_v > 70:
                    rsi_zone = "超买区域（>70）"
                elif rsi_v > 50:
                    rsi_zone = "偏强区域（50-70）"
                elif rsi_v > 30:
                    rsi_zone = "偏弱区域（30-50）"
                else:
                    rsi_zone = "超卖区域（<30）"
                tech_content += f"**RSI指标**\n14日RSI当前值为{rsi_v:.1f}，处于{rsi_zone}。\n\n"
            # 布林带
            if "BOLL_MID" in tech_metrics:
                tech_content += (
                    f"**布林带（20日，2σ）**\n"
                    f"上轨: {tech_metrics['BOLL_UPPER']:.2f}元  |  "
                    f"中轨: {tech_metrics['BOLL_MID']:.2f}元  |  "
                    f"下轨: {tech_metrics['BOLL_LOWER']:.2f}元\n"
                    f"带宽: {tech_metrics.get('BOLL_WIDTH_PCT', 0):.1f}%（反映市场波动水平）\n"
                    f"价格位置: 布林带{tech_metrics.get('BOLL_POSITION', 50):.0f}%分位（0%=下轨，100%=上轨）\n\n"
                )
            # 成交量
            if "VOL_RATIO" in tech_metrics:
                tech_content += (
                    f"**成交量分析**\n"
                    f"5日均量: {tech_metrics.get('VOL_AVG_5D', 0)/10000:.1f}万手  |  "
                    f"20日均量: {tech_metrics.get('VOL_AVG_20D', 0)/10000:.1f}万手\n"
                    f"量比(5日/20日): {tech_metrics.get('VOL_RATIO', 1):.2f}\n"
                )

        # 技术指标汇总表
        tech_table = [["指标", "数值", "解读"]]
        if "MACD_DIF" in tech_metrics:
            macd_signal = "多头" if tech_metrics.get('MACD_DIF', 0) > tech_metrics.get('MACD_DEA', 0) else "空头"
            tech_table.append(["MACD信号", macd_signal, f"DIF={tech_metrics['MACD_DIF']:.3f} DEA={tech_metrics['MACD_DEA']:.3f}"])
        if "RSI_14" in tech_metrics:
            rsi_v = tech_metrics['RSI_14']
            rsi_desc = "超买" if rsi_v > 70 else ("偏强" if rsi_v > 50 else ("偏弱" if rsi_v > 30 else "超卖"))
            tech_table.append(["RSI(14)", f"{rsi_v:.1f}", rsi_desc])
        if "BOLL_MID" in tech_metrics:
            tech_table.append(["布林带位置", f"{tech_metrics.get('BOLL_POSITION', 50):.0f}%分位",
                              f"带宽{tech_metrics.get('BOLL_WIDTH_PCT', 0):.1f}%"])
        if "VOL_RATIO" in tech_metrics:
            vol_ratio = tech_metrics['VOL_RATIO']
            vol_desc = "放量" if vol_ratio > 1.2 else ("缩量" if vol_ratio < 0.8 else "平稳")
            tech_table.append(["量比(5/20日)", f"{vol_ratio:.2f}", vol_desc])

        sections.append({
            "id": str(next_sec), "title": "技术指标量化分析",
            "content": tech_content,
            "subsections": []
        })
        next_sec += 1

        # 第5节：风险与收益分析
        risk_content = ""
        risk_table = [["指标", "数值", "解读"]]
        if tech_metrics:
            ret_ann = tech_metrics.get('ANNUAL_RETURN', 0)
            vol_ann = tech_metrics.get('RET_STD_ANNUAL', 0)
            sharpe = tech_metrics.get('SHARPE', 0)
            max_dd = tech_metrics.get('MAX_DRAWDOWN', 0)
            win_rate = tech_metrics.get('WIN_RATE', 0)
            skew = tech_metrics.get('SKEWNESS', 0)
            kurt = tech_metrics.get('KURTOSIS', 0)
            vol_63d = tech_metrics.get('VOL_63D', vol_ann)
            vol_pct = tech_metrics.get('VOL_PERCENTILE', 50)

            risk_content += (
                f"**波动率分析**：日波动率基准为{tech_metrics.get('RET_STD_DAILY', 0):.2f}%，"
                f"年化波动率为{vol_ann:.2f}%，年化收益率为{ret_ann:.2f}%。"
            )
            if vol_63d:
                risk_content += f"当前63日年化波动率为{vol_63d:.1f}%，"
                if vol_pct:
                    risk_content += f"处于历史{vol_pct:.0f}%分位水平，"
                    if vol_pct > 70:
                        risk_content += "当前波动率偏高，市场不确定性较大。\n\n"
                    elif vol_pct > 30:
                        risk_content += "波动率处于中等水平。\n\n"
                    else:
                        risk_content += "波动率偏低，市场相对平稳。\n\n"
            risk_content += (
                f"**最大回撤**：期间最大回撤为{max_dd:.2f}%，反映了在极端不利情况下的潜在损失幅度。\n\n"
                f"**收益分布**：胜率{win_rate:.1f}%，偏度{skew:.2f}（{'右偏，正收益概率较高' if skew > 0 else '左偏，需关注尾部风险'}），"
                f"峰度{kurt:.2f}（{'尖峰厚尾，极端值概率高于正态分布' if kurt > 1 else '接近正态分布'}）。\n\n"
                f"**风险收益比**：年化夏普比率{sharpe:.2f}，"
                f"{'风险调整后收益较好' if sharpe > 0.5 else ('风险调整后收益一般' if sharpe > 0 else '风险调整后收益为负')}。"
            )

            risk_table.append(["年化收益率", f"{ret_ann:.2f}%", "前复权口径"])
            risk_table.append(["年化波动率", f"{vol_ann:.2f}%", f"历史{vol_pct:.0f}%分位" if vol_pct else ""])
            risk_table.append(["夏普比率(年化)", f"{sharpe:.2f}", "无风险利率≈2%"])
            risk_table.append(["最大回撤", f"{max_dd:.2f}%", "极端风险参考"])
            risk_table.append(["胜率", f"{win_rate:.1f}%", "上涨天数占比"])
            risk_table.append(["收益偏度", f"{skew:.2f}", "右偏(正)" if skew > 0 else "左偏(负)"])
            risk_table.append(["收益峰度", f"{kurt:.2f}", "尖峰厚尾" if kurt > 1 else "接近正态"])
            if vol_63d:
                risk_table.append(["当前63日波动率", f"{vol_63d:.1f}%", ""])

        sections.append({
            "id": str(next_sec), "title": "风险与收益分析",
            "content": risk_content,
            "subsections": []
        })
        next_sec += 1

        # 分阶段表现回顾
        phase_content = ""
        phase_table = []
        if phased_data:
            phase_content = "为更细致地观察股价在不同时期的表现，将分析区间按时间等分为四个阶段进行对比分析：\n\n"
            phase_table = [["阶段", "时间区间", "交易日", "期初价", "期末价", "涨跌幅", "年化波动率", "最大回撤", "趋势特征"]]
            for p in phased_data:
                phase_content += (
                    f"**第{p['phase']}阶段**（{p['start_date']}~{p['end_date']}，{p['days']}个交易日）："
                    f"股价从{p['open']:.2f}元变动至{p['close']:.2f}元，涨跌幅{p['change_pct']:+.2f}%，"
                    f"年化波动率{p['annual_vol']:.1f}%，最大回撤{p['max_drawdown']:.2f}%，"
                    f"区间{p['high']:.2f}-{p['low']:.2f}元。该阶段呈{p['trend']}特征。\n\n"
                )
                phase_table.append([
                    f"第{p['phase']}阶段",
                    f"{p['start_date']}~{p['end_date']}",
                    f"{p['days']}日",
                    f"{p['open']:.2f}",
                    f"{p['close']:.2f}",
                    f"{p['change_pct']:+.2f}%",
                    f"{p['annual_vol']:.1f}%",
                    f"{p['max_drawdown']:.2f}%",
                    p['trend']
                ])
            # 找最佳和最差阶段
            best = max(phased_data, key=lambda x: x['change_pct'])
            worst = min(phased_data, key=lambda x: x['change_pct'])
            phase_content += (
                f"**阶段总结**：四个阶段中，表现最佳的是第{best['phase']}阶段（{best['start_date']}~{best['end_date']}），"
                f"涨幅{best['change_pct']:+.2f}%；表现最差的是第{worst['phase']}阶段（{worst['start_date']}~{worst['end_date']}），"
                f"涨跌幅{worst['change_pct']:+.2f}%，最大回撤{worst['max_drawdown']:.2f}%。"
            )

        sections.append({
            "id": str(next_sec), "title": "分阶段表现回顾",
            "content": phase_content,
            "subsections": []
        })
        next_sec += 1

        # 新闻事件分析
        if news_analysis:
            sections.append({
                "id": str(next_sec), "title": "新闻事件影响分析",
                "content": news_analysis,
                "subsections": []
            })
            next_sec += 1

        # 社交媒体舆情分析
        if social_sentiment:
            sections.append({
                "id": str(next_sec), "title": "社交媒体舆情与投资者情绪分析",
                "content": social_sentiment,
                "subsections": []
            })
            next_sec += 1

        # 估值与市场位置分析
        valuation_content = ""
        if tech_metrics and price_data is not None:
            price_pos = tech_metrics.get('PRICE_POS_60D', 50)
            current = close_arr[-1]
            high_all = tech_metrics.get('ALL_TIME_HIGH', current)
            low_all = tech_metrics.get('ALL_TIME_LOW', current)
            autocorr = tech_metrics.get('AUTOCORR_5', 0)

            valuation_content += (
                f"**价格位置**：当前股价{current:.2f}元，位于近60日高低点区间的{price_pos:.0f}%分位"
                f"（0%=60日最低，100%=60日最高）。"
            )
            if price_pos < 30:
                valuation_content += "当前处于相对低位区域，具有一定的安全边际。\n\n"
            elif price_pos > 70:
                valuation_content += "当前处于相对高位区域，短期追高风险较大。\n\n"
            else:
                valuation_content += "当前处于中间区域，估值相对均衡。\n\n"

            valuation_content += (
                f"期间整体价格运行区间为{low_all:.2f}-{high_all:.2f}元。\n\n"
                f"**自相关性分析**：5日滞后自相关系数为{autocorr:.3f}，"
                f"{'存在一定趋势延续性' if abs(autocorr) > 0.05 else '随机游走特征明显，短期择时难度较大'}。\n\n"
            )

            # 外部影响因素提示
            valuation_content += (
                "**外部影响因素**：作为A股上市公司，股价除受市场整体环境影响外，还可能受到行业政策、"
                "宏观经济数据、公司财报业绩、资金面变化等因素的影响。投资者在关注技术指标的同时，"
                "也应跟踪相关基本面信息。"
            )

        sections.append({
            "id": str(next_sec), "title": "估值与市场位置分析",
            "content": valuation_content,
            "subsections": []
        })
        next_sec += 1

        # 投资建议与策略参考
        strategy_content = ""
        strategy_table = []
        if tech_metrics:
            # 多维度综合评分
            scores = {}
            # 趋势评分
            if "MA5" in tech_metrics and "MA20" in tech_metrics:
                if close_arr[-1] > tech_metrics["MA5"] > tech_metrics["MA20"]:
                    scores["趋势分析"] = (4, "短期均线多头排列")
                elif close_arr[-1] > tech_metrics["MA20"]:
                    scores["趋势分析"] = (3, "股价在中期均线上方")
                else:
                    scores["趋势分析"] = (2, "均线空头或交织")
            else:
                scores["趋势分析"] = (3, "趋势中性")
            # 技术信号
            macd_sig = tech_metrics.get('MACD_SIGNAL', '')
            if '金叉' in str(macd_sig):
                scores["技术信号"] = (3, "MACD金叉状态")
            elif '死叉' in str(macd_sig):
                scores["技术信号"] = (2, "MACD死叉状态")
            else:
                scores["技术信号"] = (2, "信号不明确")
            # 动量评分
            rsi = tech_metrics.get('RSI_14', 50)
            if 40 <= rsi <= 60:
                scores["动量指标"] = (3, f"RSI={rsi:.0f} 中性均衡")
            elif 30 <= rsi <= 70:
                scores["动量指标"] = (3, f"RSI={rsi:.0f} 偏强/偏弱")
            else:
                scores["动量指标"] = (2, f"RSI={rsi:.0f} 极端区域")
            # 成交量
            vol_ratio = tech_metrics.get('VOL_RATIO', 1)
            if 0.8 <= vol_ratio <= 1.2:
                scores["成交量"] = (3, "量能平稳")
            else:
                scores["成交量"] = (2, "量能异常")
            # 波动率
            vol_pct = tech_metrics.get('VOL_PERCENTILE', 50)
            if vol_pct < 30:
                scores["波动率"] = (4, "低波动，适合建仓")
            elif vol_pct < 70:
                scores["波动率"] = (3, "波动适中")
            else:
                scores["波动率"] = (2, "高波动，风险较大")
            # 价格位置
            price_pos = tech_metrics.get('PRICE_POS_60D', 50)
            if price_pos < 30:
                scores["价格位置"] = (4, "低位区域")
            elif price_pos > 70:
                scores["价格位置"] = (2, "高位区域")
            else:
                scores["价格位置"] = (3, "中间区域")
            # 风险收益比
            sharpe = tech_metrics.get('SHARPE', 0)
            if sharpe > 0.5:
                scores["风险收益比"] = (3, f"夏普={sharpe:.2f}")
            elif sharpe > 0:
                scores["风险收益比"] = (2, f"夏普={sharpe:.2f}")
            else:
                scores["风险收益比"] = (2, "夏普为负")

            total_score = sum(v[0] for v in scores.values())
            max_score = len(scores) * 5
            avg_score = total_score / len(scores)

            strategy_content += f"**综合评分**：对{display_name or stock_code}从7个维度进行综合评估，"
            strategy_content += f"总分为{total_score}/{max_score}，平均{avg_score:.1f}/5分。\n\n"

            strategy_table = [["分析维度", "评分详情", "得分（5分制）"]]
            for dim, (score, detail) in scores.items():
                strategy_table.append([dim, detail, str(score)])

            # 策略建议
            strategy_content += "**策略参考**：\n"
            if avg_score >= 3.5:
                strategy_content += "- 整体评级：偏积极。多项指标发出偏多信号，可适度关注。\n"
            elif avg_score >= 2.5:
                strategy_content += "- 整体评级：中性偏谨慎。部分指标积极，但仍有不确定性，建议控制仓位。\n"
            else:
                strategy_content += "- 整体评级：偏谨慎。多数指标信号偏空，建议观望或轻仓参与。\n"
            strategy_content += (
                "- 仓位控制：建议单只个股仓位不超过总资产的15%-20%。\n"
                f"- 关键观察位：MA20（{tech_metrics.get('MA20', 'N/A')}元）能否有效突破；"
                f"MACD能否形成金叉信号。\n"
                f"- 止损参考：前期低点{tech_metrics.get('ALL_TIME_LOW', 'N/A')}元附近。\n"
                "- 关注节点：公司季报/年报披露窗口、行业政策变动、大盘系统性风险。\n"
            )

        sections.append({
            "id": str(next_sec), "title": "投资建议与策略参考",
            "content": strategy_content,
            "subsections": []
        })
        next_sec += 1

        # 风险提示
        risk_warnings = [
            "市场系统性风险：A股市场受宏观经济、政策变化、国际形势等多重因素影响，可能出现整体性下跌，个股难以独善其身。",
            "行业与政策风险：行业监管政策变化、产业周期波动可能对公司经营产生重大影响。",
            "模型局限性风险：本报告分析完全基于历史价格数据的技术指标计算，历史表现不代表未来走势。技术指标具有滞后性和失效可能。",
            "流动性风险：虽然在正常市场条件下流动性充裕，但在极端行情下可能出现流动性骤降，影响交易执行。",
            "信息不完整风险：本报告未接入实时财务数据、资金流向数据和机构评级数据，分析维度存在局限。",
            "汇率与大宗商品风险：对于与国际市场关联度较高的公司，汇率波动和大宗商品价格变化可能带来额外不确定性。",
            "黑天鹅事件风险：自然灾害、地缘冲突、公共卫生事件等不可预测因素可能导致市场剧烈波动。",
        ]
        risk_text = "\n".join(f"● {r}" for r in risk_warnings)

        sections.append({
            "id": str(next_sec), "title": "风险提示",
            "content": risk_text,
            "subsections": []
        })
        next_sec += 1

        # 可视化图表（仅当有图表时才添加）
        if all_charts:
            chart_sec = next_sec
            next_sec += 1
            MAX_CHARTS_PER_PAGE = 2
            for page_idx in range(0, len(all_charts), MAX_CHARTS_PER_PAGE):
                page_charts = all_charts[page_idx:page_idx + MAX_CHARTS_PER_PAGE]
                page_num = page_idx // MAX_CHARTS_PER_PAGE + 1
                total_pages = max(1, (len(all_charts) + MAX_CHARTS_PER_PAGE - 1) // MAX_CHARTS_PER_PAGE)
                suffix = f"（{page_num}/{total_pages}）" if total_pages > 1 else ""
                sections.append({
                    "id": f"{chart_sec}-{page_num}",
                    "title": f"可视化图表{suffix}",
                    "content": "",
                    "charts": page_charts
                })

        # AI多维度深度分析（放在免责声明前）
        if deep_analysis:
            sections.append({
                "id": str(next_sec), "title": "AI多维度深度分析",
                "content": deep_analysis,
                "subsections": []
            })
            next_sec += 1

        # 免责声明
        sections.append({
            "id": str(next_sec), "title": "免责声明",
            "content": (
                "本报告由金融分析报告智能体基于公开市场数据自动生成，仅供投资者参考。\n\n"
                "本报告不构成任何形式的投资建议或证券买卖推荐。报告中涉及的技术指标、"
                "评分体系和策略建议均基于历史数据回测，历史表现不代表未来收益，"
                "模型存在失效的可能。\n\n"
                "投资者应充分认识证券投资的风险，根据自身的财务状况、风险承受能力"
                "和投资目标独立做出投资决策，并自行承担全部投资结果。\n\n"
                "报告中的分析观点仅反映报告生成时刻的市场状况和技术指标读数，"
                "随市场变化可能失效，恕不另行通知。\n\n"
                "市场有风险，投资需谨慎。请勿将本报告作为唯一投资决策依据。"
            ),
            "subsections": []
        })

        display_name = stock_name or stock_code
        title = f"{display_name}（{stock_code}）投资价值分析报告" if display_name else f"金融分析报告 - {stock_code}"
        return {"title": title, "sections": sections}

    def _build_research_report(self, research, stock_code, stock_name,
                                price_info, stats_info, returns_info, ai_summary,
                                all_charts, step_descriptions, tech_metrics, phased_data, price_data):
        """构建研报分析模式的报告结构（含 AI 深度分析/策略/展望/操作建议）"""
        sections = []

        # 第1节：研报核心观点
        sections.append({
            "id": "1", "title": "研报核心观点",
            "content": f"标题: {research.get('title', '未命名研报')}\n"
                      f"来源: {research.get('source', '未知来源')}\n\n"
                      f"{research.get('core_thesis', '')}",
            "subsections": []
        })

        # 第2节：AI 深度解读（~800字）
        deep_analysis = research.get("deep_analysis", "")
        if deep_analysis:
            sections.append({
                "id": "2", "title": "AI 深度解读",
                "content": deep_analysis,
                "subsections": []
            })

        # 第3节：关键论点
        arguments = research.get("key_arguments", [])
        if arguments:
            args_text = ""
            for i, arg in enumerate(arguments, 1):
                if not isinstance(arg, dict):
                    continue
                topic = arg.get("topic", "")
                detail = arg.get("detail", "")
                evidence = arg.get("evidence", "")
                args_text += f"{i}. **{topic}**\n   {detail}\n"
                if evidence:
                    args_text += f"   支撑数据: {evidence}\n"
                args_text += "\n"
            if args_text:
                sections.append({"id": "3", "title": "关键论点与分析", "content": args_text, "subsections": []})

        # 第4节：推荐标的
        stocks = research.get("stock_recommendations", [])
        if stocks:
            stock_text = ""
            for i, s in enumerate(stocks, 1):
                stock_text += (
                    f"{i}. **{s.get('name', '?')}** ({s.get('code', '?')})\n"
                    f"   评级: {s.get('rating', '?')}  目标价: {s.get('target_price', '?')}\n"
                    f"   推荐逻辑: {s.get('reason', '?')}\n\n"
                )
            sections.append({"id": "4", "title": "推荐标的与估值", "content": stock_text, "subsections": []})

        next_id = 5

        # AI 投资策略建议（~600字）
        ai_strategy = research.get("ai_investment_strategy", "")
        if ai_strategy:
            sections.append({
                "id": str(next_id), "title": "AI 投资策略建议",
                "content": ai_strategy,
                "subsections": []
            })
            next_id += 1

        # AI 市场展望（~500字）
        ai_outlook = research.get("ai_market_outlook", "")
        if ai_outlook:
            sections.append({
                "id": str(next_id), "title": "AI 市场展望（6-12个月）",
                "content": ai_outlook,
                "subsections": []
            })
            next_id += 1

        # AI 操作建议清单（~400字）
        action_plan = research.get("ai_action_plan", [])
        if action_plan:
            action_text = ""
            for i, a in enumerate(action_plan, 1):
                action_text += (
                    f"{i}. **{a.get('action', '?')}** — {a.get('target', '?')}\n"
                    f"   理由: {a.get('reason', '?')}\n"
                    f"   关注价位: {a.get('price_zone', '?')}\n"
                    f"   风险提示: {a.get('risk_note', '?')}\n\n"
                )
            sections.append({
                "id": str(next_id), "title": "AI 操作建议清单",
                "content": action_text,
                "subsections": []
            })
            next_id += 1

        # 事后验证 — 利用LLM训练知识回溯检验研报预测准确性
        post_hoc = research.get("post_hoc_validation")
        if post_hoc and isinstance(post_hoc, dict) and post_hoc.get("predictions"):
            ph_text = ""
            availability = post_hoc.get("data_availability", "")
            if availability:
                ph_text += f"*数据状态：{availability}*\n\n"
            predictions = post_hoc.get("predictions", [])
            verdict_icons = {"正确": "✓", "部分正确": "△", "错误": "✗"}
            for i, p in enumerate(predictions, 1):
                if not isinstance(p, dict):
                    continue
                verdict = p.get("verdict", "?")
                icon = verdict_icons.get(verdict.strip(), verdict)
                ph_text += (
                    f"**预测{i}**：{p.get('prediction', '?')}\n"
                    f"> 实际结果：{p.get('actual_outcome', '?')}\n"
                    f"> 判定：{icon} {verdict}\n"
                    f"> 分析：{p.get('analysis', '?')}\n\n"
                )
            overall = post_hoc.get("overall_assessment", "")
            if overall:
                ph_text += f"**综合评价**\n\n{overall}"
            if ph_text.strip():
                sections.append({
                    "id": str(next_id), "title": "事后验证 — 预测准确性回溯",
                    "content": ph_text,
                    "subsections": []
                })
                next_id += 1

        # 关键假设分析
        key_assumptions = research.get("key_assumptions", [])
        if key_assumptions:
            assume_text = ""
            for i, ka in enumerate(key_assumptions, 1):
                if not isinstance(ka, dict):
                    continue
                assume_text += (
                    f"{i}. **{ka.get('assumption', '?')}** [{ka.get('type', '?')}，重要性：{ka.get('importance', '?')}]\n"
                    f"   敏感度分析：{ka.get('sensitivity', '?')}\n\n"
                )
            if assume_text.strip():
                sections.append({
                    "id": str(next_id), "title": "关键假设与压力测试",
                    "content": assume_text,
                    "subsections": []
                })
                next_id += 1

        if stats_info:
            sections.append({"id": str(next_id), "title": "统计分析", "content": stats_info, "subsections": []})
            next_id += 1

        if returns_info:
            sections.append({"id": str(next_id), "title": "收益率分析", "content": returns_info, "subsections": []})
            next_id += 1

        # AI研究简报
        sections.append({
            "id": str(next_id), "title": "AI 研究简报",
            "content": ai_summary or research.get("core_thesis", ""),
            "subsections": []
        })
        next_id += 1

        # 可视化图表
        MAX_CHARTS_PER_PAGE = 2
        for page_idx in range(0, len(all_charts), MAX_CHARTS_PER_PAGE):
            page_charts = all_charts[page_idx:page_idx + MAX_CHARTS_PER_PAGE]
            page_num = page_idx // MAX_CHARTS_PER_PAGE + 1
            total_pages = max(1, (len(all_charts) + MAX_CHARTS_PER_PAGE - 1) // MAX_CHARTS_PER_PAGE)
            suffix = f"（{page_num}/{total_pages}）" if total_pages > 1 else ""
            sections.append({
                "id": f"{next_id}-{page_num}",
                "title": f"可视化图表{suffix}",
                "content": "",
                "charts": page_charts
            })
        next_id += 1

        # 风险因素
        risks = research.get("risk_factors", [])
        if risks:
            risk_text = "\n".join(f"{r}" for r in risks)
            sections.append({"id": str(next_id), "title": "风险提示", "content": risk_text, "subsections": []})
            next_id += 1

        # 免责声明
        sections.append({
            "id": str(next_id), "title": "免责声明",
            "content": "本报告由金融分析报告智能体自动生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。",
            "subsections": []
        })

        title = research.get("title", "研报分析报告")
        if stock_code:
            title = f"{title} - {stock_code}"
        return {"title": title, "sections": sections}

    def _execute_tool(self, step: TaskStep) -> Any:
        """执行工具调用"""
        tool_name = step.tool
        params = step.params.copy()

        # 如果是 export_to_ppt / export_to_docx，动态构建报告结构 + 规范化输出路径
        if tool_name in ("export_to_ppt", "export_to_docx"):
            # 只保留工具函数实际接受的参数，过滤 LLM 误加的 title 等额外字段
            params = {k: v for k, v in params.items()
                     if k in ("report_structure", "output_path", "template")}
            step_descs = self.context.get("_workflow_step_descriptions", {})
            dynamic_report = self._build_report_from_context(step_descs)
            params["report_structure"] = dynamic_report
            # 确保使用绝对路径保存到桌面
            output_dir = os.path.join(os.path.expanduser("~"), "Desktop", "金融分析PPT")
            os.makedirs(output_dir, exist_ok=True)
            raw_path = params.get("output_path", "")
            # 从上下文提取股票代码（用于生成文件名）
            stock_code = ""
            for k, v in self.context.items():
                if isinstance(v, dict) and v.get("symbol"):
                    stock_code = v["symbol"]
                    break
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ext = ".pptx" if tool_name == "export_to_ppt" else ".docx"
            prefix = f"{stock_code}_" if stock_code else ""
            if raw_path and not os.path.isabs(raw_path):
                filename = os.path.basename(raw_path)
                if not filename.endswith((".pptx", ".docx")):
                    filename = filename.rsplit(".", 1)[0] + ext
            else:
                filename = f"金融分析报告_{prefix}{ts}{ext}"
            params["output_path"] = os.path.join(output_dir, filename)

        # 解析参数中的变量引用 (支持 $output_1, $output_1.data, $step_1_result 等格式)
        for key, value in list(params.items()):
            if isinstance(value, str) and value.startswith("$"):
                ref = value[1:]  # 去掉 $ 符号

                # 支持点号语法: $output_1.data -> 从 output_1 中取 data 字段
                if "." in ref:
                    parts = ref.split(".")
                    base_var = parts[0]
                    attr_path = parts[1:]
                else:
                    parts = [ref]
                    base_var = ref
                    attr_path = []

                # 尝试多种可能的变量名格式（扩展匹配范围）
                possible_keys = [
                    base_var,  # output_1, step_1_result
                    f"step_{base_var.replace('output_', '')}_result",  # step_1_result
                    f"step_{base_var}_result",
                    f"output_{base_var.replace('output_', '')}",  # output_1
                    f"step_{base_var.replace('output_', '')}_data",  # step_1_data
                ]

                resolved_value = None
                found = False
                for possible_key in possible_keys:
                    if possible_key in self.context:
                        resolved_value = self.context[possible_key]
                        found = True
                        break

                if not found:
                    # 如果找不到变量，尝试从依赖步骤的结果中获取
                    for dep_id in step.dependencies:
                        for dep_key in [f"step_{dep_id}_result", f"output_{dep_id}"]:
                            if dep_key in self.context:
                                resolved_value = self.context[dep_key]
                                found = True
                                break
                        if found:
                            break

                if found and resolved_value is not None and attr_path:
                    # 沿属性路径取值（支持 name[index] 数组索引语法）
                    for attr in attr_path:
                        # Parse array index: stock_recommendations[0] → key="stock_recommendations", idx=0
                        idx_match = re.match(r'^(\w+)\[(\d+)\]$', attr)
                        if idx_match:
                            key = idx_match.group(1)
                            idx = int(idx_match.group(2))
                            if isinstance(resolved_value, dict) and key in resolved_value:
                                resolved_value = resolved_value[key]
                            elif hasattr(resolved_value, key):
                                resolved_value = getattr(resolved_value, key)
                            else:
                                resolved_value = None
                                break
                            if isinstance(resolved_value, (list, tuple)) and 0 <= idx < len(resolved_value):
                                resolved_value = resolved_value[idx]
                            else:
                                resolved_value = None
                                break
                        elif isinstance(resolved_value, dict) and attr in resolved_value:
                            resolved_value = resolved_value[attr]
                        elif isinstance(resolved_value, dict):
                            # LLM 可能拼错字段名，尝试模糊匹配 dict 的 key
                            fuzzy_key = _fuzzy_dict_key(attr, list(resolved_value.keys()))
                            if fuzzy_key:
                                print(f"[RESOLVE] Fuzzy matched '$...{attr}' -> key '{fuzzy_key}' (available: {list(resolved_value.keys())[:6]})")
                                resolved_value = resolved_value[fuzzy_key]
                            else:
                                log_event(
                                    self.logger,
                                    "tool.param.resolve_failed",
                                    "Failed to resolve attribute in dict",
                                    metadata={"value": value, "attr": attr, "available_keys": list(resolved_value.keys())[:10]},
                                )
                                resolved_value = None
                                break
                        elif hasattr(resolved_value, attr) and not isinstance(resolved_value, (str, int, float, bool)):
                            resolved_value = getattr(resolved_value, attr)
                        else:
                            log_event(
                                self.logger,
                                "tool.param.resolve_failed",
                                "Failed to resolve attribute",
                                metadata={"value": value, "attr": attr, "resolved_type": type(resolved_value).__name__},
                            )
                            resolved_value = None
                            break

                if found and resolved_value is not None:
                    params[key] = resolved_value
                else:
                    print(f"[WARN] Variable reference '{value}' not found in context, removing param '{key}'. Available keys: {list(self.context.keys())}")
                    log_event(
                        self.logger,
                        "tool.param.missing",
                        "Variable reference not found",
                        metadata={"value": value, "available_keys": list(self.context.keys())},
                    )
                    params[key] = None  # 标记为删除

        # 清理未解析的变量引用（值为 None 的参数）
        unresolved_refs = [k for k, v in params.items() if v is None]
        params = {k: v for k, v in params.items() if v is not None}

        # 检查是否有必填参数因变量解析失败而缺失
        tool_info = tool_registry.get_tool_info(tool_name)
        # 类型安全：参数声明为 string 但解析值是 dict/list 时，尝试提取纯字符串
        if tool_info:
            for k, v in list(params.items()):
                param_schema = tool_info.get("parameters", {}).get(k, {})
                if isinstance(param_schema, dict) and param_schema.get("type") == "string":
                    if isinstance(v, dict):
                        extracted = _normalize_symbol(v)
                        if extracted:
                            params[k] = extracted
                        else:
                            print(f"[WARN] 参数 '{k}' 需要 string 类型，但变量引用解析为 dict 且无法提取字符串，已移除该参数")
                            del params[k]
                    elif isinstance(v, (list, tuple)):
                        extracted = _normalize_symbol(v)
                        if extracted:
                            params[k] = extracted
                        else:
                            print(f"[WARN] 参数 '{k}' 需要 string 类型，但变量引用解析为 list 且无法提取字符串，已移除该参数")
                            del params[k]
        if tool_info:
            required_params = {
                k for k, v in tool_info.get("parameters", {}).items()
                if isinstance(v, dict) and v.get("required", False)
            }
            missing_required = required_params - set(params.keys())
            # 智能参数重映射：LLM 可能用通用名(data)传参，而工具函数期望专用名(factor_loadings)
            if missing_required and params:
                generic_names = {"data", "returns", "dataframe", "df", "input", "result"}
                generic_in_params = generic_names & set(params.keys())
                if generic_in_params and len(missing_required) == 1:
                    generic_key = next(iter(generic_in_params))
                    target_key = next(iter(missing_required))
                    params[target_key] = params.pop(generic_key)
                    missing_required = set()
                    print(f"[REMAP] 参数 '{generic_key}' → '{target_key}' (工具={tool_name})")
            if missing_required:
                msg = f"必填参数缺失 {missing_required} — 变量引用无法解析: {unresolved_refs}"
                print(f"[SKIP] {msg}")
                return {"success": False, "error": msg}

        # 空 symbol 防护：get_stock_data 拿到空字符串会导致难以排查的网络错误
        if tool_name == "get_stock_data" and not params.get("symbol", "").strip():
            print(f"[SKIP] get_stock_data 缺少有效的 symbol 参数（研报可能未识别到个股），跳过数据获取")
            return {"success": False, "error": "symbol 为空，研报未识别到具体个股代码，跳过行情数据获取"}

        # 执行工具
        result = self.tool_executor.execute(tool_name, params)

        # 更新上下文 - 同时保存多种格式以便引用
        if result.get("success"):
            step_result = result.get("result")
            self.context[f"step_{step.step_id}_result"] = step_result
            self.context[f"output_{step.step_id}"] = step_result  # 支持 $output_1 格式
            # 如果结果中有 data 字段，也直接保存（如 get_stock_data 返回 {"data": DataFrame, ...}）
            if isinstance(step_result, dict) and "data" in step_result:
                self.context[f"step_{step.step_id}_data"] = step_result["data"]

        return result

    def _make_context_safe(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """清理上下文中的不可序列化对象（如 DataFrame、Series 等），确保可安全传递给 json.dumps"""
        import pandas as pd
        import numpy as np
        safe = {}
        for k, v in ctx.items():
            if isinstance(v, pd.DataFrame):
                safe[k] = v.to_dict(orient='records') if not v.empty else {}
            elif isinstance(v, pd.Series):
                safe[k] = v.to_dict()
            elif isinstance(v, np.ndarray):
                safe[k] = v.tolist()
            elif isinstance(v, (np.integer,)):
                safe[k] = int(v)
            elif isinstance(v, (np.floating,)):
                safe[k] = float(v)
            elif isinstance(v, dict):
                safe[k] = self._make_context_safe(v)
            elif isinstance(v, (list, tuple)):
                safe[k] = [self._make_context_safe({"_": item})["_"] if isinstance(item, (dict, list)) else item for item in v]
            elif hasattr(v, '__dict__') and not isinstance(v, (str, int, float, bool)):
                # 其他自定义对象，转字符串表示
                safe[k] = str(v)
            else:
                safe[k] = v
        return safe

    def get_context(self) -> Dict[str, Any]:
        """获取当前执行上下文"""
        return self.context.copy()

    def _reset_task_context(self):
        """清理上一轮任务残留的步骤数据，防止 LLM 规划时引用过期变量"""
        # 清理代码解释器注入的变量（df, result, data 等）
        code_vars = self.context.pop("_code_interpreter_vars", set())
        if isinstance(code_vars, set):
            for var_name in code_vars:
                self.context.pop(var_name, None)
        keys_to_clear = []
        for key in self.context:
            if key.startswith("output_") or key.startswith("step_") or key == "_research_analysis" or key == "_workflow_step_descriptions":
                keys_to_clear.append(key)
        for key in keys_to_clear:
            self.context.pop(key, None)
        self.context.pop("data", None)

    def _trim_context(self):
        """裁剪上下文，移除旧的 output_N 条目，只保留最近的"""
        output_keys = sorted(
            [k for k in self.context if k.startswith("output_")],
            key=lambda k: int(k.split("_")[1]) if k.split("_")[1].isdigit() else 0,
            reverse=True
        )
        # 保留最近 30 个 output 条目，删除旧的
        excess = output_keys[30:]
        for key in excess:
            self.context.pop(key, None)
            # 也清理关联的 step 数据
            num = key.split("_")[1]
            for related in [f"step_{num}_result", f"step_{num}_data"]:
                self.context.pop(related, None)
        # 限制历史记录
        if len(self.execution_history) > self._max_history:
            self.execution_history = self.execution_history[-self._max_history:]

    def clear_context(self):
        """清除执行上下文"""
        self.context.clear()
        self.execution_history.clear()
        print("[CLEAR] Execution context cleared")
