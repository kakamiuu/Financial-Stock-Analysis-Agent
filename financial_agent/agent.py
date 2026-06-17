"""
金融分析报告生成智能体 - 主入口模块

整合三大核心能力:
1. 数据清理 - 支持PDF、Excel、CSV等格式的数据提取和清洗
2. 代码解释器 - 自动生成和执行Python代码，支持错误自动修复
3. 金融分析工具 - 数据获取、分析、可视化、回测、报告生成

支持自然语言交互，端到端生成金融分析报告。
"""
import os
import sys
import json
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime

# 处理直接运行此文件的情况
try:
    # 尝试相对导入（作为包的一部分时）
    from .config import AGENT_SYSTEM_PROMPT, get_ppt_output_dir
    from .llm_client import LLMClient, MockLLMClient
    from .data_cleaning import DataCleaningModule, CleaningResult
    from .code_interpreter import CodeInterpreterModule, ExecutionResult
    from .orchestrator import TaskOrchestrator, WorkflowResult, TaskStep
    from .logging_utils import setup_logger, log_event
    from .serialization import safe_json_serialize
except ImportError:
    # 直接运行此文件时给出提示
    print("""
=================================================================
[INFO] This is a module file and should not be run directly.

Please use one of the following methods:

1. Run the main entry point:
   python main_agent.py

2. Run in demo mode:
   python main_agent.py --demo

3. Run a single command:
   python main_agent.py -p "your prompt here"

4. Import and use in your Python code:
   from financial_agent import FinancialReportAgent
   agent = FinancialReportAgent()
   result = agent.run("your task")
=================================================================
    """)
    sys.exit(0)

# 添加finance_report_tools到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from finance_report_tools import tool_registry, ToolExecutor


class FinancialReportAgent:
    """
    金融分析报告生成智能体

    使用示例:
        >>> agent = FinancialReportAgent()
        >>> result = agent.run("分析茅台股票近一年的走势")
        >>> print(result)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        use_mock: bool = False,
        enable_ocr: bool = True,
        enable_code_review: bool = True,
        provider: Optional[str] = None,
        tushare_token: Optional[str] = None
    ):
        """
        初始化智能体

        Args:
            api_key: LLM API密钥
            api_base: LLM API基础URL
            model: LLM模型名称（如 "moonshot-v1-8k" 或 "deepseek-v4-pro"）
            use_mock: 是否使用模拟LLM（用于测试）
            enable_ocr: 是否启用OCR功能
            enable_code_review: 是否启用代码审查
            provider: LLM提供商（"kimi" 或 "deepseek"），仅在未指定 model 时生效
            tushare_token: Tushare API Token（会设置到环境变量供工具使用）
        """
        print("[INIT] Initializing Financial Stock Analysis Agent...")

        # 将 tushare token 注入环境变量，供 data_tools、orchestrator 等模块使用
        if tushare_token:
            os.environ["TUSHARE_TOKEN"] = tushare_token
            print(f"[INIT] Tushare token injected (len={len(tushare_token)})")
        self.logger = setup_logger()
        log_event(self.logger, "agent.init", "Initializing Financial Stock Analysis Agent")

        # 初始化LLM客户端
        if use_mock:
            self.llm_client = MockLLMClient()
            log_event(self.logger, "agent.llm", "Using Mock LLM Client")
            print("[LLM] Using Mock LLM Client")
        else:
            self.llm_client = LLMClient(
                api_key=api_key,
                api_base=api_base,
                model=model,
                provider=provider
            )
            log_event(
                self.logger,
                "agent.llm",
                "LLM Client initialized",
                metadata={"model": self.llm_client.model, "provider": self.llm_client.provider},
            )
            print(f"[LLM] LLM Client initialized (model={self.llm_client.model}, provider={self.llm_client.provider})")

        # 初始化各模块
        self.data_cleaning = DataCleaningModule(enable_ocr=enable_ocr)
        log_event(self.logger, "agent.module", "Data Cleaning Module initialized", metadata={"enable_ocr": enable_ocr})
        print(f"[CLEAN] Data Cleaning Module initialized (OCR: {'enabled' if enable_ocr else 'disabled'})")

        self.code_interpreter = CodeInterpreterModule(
            llm_client=self.llm_client,
            enable_review=enable_code_review
        )
        log_event(self.logger, "agent.module", "Code Interpreter initialized", metadata={"enable_review": enable_code_review})
        print(f"[CODE] Code Interpreter initialized (Review: {'enabled' if enable_code_review else 'disabled'})")

        self.tool_executor = ToolExecutor(tool_registry)
        log_event(self.logger, "agent.module", "Tool Executor initialized", metadata={"tool_count": len(tool_registry.list_tools())})
        print(f"[TOOLS] Tool Executor initialized ({len(tool_registry.list_tools())} tools)")

        # 初始化编排器
        self.orchestrator = TaskOrchestrator(
            llm_client=self.llm_client,
            data_cleaning=self.data_cleaning,
            code_interpreter=self.code_interpreter,
            tool_executor=self.tool_executor
        )
        log_event(self.logger, "agent.module", "Task Orchestrator initialized")
        print("[ORCH] Task Orchestrator initialized")

        # 历史记录
        self.conversation_history: List[Dict[str, str]] = []
        self.session_results: List[WorkflowResult] = []

        log_event(self.logger, "agent.ready", "Agent initialization completed")
        print("[DONE] Agent initialization completed!\n")

    def run(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        clear_context: bool = False
    ) -> WorkflowResult:
        """
        执行用户请求（支持多轮对话）

        Args:
            user_input: 用户输入的自然语言描述
            context: 额外的上下文信息
            clear_context: 是否清除之前的执行上下文（开始新会话）

        Returns:
            WorkflowResult: 工作流执行结果
        """
        log_event(self.logger, "agent.run", "Run started", metadata={"user_input": user_input})

        # 开始新会话时清除上下文
        if clear_context:
            self.clear_history()

        # 添加到对话历史
        self.conversation_history.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now().isoformat()
        })

        # 更新编排器上下文（但不覆盖已有数据）
        if context:
            self.orchestrator.context.update(context)

        # 构建对话历史摘要（给LLM规划用）
        history_summary = []
        for entry in self.conversation_history[-8:]:  # 最近8条
            role = "用户" if entry["role"] == "user" else "系统"
            content = entry["content"]
            # 截断长回复
            if len(content) > 300:
                content = content[:300] + "..."
            history_summary.append(f"[{role}] {content}")

        is_first_turn = len(self.session_results) == 0

        # 执行任务（传入对话历史）
        result = self.orchestrator.execute_workflow(
            user_input,
            conversation_history=history_summary if not is_first_turn else None
        )

        # 保存结果
        self.session_results.append(result)

        # 添加到对话历史
        self.conversation_history.append({
            "role": "assistant",
            "content": self._format_result(result),
            "timestamp": datetime.now().isoformat()
        })

        log_event(
            self.logger,
            "agent.run.complete",
            "Run completed",
            metadata={"success": result.success, "total_time": result.total_time, "error": result.error},
        )

        return result

    def run_stream(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        clear_context: bool = False
    ):
        """流式执行用户请求 — 生成器，yield 进度事件供 Web UI 实时展示"""
        log_event(self.logger, "agent.run.stream", "Stream run started", metadata={"user_input": user_input})

        if clear_context:
            self.clear_history()

        self.conversation_history.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now().isoformat()
        })

        if context:
            self.orchestrator.context.update(context)

        history_summary = []
        for entry in self.conversation_history[-8:]:
            role = "用户" if entry["role"] == "user" else "系统"
            content = entry["content"]
            if len(content) > 300:
                content = content[:300] + "..."
            history_summary.append(f"[{role}] {content}")

        is_first_turn = len(self.session_results) == 0

        for event in self.orchestrator.execute_workflow_stream(
            user_input,
            conversation_history=history_summary if not is_first_turn else None
        ):
            event_type = event[0]
            if event_type == "done":
                result = event[1]
                self.session_results.append(result)
                self.conversation_history.append({
                    "role": "assistant",
                    "content": self._format_result(result),
                    "timestamp": datetime.now().isoformat()
                })
                log_event(self.logger, "agent.run.complete", "Stream run completed",
                          metadata={"success": result.success, "total_time": result.total_time, "error": result.error})
            yield event

    def run_with_plan(
        self,
        user_input: str,
        custom_steps: List[TaskStep]
    ) -> WorkflowResult:
        """
        使用自定义步骤执行任务

        Args:
            user_input: 用户输入
            custom_steps: 自定义执行步骤

        Returns:
            WorkflowResult: 工作流执行结果
        """
        return self.orchestrator.execute_workflow(user_input, steps=custom_steps)

    def analyze_file(
        self,
        file_path: str,
        analysis_prompt: Optional[str] = None
    ) -> WorkflowResult:
        """
        分析文件并生成报告

        Args:
            file_path: 文件路径
            analysis_prompt: 分析提示

        Returns:
            WorkflowResult: 分析结果
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        filename = os.path.basename(file_path)
        ext = os.path.splitext(file_path)[1].lower()

        # 构建分析流程 - 根据文件类型选择不同策略
        steps = [
            TaskStep(
                step_id=1,
                module="data_cleaning",
                tool="read_file",
                description=f"读取文件: {filename}",
                params={"file_path": file_path}
            )
        ]

        if ext in ['.xlsx', '.xls', '.csv']:
            # 表格类文件 → 使用金融分析工具
            steps.append(TaskStep(
                step_id=2,
                module="analysis",
                tool="descriptive_stats",
                description="对提取的数据进行统计分析",
                params={"data": "$output_1.data"},
                dependencies=[1]
            ))
            steps.append(TaskStep(
                step_id=3,
                module="visualization",
                tool="plot_price_chart",
                description="生成数据可视化图表",
                params={"data": "$output_1.data", "title": f"{filename} 数据可视化"},
                dependencies=[1]
            ))
            steps.append(TaskStep(
                step_id=4,
                module="report",
                tool="export_to_ppt",
                description="生成金融分析PPT报告",
                params={
                    "report_structure": {
                        "title": f"金融分析报告 - {filename}",
                        "sections": []
                    },
                    "output_path": os.path.join(
                        get_ppt_output_dir(),
                        f"金融分析报告_{os.path.splitext(filename)[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pptx"
                    )
                },
                dependencies=[1, 2, 3]
            ))
        else:
            # PDF/TXT等文本文件 → 使用研报分析流程
            # 通过 self.run() 让 LLM 规划完整流程（含 analyze_research_report + 股票分析）
            user_prompt = analysis_prompt or f"分析这个研报文件，提取核心观点和推荐标的，并生成高质量的PPT分析报告"
            user_prompt += f"\n报告文件路径: {file_path}"
            return self.run(user_prompt)

        return self.run_with_plan(f"分析文件: {filename}", steps)

    def generate_strategy_report(
        self,
        strategy_name: str,
        symbols: List[str],
        start_date: str,
        end_date: str,
        params: Optional[Dict[str, Any]] = None
    ) -> WorkflowResult:
        """
        生成策略分析报告

        Args:
            strategy_name: 策略名称
            symbols: 股票代码列表
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            params: 策略参数

        Returns:
            WorkflowResult: 策略分析结果
        """
        prompt = f"""
执行以下策略分析并生成报告:
- 策略名称: {strategy_name}
- 股票代码: {', '.join(symbols)}
- 回测区间: {start_date} 至 {end_date}
- 策略参数: {json.dumps(params or {}, ensure_ascii=False)}

请完成:
1. 获取股票数据
2. 执行策略回测
3. 生成回测报告和可视化图表
4. 总结策略表现
"""
        return self.run(prompt)

    def chat(
        self,
        message: str,
        stream: bool = False
    ) -> str:
        """
        与智能体进行对话

        Args:
            message: 用户消息
            stream: 是否流式输出

        Returns:
            str: 智能体回复
        """
        # 简单对话模式 - 直接使用LLM
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT}
        ]

        # 添加历史记录
        for entry in self.conversation_history[-10:]:  # 保留最近10轮
            messages.append({
                "role": entry["role"],
                "content": entry["content"]
            })

        messages.append({"role": "user", "content": message})

        # 调用LLM
        response = self.llm_client.chat(messages)

        # 更新历史
        self.conversation_history.append({
            "role": "user",
            "content": message,
            "timestamp": datetime.now().isoformat()
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().isoformat()
        })

        return response

    def get_tool_list(self) -> List[str]:
        """获取可用工具列表"""
        return tool_registry.list_tools()

    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """获取工具详细信息"""
        return tool_registry.get_tool_info(tool_name)

    def clear_history(self, full: bool = True):
        """清除对话历史。full=False 时只清除对话记录，保留分析数据上下文。"""
        self.conversation_history.clear()
        self.session_results.clear()
        if full:
            self.orchestrator.clear_context()
            print("[CLEAR] Session fully cleared (history + data)")
        else:
            print("[CLEAR] Conversation history cleared (data context preserved)")

    def save_session(self, output_path: str):
        """保存会话记录"""
        session_data = {
            "timestamp": datetime.now().isoformat(),
            "conversation_history": self.conversation_history,
            "results": [
                {
                    "task_id": r.task_id,
                    "success": r.success,
                    "total_time": r.total_time,
                    "steps": [s.to_dict() for s in r.steps]
                }
                for r in self.session_results
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)

        print(f"[SAVE] Session saved: {output_path}")

    def _format_result(self, result: WorkflowResult) -> str:
        """格式化结果用于显示"""
        if result.success:
            return f"任务执行成功，共{len(result.steps)}个步骤，总耗时{result.total_time:.2f}秒"
        else:
            return f"任务执行失败: {result.error}"


class InteractiveAgent:
    """交互式智能体 - 提供对话界面"""

    def __init__(self, agent: FinancialReportAgent = None, **kwargs):
        self.agent = agent or FinancialReportAgent(**kwargs)

    def start(self):
        """启动交互式会话（支持多轮对话）"""
        print("\n" + "="*60)
        print("Financial Stock Analysis Agent - Interactive Mode")
        print("="*60)
        print("Commands:")
        print("  /help   - Show help")
        print("  /tools  - Show available tools")
        print("  /clear  - Clear conversation (keep data)")
        print("  /new    - Start a fresh session")
        print("  /status - Show session status")
        print("  /exit   - Exit")
        print("="*60)
        print("Tip: 首次分析后可直接追加请求，如 '再加个布林带'")
        print("="*60 + "\n")

        while True:
            try:
                user_input = input("\n[USER] ").strip()

                if not user_input:
                    continue

                if user_input == "/exit":
                    print("[BYE] Goodbye!")
                    break

                if user_input == "/help":
                    self._show_help()
                    continue

                if user_input == "/tools":
                    self._show_tools()
                    continue

                if user_input == "/clear":
                    self.agent.clear_history(full=False)
                    continue

                if user_input == "/new":
                    self.agent.clear_history(full=True)
                    continue

                if user_input == "/status":
                    self._show_status()
                    continue

                # 执行请求
                result = self.agent.run(user_input)

                # 显示结果
                if result.success:
                    print(f"\n[AGENT] Task executed successfully!")
                    if result.final_output:
                        print(f"\n[RESULT]:")
                        print(safe_json_serialize(result.final_output))
                else:
                    print(f"\n[AGENT] Task failed - {result.error}")

            except KeyboardInterrupt:
                print("\n[BYE] Goodbye!")
                break
            except Exception as e:
                print(f"\n[ERROR] {e}")

    def _show_help(self):
        """显示帮助信息"""
        print("""
[HELP] Multi-turn Conversation Mode:

1. First request: "分析贵州茅台的股票"
   → Agent fetches data, generates full analysis + PPT

2. Follow-up: "再加个布林带"
   → Agent detects existing data, adds only Bollinger chart

3. Follow-up: "换成后复权重新分析"
   → Agent re-fetches data with hfq, regenerates

Commands:
  /help   - Show this help
  /tools  - Show available tools (79 total)
  /clear  - Clear conversation history (keep data cache)
  /new    - Start a fresh session (clear everything)
  /status - Show current session state
  /exit   - Exit program
        """)

    def _show_status(self):
        """显示当前会话状态"""
        ctx = self.agent.orchestrator.context
        data_keys = [k for k in ctx if not k.startswith("_")]
        history_len = len(self.agent.conversation_history)
        results_len = len(self.agent.session_results)
        print(f"\n[STATUS] Session State:")
        print(f"  Conversation turns: {history_len // 2}")
        print(f"  Completed runs: {results_len}")
        print(f"  Cached data keys: {len(data_keys)}")
        if data_keys:
            print(f"  Keys: {', '.join(sorted(data_keys)[:10])}" +
                  (f" ... and {len(data_keys)-10} more" if len(data_keys) > 10 else ""))
        else:
            print(f"  (no cached data — run a stock analysis first)")

    def _show_tools(self):
        """显示可用工具"""
        tools = self.agent.get_tool_list()
        print(f"\n[TOOLS] Available tools ({len(tools)}):")
        for tool_name in sorted(tools):
            info = self.agent.get_tool_info(tool_name)
            if info:
                print(f"  - {tool_name}: {info.get('description', 'No description')}")


# 当用户尝试直接运行此文件时给出提示
if __name__ == "__main__":
    print("""
[INFO] This is a module file and should not be run directly.

Please use one of the following methods:

1. Run the main entry point:
   python main_agent.py

2. Run in demo mode:
   python main_agent.py --demo

3. Run a single command:
   python main_agent.py -p "your prompt here"

4. Import and use in your Python code:
   from financial_agent import FinancialReportAgent
   agent = FinancialReportAgent()
   result = agent.run("your task")
    """)
