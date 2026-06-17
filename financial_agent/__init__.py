"""
金融分析报告生成智能体 (Financial Stock Analysis Agent)

整合三大模块功能:
1. 数据清理模块 - PDF/财报数据提取和清洗
2. 代码解释器模块 - 代码生成、执行、审查和自动修复
3. 金融分析工具模块 - 数据获取、分析、可视化、回测、报告生成

提供端到端的金融分析报告生成能力，支持自然语言交互。
"""

__version__ = "1.0.0"
__author__ = "Finance AI Agent Team"

from .agent import FinancialReportAgent, InteractiveAgent
from .orchestrator import TaskOrchestrator, TaskStep, TaskStatus, WorkflowResult
from .data_cleaning import DataCleaningModule, CleaningResult
from .code_interpreter import CodeInterpreterModule, ExecutionResult, CodeExecutor
from .llm_client import LLMClient, MockLLMClient
from .serialization import safe_json_serialize

__all__ = [
    'FinancialReportAgent',
    'InteractiveAgent',
    'TaskOrchestrator',
    'TaskStep',
    'TaskStatus',
    'WorkflowResult',
    'CleaningResult',
    'ExecutionResult',
    'CodeExecutor',
    'DataCleaningModule',
    'CodeInterpreterModule',
    'LLMClient',
    'MockLLMClient',
]
