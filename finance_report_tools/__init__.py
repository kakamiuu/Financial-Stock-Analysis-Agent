"""
金融分析报告生成工具库

本工具库为大模型生成金融分析报告提供标准化的工具调用接口，
参考华泰金工研报模板设计，支持数据获取、预处理、统计分析、
可视化、回测和报告生成等全流程功能。

主要模块:
- data_tools: 数据获取工具
- preprocess_tools: 数据预处理工具
- analysis_tools: 统计分析工具
- visualization_tools: 可视化工具
- backtest_tools: 回测工具
- report_tools: 报告生成工具
- tool_registry: 工具注册中心
"""

__version__ = "0.8.0"
__author__ = "Finance AI Agent"

from .tool_registry import ToolRegistry, ToolExecutor
from .data_tools import DataToolSet
from .preprocess_tools import PreprocessToolSet
from .analysis_tools import AnalysisToolSet
from .visualization_tools import VisualizationToolSet
from .backtest_tools import BacktestToolSet
from .report_tools import ReportToolSet
from .cycle_analysis_tools import CycleAnalysisToolSet

# 全局工具注册器实例
tool_registry = ToolRegistry()

# 注册所有工具集
def register_all_tools():
    """注册所有工具到全局注册器"""
    DataToolSet.register(tool_registry)
    PreprocessToolSet.register(tool_registry)
    AnalysisToolSet.register(tool_registry)
    VisualizationToolSet.register(tool_registry)
    BacktestToolSet.register(tool_registry)
    ReportToolSet.register(tool_registry)
    CycleAnalysisToolSet.register(tool_registry)

# 初始化时自动注册
register_all_tools()

__all__ = [
    'tool_registry',
    'ToolRegistry',
    'ToolExecutor',
    'DataToolSet',
    'PreprocessToolSet',
    'AnalysisToolSet',
    'VisualizationToolSet',
    'BacktestToolSet',
    'ReportToolSet',
]
