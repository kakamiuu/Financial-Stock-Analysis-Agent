"""
工具注册中心模块

提供工具注册、发现、调度的核心功能，支持大模型通过自然语言描述调用工具。
"""

import json
import inspect
import hashlib
import time
import threading
from typing import Dict, List, Any, Callable, Optional, Type
from dataclasses import dataclass, field
from functools import wraps
import traceback


@dataclass
class ToolMetadata:
    """工具元数据"""
    name: str
    description: str
    category: str  # 工具类别: data, preprocess, analysis, visualization, backtest, report
    parameters: Dict[str, Any]  # 参数schema
    return_type: str  # 返回值类型描述
    examples: List[str] = field(default_factory=list)  # 使用示例
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "parameters": self.parameters,
            "return_type": self.return_type,
            "examples": self.examples
        }


class Tool:
    """工具包装类"""
    
    def __init__(self, func: Callable, metadata: ToolMetadata):
        self.func = func
        self.metadata = metadata
        
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)
    
    def execute(self, params: Dict[str, Any]) -> Any:
        """执行工具调用"""
        try:
            # 参数验证
            self._validate_params(params)
            # 执行函数
            result = self.func(**params)
            # 检查函数返回值是否包含 error 字段（工具内部错误不应伪装为成功）
            if isinstance(result, dict) and "error" in result:
                return {
                    "success": False,
                    "error": result["error"],
                    "tool_name": self.metadata.name
                }
            return {
                "success": True,
                "result": result,
                "tool_name": self.metadata.name
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
                "tool_name": self.metadata.name
            }
    
    def _validate_params(self, params: Dict[str, Any]):
        """参数验证"""
        sig = inspect.signature(self.func)
        required_params = [
            name for name, param in sig.parameters.items()
            if param.default == inspect.Parameter.empty and param.kind == param.KEYWORD_ONLY
        ]
        
        for param in required_params:
            if param not in params:
                raise ValueError(f"Missing required parameter: {param}")


class ToolRegistry:
    """工具注册中心"""
    
    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        self._categories: Dict[str, List[str]] = {
            "data": [],
            "preprocess": [],
            "analysis": [],
            "visualization": [],
            "backtest": [],
            "report": []
        }
    
    def register(self, tool: Tool) -> None:
        """注册工具"""
        self._tools[tool.metadata.name] = tool
        category = tool.metadata.category
        if category in self._categories:
            if tool.metadata.name not in self._categories[category]:
                self._categories[category].append(tool.metadata.name)
    
    def get_tool(self, name: str) -> Optional[Tool]:
        """获取工具"""
        return self._tools.get(name)
    
    def list_tools(self, category: Optional[str] = None) -> List[str]:
        """列出所有工具名称"""
        if category:
            return self._categories.get(category, [])
        return list(self._tools.keys())
    
    def get_tool_info(self, name: str) -> Optional[Dict]:
        """获取工具信息"""
        tool = self._tools.get(name)
        if tool:
            return tool.metadata.to_dict()
        return None
    
    def get_all_tools_info(self, category: Optional[str] = None) -> List[Dict]:
        """获取所有工具信息"""
        tool_names = self.list_tools(category)
        return [self.get_tool_info(name) for name in tool_names if self.get_tool_info(name)]
    
    def search_tools(self, keyword: str) -> List[Dict]:
        """根据关键词搜索工具"""
        results = []
        for name, tool in self._tools.items():
            if (keyword.lower() in name.lower() or 
                keyword.lower() in tool.metadata.description.lower()):
                results.append(tool.metadata.to_dict())
        return results
    
    def execute(self, tool_name: str, params: Dict[str, Any]) -> Dict:
        """执行工具调用"""
        tool = self.get_tool(tool_name)
        if not tool:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' not found",
                "available_tools": self.list_tools()
            }
        return tool.execute(params)


class ToolExecutor:
    """工具执行器，支持链式调用、结果缓存和错误处理"""

    # 缓存配置: 各类工具的TTL（秒）
    _CACHE_TTL = {
        "data": 3600,        # 数据获取: 1小时
        "preprocess": 7200,  # 预处理: 2小时（输入数据不变则结果不变）
        "analysis": 7200,    # 分析: 2小时
        "visualization": 3600,  # 可视化: 1小时
        "backtest": 1800,    # 回测: 30分钟（参数调优场景频繁变化）
        "report": 0,         # 报告生成: 不缓存（总是需要最新输出）
    }

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.execution_history: List[Dict] = []
        self.context: Dict[str, Any] = {}  # 执行上下文，用于保存中间结果
        self._cache: Dict[str, tuple] = {}  # key -> (timestamp, result)
        self._cache_lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    @staticmethod
    def _cache_key(tool_name: str, params: Dict[str, Any]) -> str:
        """生成缓存键: tool_name + 参数的稳定哈希"""
        try:
            param_str = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            param_str = str(sorted(params.items()))
        digest = hashlib.sha256(param_str.encode()).hexdigest()[:16]
        return f"{tool_name}:{digest}"

    def _get_cache_ttl(self, tool_name: str) -> int:
        """获取工具的缓存TTL（秒），0表示不缓存"""
        tool_info = self.registry.get_tool_info(tool_name)
        if tool_info:
            category = tool_info.get("category", "")
            return self._CACHE_TTL.get(category, 0)
        return 0

    def execute(self, tool_name: str, params: Dict[str, Any],
                save_as: Optional[str] = None, skip_cache: bool = False) -> Any:
        """
        执行单个工具（带缓存）

        Args:
            tool_name: 工具名称
            params: 工具参数，支持使用$符号引用上下文变量
            save_as: 结果保存到上下文的键名
            skip_cache: 是否跳过缓存
        """
        # 解析参数中的上下文引用
        resolved_params = self._resolve_params(params)

        # 检查缓存
        cache_ttl = self._get_cache_ttl(tool_name)
        if not skip_cache and cache_ttl > 0:
            cache_key = self._cache_key(tool_name, resolved_params)
            with self._cache_lock:
                if cache_key in self._cache:
                    cached_time, cached_result = self._cache[cache_key]
                    if time.time() - cached_time < cache_ttl:
                        self._cache_hits += 1
                        if save_as and cached_result.get("success"):
                            self.context[save_as] = cached_result.get("result")
                        print(f"[CACHE] Hit: {tool_name} (saved {time.time() - cached_time:.0f}s ago)")
                        return cached_result
                    else:
                        del self._cache[cache_key]

        self._cache_misses += 1

        # 执行工具
        result = self.registry.execute(tool_name, resolved_params)

        # 记录执行历史
        self.execution_history.append({
            "tool_name": tool_name,
            "params": resolved_params,
            "result": result
        })

        # 写入缓存
        if not skip_cache and cache_ttl > 0 and result.get("success"):
            cache_key = self._cache_key(tool_name, resolved_params)
            with self._cache_lock:
                self._cache[cache_key] = (time.time(), result)

        # 保存到上下文
        if save_as and result.get("success"):
            self.context[save_as] = result.get("result")

        return result

    def get_cache_stats(self) -> Dict[str, int]:
        """获取缓存统计"""
        with self._cache_lock:
            total = self._cache_hits + self._cache_misses
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "entries": len(self._cache),
                "ratio": f"{self._cache_hits / max(1, total) * 100:.1f}%"
            }

    def clear_cache(self):
        """清空缓存但不影响上下文"""
        with self._cache_lock:
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def execute_pipeline(self, steps: List[Dict]) -> List[Dict]:
        """
        执行工具流水线

        Args:
            steps: 步骤列表，每个步骤包含tool_name, params, save_as
        """
        results = []
        for step in steps:
            result = self.execute(
                step["tool_name"],
                step.get("params", {}),
                step.get("save_as")
            )
            results.append(result)
            if not result.get("success"):
                break  # 出错时停止执行
        return results

    def _resolve_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """解析参数中的上下文引用"""
        resolved = {}
        for key, value in params.items():
            if isinstance(value, str) and value.startswith("$"):
                # 引用上下文变量
                var_name = value[1:]
                resolved[key] = self.context.get(var_name)
            elif isinstance(value, dict):
                resolved[key] = self._resolve_params(value)
            elif isinstance(value, list):
                resolved[key] = [
                    self._resolve_params({"_": item}).get("_") if isinstance(item, dict) else
                    self.context.get(item[1:]) if isinstance(item, str) and item.startswith("$") else
                    item
                    for item in value
                ]
            else:
                resolved[key] = value
        return resolved

    def get_context(self, key: Optional[str] = None) -> Any:
        """获取上下文变量"""
        if key:
            return self.context.get(key)
        return self.context

    def clear_context(self):
        """清空上下文"""
        self.context.clear()
        self.execution_history.clear()


def tool_decorator(name: str, description: str, category: str, 
                   parameters: Dict[str, Any], return_type: str,
                   examples: Optional[List[str]] = None):
    """工具装饰器，用于快速创建工具"""
    def decorator(func: Callable) -> Tool:
        metadata = ToolMetadata(
            name=name,
            description=description,
            category=category,
            parameters=parameters,
            return_type=return_type,
            examples=examples or []
        )
        return Tool(func, metadata)
    return decorator


def create_param_schema(param_type: str, description: str, 
                       required: bool = True, default: Any = None,
                       enum: Optional[List[Any]] = None) -> Dict:
    """创建参数Schema"""
    schema = {
        "type": param_type,
        "description": description,
        "required": required
    }
    if default is not None:
        schema["default"] = default
    if enum is not None:
        schema["enum"] = enum
    return schema
