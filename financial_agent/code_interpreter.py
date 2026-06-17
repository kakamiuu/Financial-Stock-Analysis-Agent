"""
代码解释器模块 - 整合自代码解释器功能
功能: 代码生成、执行、审查、错误修复
"""
import os
import re
import sys
import io
import traceback
import contextlib
import pickle
import base64
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import Process, Queue

from .config import MAX_RETRIES, ENABLE_CODE_REVIEW, CODE_TIMEOUT
from .llm_client import LLMClient


def _exec_target(code: str, context_dict: Dict[str, Any], result_queue: Queue):
    """模块级函数：在子进程中执行代码，结果通过Queue返回"""
    namespace = {'__builtins__': __builtins__.copy()}
    if context_dict:
        namespace.update(context_dict)
    output = ""
    error = ""
    try:
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        with contextlib.redirect_stdout(stdout_capture):
            with contextlib.redirect_stderr(stderr_capture):
                exec(code, namespace)
        output = stdout_capture.getvalue()
        error = stderr_capture.getvalue()
        # 提取变量 — 只传回可序列化的简单信息
        variables = {}
        for k, v in namespace.items():
            if k.startswith('_') or k == '__builtins__':
                continue
            try:
                # 先用 pickle 测试可序列化性
                pickle.dumps(v)
                variables[k] = v
            except (TypeError, pickle.PicklingError):
                variables[k] = str(v)[:1000]
        result_queue.put({
            "success": True,
            "output": output,
            "error": error,
            "variables": variables
        })
    except Exception as e:
        result_queue.put({
            "success": False,
            "output": output,
            "error": f"{str(e)}\n{traceback.format_exc()}",
            "variables": {}
        })


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool
    code: str
    output: str
    error: str
    retry_count: int
    execution_time: float
    variables: Dict[str, Any] = None

    def __post_init__(self):
        if self.variables is None:
            self.variables = {}

    def __str__(self):
        status = "✅ 成功" if self.success else "❌ 失败"
        output_str = f"\n📤 输出:\n{self.output}" if self.output else "\n📤 输出: (无)"
        error_str = f"\n❌ 错误:\n{self.error}" if self.error else ""
        return f"执行{status} (重试{self.retry_count}次, 耗时{self.execution_time:.2f}s){output_str}{error_str}"


class CodeExecutor:
    """代码执行器 - 在受限命名空间中执行Python代码"""

    # 允许的内置函数白名单
    _SAFE_BUILTINS = {
        # 基础
        'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes',
        'callable', 'chr', 'complex', 'dict', 'dir', 'divmod', 'enumerate',
        'filter', 'float', 'format', 'frozenset', 'getattr', 'hasattr',
        'hash', 'hex', 'id', 'int', 'isinstance', 'issubclass', 'iter',
        'len', 'list', 'map', 'max', 'memoryview', 'min', 'next', 'object',
        'oct', 'ord', 'pow', 'print', 'property', 'range', 'repr',
        'reversed', 'round', 'set', 'slice', 'sorted', 'staticmethod',
        'str', 'sum', 'super', 'tuple', 'type', 'vars', 'zip',
        # import 支持（CodeReviewer 已拦截危险模式）
        '__import__',
        # 异常
        'BaseException', 'Exception', 'ValueError', 'TypeError', 'KeyError',
        'IndexError', 'RuntimeError', 'StopIteration', 'ArithmeticError',
        'ZeroDivisionError', 'ImportError', 'AttributeError', 'NameError',
        'OSError', 'IOError', 'FileNotFoundError',
    }

    def __init__(self, timeout: int = CODE_TIMEOUT):
        self.timeout = timeout
        self._build_safe_namespace()

    def _build_safe_namespace(self):
        """构建受限的全局命名空间"""
        safe = {'__builtins__': {}}
        for name in self._SAFE_BUILTINS:
            if name in __builtins__:
                safe['__builtins__'][name] = __builtins__[name]
            elif name in dir(__builtins__):
                safe['__builtins__'][name] = getattr(__builtins__, name)
        self.execution_namespace = safe

    def execute(
        self,
        code: str,
        context: Dict[str, Any] = None,
        capture_output: bool = True
    ) -> ExecutionResult:
        """在受限命名空间中执行Python代码（子进程隔离 + 超时控制）"""
        start_time = datetime.now()

        # 清理context中的不可序列化对象，避免pickle失败
        safe_context = None
        if context:
            safe_context = {}
            for k, v in context.items():
                try:
                    pickle.dumps(v)
                    safe_context[k] = v
                except (TypeError, pickle.PicklingError):
                    safe_context[k] = None  # 不可序列化的对象传 None

        if capture_output:
            # 子进程隔离执行 + 超时控制
            result_queue = Queue()
            proc = Process(
                target=_exec_target,
                args=(code, safe_context, result_queue)
            )
            proc.start()
            proc.join(timeout=self.timeout)

            if proc.is_alive():
                # 超时 — 强制终止
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()  # terminate后仍存活则强杀
                    proc.join(timeout=5)
                execution_time = (datetime.now() - start_time).total_seconds()
                return ExecutionResult(
                    success=False,
                    code=code,
                    output="",
                    error=f"代码执行超时 ({self.timeout}s)，已被强制终止。请优化代码或增加超时时间 (CODE_TIMEOUT={CODE_TIMEOUT})",
                    retry_count=0,
                    execution_time=execution_time
                )

            if not result_queue.empty():
                proc_data = result_queue.get()
                execution_time = (datetime.now() - start_time).total_seconds()
                if proc_data.get("success"):
                    return ExecutionResult(
                        success=True,
                        code=code,
                        output=proc_data.get("output", ""),
                        error=proc_data.get("error", ""),
                        retry_count=0,
                        execution_time=execution_time,
                        variables=proc_data.get("variables", {})
                    )
                else:
                    return ExecutionResult(
                        success=False,
                        code=code,
                        output=proc_data.get("output", ""),
                        error=proc_data.get("error", "未知错误"),
                        retry_count=0,
                        execution_time=execution_time
                    )
            else:
                execution_time = (datetime.now() - start_time).total_seconds()
                return ExecutionResult(
                    success=False,
                    code=code,
                    output="",
                    error=f"子进程异常退出，无返回结果",
                    retry_count=0,
                    execution_time=execution_time
                )
        else:
            # 直接执行模式（仅用于简单代码，不捕获输出）
            namespace = self.execution_namespace.copy()
            if safe_context:
                namespace.update({k: v for k, v in safe_context.items() if v is not None})

            try:
                exec(code, namespace)
                execution_time = (datetime.now() - start_time).total_seconds()
                variables = {
                    k: v for k, v in namespace.items()
                    if not k.startswith('_') and k != '__builtins__'
                }
                return ExecutionResult(
                    success=True, code=code, output="", error="",
                    retry_count=0, execution_time=execution_time, variables=variables
                )
            except Exception as e:
                execution_time = (datetime.now() - start_time).total_seconds()
                return ExecutionResult(
                    success=False, code=code, output="",
                    error=f"{str(e)}\n{traceback.format_exc()}",
                    retry_count=0, execution_time=execution_time
                )

    def execute_with_retry(
        self,
        code: str,
        llm_client: LLMClient,
        context: Dict[str, Any] = None,
        max_retries: int = MAX_RETRIES
    ) -> ExecutionResult:
        """执行代码，失败时自动修复并重试"""
        result = self.execute(code, context)

        retry_count = 0
        while not result.success and retry_count < max_retries:
            retry_count += 1
            print(f"⚠️ 执行失败，正在进行第{retry_count}次修复...")

            # 使用LLM修复代码
            fixed_code = llm_client.fix_code(result.code, result.error)

            if fixed_code == result.code:
                print("⚠️ 代码未变化，停止重试")
                break

            # 重新执行
            result = self.execute(fixed_code, context)
            result.retry_count = retry_count

        return result


class CodeReviewer:
    """代码审查器 - 检查代码安全性和规范性"""

    # 危险模式：匹配任一即阻止执行
    BLOCKED_PATTERNS = [
        # 系统命令执行
        r'\bos\s*\.\s*system\s*\(',
        r'\b(subprocess|commands)\s*\.',
        r'\bos\s*\.\s*popen\s*\(',
        # 动态代码执行
        r'\beval\s*\(',
        r'\bexec\s*\(',
        r'\bcompile\s*\(',
        r'\b__import__\s*\(',
        r'\bimportlib\s*\.',
        r'\bimport__\s*\(',
        # 危险的文件操作
        r'\b(os|shutil)\s*\.\s*(remove|rmdir|rmtree|unlink|move|copy)\s*\(',
        # 网络（数据外泄风险）
        r'\b(socket|ftplib|smtplib|http\.client)\s*\.',
        # 进程操作
        r'\bos\s*\.\s*(kill|chmod|chown|setuid|setgid)\s*\(',
        r'\bctypes\s*\.',

    ]
    # 告警但不阻止的模式
    WARNING_PATTERNS = [
        (r'\bopen\s*\(', "文件操作 — 确保路径安全且不泄露敏感文件"),
        (r'\brequests\s*\.', "HTTP 网络请求 — 确保不发送敏感数据到外部"),
        (r'\burllib', "HTTP 网络请求 — 确保不发送敏感数据到外部"),
    ]

    def review(self, code: str) -> Dict[str, Any]:
        """审查代码，返回 (passed, issues, warnings)"""
        issues = []

        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, code):
                issues.append(f"禁止的危险操作: {pattern}")

        warnings = []
        for pattern, desc in self.WARNING_PATTERNS:
            if re.search(pattern, code):
                warnings.append(desc)

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "code_length": len(code)
        }


class CodeInterpreterModule:
    """代码解释器模块 - 整合代码生成、执行、审查和修复"""

    def __init__(
        self,
        llm_client: LLMClient = None,
        enable_review: bool = ENABLE_CODE_REVIEW,
        max_retries: int = MAX_RETRIES
    ):
        self.llm_client = llm_client
        self.executor = CodeExecutor()
        self.reviewer = CodeReviewer()
        self.enable_review = enable_review
        self.max_retries = max_retries

        # 回调函数
        self.on_code_generated: Optional[Callable[[str], None]] = None
        self.on_execution_start: Optional[Callable[[], None]] = None
        self.on_execution_end: Optional[Callable[[ExecutionResult], None]] = None

    def generate_and_execute(
        self,
        prompt: str,
        context: Dict[str, Any] = None,
        available_tools: str = "",
        auto_fix: bool = True
    ) -> ExecutionResult:
        """生成代码并执行"""
        if not self.llm_client:
            raise ValueError("LLM客户端未设置")

        print(f"🤖 正在生成代码...")

        code = self.llm_client.generate_code(
            prompt=prompt,
            context=context,
            available_tools=available_tools
        )

        if self.on_code_generated:
            self.on_code_generated(code)

        print(f"✅ 代码生成完成")

        # 代码审查 — 不通过则直接拒绝执行
        if self.enable_review:
            review_result = self.reviewer.review(code)
            for warning in review_result.get("warnings", []):
                print(f"⚠️ 代码审查提示: {warning}")
            if not review_result["passed"]:
                issues_text = "; ".join(review_result["issues"])
                print(f"⛔ 代码审查未通过，拒绝执行: {issues_text}")
                return ExecutionResult(
                    success=False,
                    code=code,
                    output="",
                    error=f"代码安全审查未通过: {issues_text}",
                    retry_count=0,
                    execution_time=0.0
                )

        if self.on_execution_start:
            self.on_execution_start()

        if auto_fix:
            result = self.executor.execute_with_retry(
                code=code,
                llm_client=self.llm_client,
                context=context,
                max_retries=self.max_retries
            )
        else:
            result = self.executor.execute(code, context)

        if self.on_execution_end:
            self.on_execution_end(result)

        return result

    def execute_code(
        self,
        code: str,
        context: Dict[str, Any] = None,
        auto_fix: bool = False
    ) -> ExecutionResult:
        """直接执行代码"""
        if self.enable_review:
            review_result = self.reviewer.review(code)
            for warning in review_result.get("warnings", []):
                print(f"⚠️ 代码审查提示: {warning}")
            if not review_result["passed"]:
                issues_text = "; ".join(review_result["issues"])
                print(f"⛔ 代码审查未通过，拒绝执行: {issues_text}")
                return ExecutionResult(
                    success=False,
                    code=code,
                    output="",
                    error=f"代码安全审查未通过: {issues_text}",
                    retry_count=0,
                    execution_time=0.0
                )

        if auto_fix and self.llm_client:
            return self.executor.execute_with_retry(
                code=code,
                llm_client=self.llm_client,
                context=context,
                max_retries=self.max_retries
            )
        else:
            return self.executor.execute(code, context)

    def fix_code(self, code: str, error: str) -> str:
        """修复代码错误"""
        if not self.llm_client:
            raise ValueError("LLM客户端未设置")
        return self.llm_client.fix_code(code, error)
