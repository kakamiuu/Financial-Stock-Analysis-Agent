"""
大模型客户端模块 - 统一封装LLM调用
支持 Kimi (Moonshot) 和 DeepSeek 等多家 LLM 提供商
"""
import json
import time
import re
from typing import Dict, Any, List, Optional, Callable
import requests

from .config import (
    LLM_API_KEY, LLM_API_BASE, LLM_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS,
    LLM_PROVIDER,
    KIMI_API_KEY, KIMI_API_BASE, KIMI_MODEL,
    DEEPSEEK_API_KEY, DEEPSEEK_API_BASE, DEEPSEEK_MODEL,
    AGENT_SYSTEM_PROMPT, TASK_PLANNING_PROMPT,
    CODE_GENERATION_PROMPT, ERROR_FIX_PROMPT
)


class LLMClient:
    """大模型客户端"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
        provider: Optional[str] = None
    ):
        # 如果传入了 model，尝试根据模型名自动推断提供商
        if model is not None:
            self.model = model
            # 根据模型名自动匹配提供商和 API Base
            inferred_provider = self._infer_provider_from_model(model)
            if inferred_provider == "deepseek":
                self.api_key = api_key or DEEPSEEK_API_KEY
                self.api_base = api_base or DEEPSEEK_API_BASE
            else:
                self.api_key = api_key or KIMI_API_KEY
                self.api_base = api_base or KIMI_API_BASE
        else:
            # 使用配置文件中的默认提供商
            provider = provider or LLM_PROVIDER
            if provider == "deepseek":
                self.api_key = api_key or DEEPSEEK_API_KEY
                self.api_base = api_base or DEEPSEEK_API_BASE
                self.model = model or DEEPSEEK_MODEL
            else:
                self.api_key = api_key or KIMI_API_KEY
                self.api_base = api_base or KIMI_API_BASE
                self.model = model or KIMI_MODEL

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.provider = self._infer_provider_from_model(self.model)

        if not self.api_key:
            print(f"[!] 警告: 未设置API密钥，请在.env文件中设置对应提供商的API_KEY")
            print(f"   当前模型: {self.model}, 提供商: {self.provider}")

    @staticmethod
    def _infer_provider_from_model(model: str) -> str:
        """根据模型名推断提供商"""
        model_lower = model.lower()
        if any(kw in model_lower for kw in ["deepseek"]):
            return "deepseek"
        # 默认归为 kimi (moonshot)
        return "kimi"

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """发送聊天请求"""
        if not self.api_key:
            raise ValueError("API密钥未设置")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens
        }

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content']
        except Exception as e:
            raise Exception(f"LLM API调用失败: {str(e)}")

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ):
        """流式聊天 — 生成器，逐块yield内容"""
        if not self.api_key:
            raise ValueError("API密钥未设置")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True
        }

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=300,
                stream=True
            )
            response.raise_for_status()

            full_content = ""
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]  # remove "data: " prefix
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        full_content += content
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

        except Exception as e:
            yield f"\n[STREAM ERROR] {str(e)}"

    def generate_task_plan(self, user_input: str,
                           conversation_history: List[str] = None,
                           context_summary: str = "",
                           tool_signatures: str = "",
                           planning_prompt: str = None) -> Dict[str, Any]:
        """生成任务执行计划（支持多轮对话上下文和动态工具签名）"""
        history_section = ""
        context_section = ""

        has_history = conversation_history and len(conversation_history) > 0
        has_context = bool(context_summary and context_summary != "（空，无缓存数据）")

        if has_history:
            recent = conversation_history[-6:]
            history_section = "=== 对话历史 ===\n" + "\n".join(recent)
        else:
            history_section = "=== 对话历史 ===\n（新会话，无历史）"

        if has_context:
            context_section = f"=== 当前已有数据（直接引用，不要重新获取） ===\n{context_summary}"

        if has_context and has_history:
            history_section += "\n\n**这是追加操作！** 数据已在上下文中，你只需规划新增步骤（如加几张图表），用上面的 $output_N 引用已有数据。不要加 get_stock_data、descriptive_stats 等重复步骤。**最后一步必须是 export_to_ppt**，这样新增图表才会打包进报告。"
        elif has_context:
            context_section += "\n\n数据已就绪，直接引用，跳过数据获取步骤。"

        tool_count = tool_signatures.count('\n  ') if tool_signatures else 0

        prompt_template = planning_prompt or TASK_PLANNING_PROMPT
        prompt = prompt_template.format(
            user_input=user_input,
            history_section=history_section,
            context_section=context_section,
            tool_signatures=tool_signatures,
            tool_count=tool_count,
        )
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        response = self.chat(messages, max_tokens=8000)

        # 尝试直接解析
        plan = self._extract_json(response)
        if plan is not None and isinstance(plan, dict) and "steps" in plan:
            return plan

        # JSON 修复: 尝试修补被截断的 JSON
        repaired = self._repair_truncated_json(response)
        if repaired is not None and isinstance(repaired, dict) and "steps" in repaired:
            print("[PLAN] JSON was truncated, repaired successfully")
            return repaired

        # 所有策略都失败，记录完整原始响应方便调试
        print(f"[WARN] LLM计划解析失败，原始响应(前500字符): {response[:500]}")
        print(f"[WARN] 原始响应(后200字符): ...{response[-200:]}")
        raise ValueError(f"无法解析任务计划，原始响应已打印到日志")

    def generate_task_plan_stream(self, user_input: str,
                                  conversation_history: List[str] = None,
                                  context_summary: str = "",
                                  tool_signatures: str = ""):
        """流式生成任务执行计划 — 生成器，yield (event_type, data)"""
        history_section = ""
        context_section = ""

        has_history = conversation_history and len(conversation_history) > 0
        has_context = bool(context_summary and context_summary != "（空，无缓存数据）")

        if has_history:
            recent = conversation_history[-6:]
            history_section = "=== 对话历史 ===\n" + "\n".join(recent)
        else:
            history_section = "=== 对话历史 ===\n（新会话，无历史）"

        if has_context:
            context_section = f"=== 当前已有数据（直接引用，不要重新获取） ===\n{context_summary}"

        if has_context and has_history:
            history_section += "\n\n**这是追加操作！** 数据已在上下文中，你只需规划新增步骤（如加几张图表），用上面的 $output_N 引用已有数据。不要加 get_stock_data、descriptive_stats 等重复步骤。**最后一步必须是 export_to_ppt**，这样新增图表才会打包进报告。"
        elif has_context:
            context_section += "\n\n数据已就绪，直接引用，跳过数据获取步骤。"

        tool_count = tool_signatures.count('\n  ') if tool_signatures else 0

        prompt = TASK_PLANNING_PROMPT.format(
            user_input=user_input,
            history_section=history_section,
            context_section=context_section,
            tool_signatures=tool_signatures,
            tool_count=tool_count,
        )
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        yield ("status", "正在分析需求并规划任务步骤...")

        try:
            full_response = ""
            for chunk in self.chat_stream(messages, max_tokens=8000):
                full_response += chunk
                yield ("chunk", chunk)

            # 解析最终的完整响应
            plan = self._extract_json(full_response)
            if plan is not None and isinstance(plan, dict) and "steps" in plan:
                yield ("plan", plan)
                return

            repaired = self._repair_truncated_json(full_response)
            if repaired is not None and isinstance(repaired, dict) and "steps" in repaired:
                print("[PLAN] JSON was truncated, repaired successfully")
                yield ("plan", repaired)
                return

            yield ("error", f"无法解析任务计划，LLM返回格式异常")

        except Exception as e:
            yield ("error", f"LLM流式调用失败: {str(e)}")

    def _extract_json(self, text: str) -> Optional[Any]:
        """从文本中提取JSON对象，尝试多种策略，返回解析后的Python对象"""
        # 策略1: 尝试直接解析
        try:
            result = json.loads(text)
            return result
        except (json.JSONDecodeError, TypeError):
            pass

        # 策略2: 尝试从 ```json ... ``` 代码块中提取
        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 策略3: 尝试从 ``` ... ``` 代码块中提取
        json_match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # 策略4: 查找最外层花括号对（使用栈匹配）
        start = text.find('{')
        if start >= 0:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i+1])
                        except json.JSONDecodeError:
                            pass

        # 策略5: 修复常见LLM JSON格式问题后重试
        json_like = text
        # 找到 { 到 } 的区间
        brace_start = json_like.find('{')
        brace_end = json_like.rfind('}')
        if brace_start >= 0 and brace_end > brace_start:
            json_like = json_like[brace_start:brace_end + 1]
            # 修复1: 移除字符串值内的换行（在引号之间的换行）
            # 匹配 "key": "value with
            # newlines" 模式
            def _repair_newlines_in_strings(s):
                result = []
                in_string = False
                escape_next = False
                for ch in s:
                    if escape_next:
                        result.append(ch)
                        escape_next = False
                        continue
                    if ch == '\\':
                        result.append(ch)
                        escape_next = True
                        continue
                    if ch == '"':
                        in_string = not in_string
                        result.append(ch)
                        continue
                    if in_string and ch in ('\n', '\r'):
                        result.append('\\n')
                        continue
                    result.append(ch)
                return ''.join(result)

            # 修复2: 移除尾随逗号
            def _fix_trailing_commas(s):
                import re as _re2
                s = _re2.sub(r',\s*}', '}', s)
                s = _re2.sub(r',\s*]', ']', s)
                return s

            repaired = _repair_newlines_in_strings(json_like)
            repaired = _fix_trailing_commas(repaired)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

        return None

    def _repair_truncated_json(self, text: str) -> Optional[Any]:
        """尝试修复被截断的 JSON 响应（token 不足导致）"""
        # 先提取 JSON 片段
        json_str = text
        m = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if m:
            json_str = m.group(1)
        else:
            start = text.find('{')
            if start < 0:
                return None
            json_str = text[start:]

        # 统计未闭合的括号
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')

        # 检测是否在字符串中间被截断
        in_string = False
        escape_next = False
        for ch in json_str:
            if escape_next:
                escape_next = False
                continue
            if ch == '\\':
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string

        repaired = json_str
        if in_string:
            repaired += '"'

        # 删除尾部不完整的键值对（截断在 : 后或值中间）
        stripped = repaired.rstrip()
        if stripped.endswith(',') or stripped.endswith(':'):
            last_comma = stripped.rfind(',')
            if last_comma > 0:
                repaired = stripped[:last_comma + 1]
                open_braces = repaired.count('{') - repaired.count('}')
                open_brackets = repaired.count('[') - repaired.count(']')

        # 补全缺失的闭合括号
        repaired += ']' * open_brackets
        repaired += '}' * open_braces

        try:
            result = json.loads(repaired)
            if isinstance(result, dict) and 'steps' in result:
                return result
        except json.JSONDecodeError:
            pass

        # 回退策略: 逐行删除尾部直到 JSON 可解析
        lines = json_str.split('\n')
        for cut in range(len(lines) - 1, max(len(lines) - 20, 0), -1):
            truncated = '\n'.join(lines[:cut])
            if not truncated.strip():
                continue
            ob = truncated.count('{') - truncated.count('}')
            obr = truncated.count('[') - truncated.count(']')
            candidate = truncated + ']' * obr + '}' * ob
            try:
                result = json.loads(candidate)
                if isinstance(result, dict) and 'steps' in result:
                    return result
            except json.JSONDecodeError:
                continue

        return None

    def generate_code(
        self,
        prompt: str,
        context: Dict[str, Any] = None,
        available_tools: str = ""
    ) -> str:
        """生成代码"""
        code_prompt = CODE_GENERATION_PROMPT.format(
            prompt=prompt,
            context=json.dumps(context or {}, ensure_ascii=False, indent=2),
            available_tools=available_tools
        )
        messages = [
            {"role": "system", "content": "你是一个Python代码生成专家。只输出可执行的Python代码，不要包含解释。"},
            {"role": "user", "content": code_prompt}
        ]

        response = self.chat(messages, temperature=0.3)

        # 提取代码
        code = self._extract_code(response)
        return code

    def fix_code(self, code: str, error: str) -> str:
        """修复代码错误"""
        fix_prompt = ERROR_FIX_PROMPT.format(code=code, error=error)
        messages = [
            {"role": "system", "content": "你是一个Python代码修复专家。分析错误并输出修复后的完整代码。"},
            {"role": "user", "content": fix_prompt}
        ]

        response = self.chat(messages, temperature=0.3)
        fixed_code = self._extract_code(response)
        return fixed_code

    def analyze_text(self, text: str, analysis_type: str = "general") -> str:
        """分析文本内容"""
        prompt = f"请对以下文本进行{analysis_type}分析:\n\n{text}"
        messages = [
            {"role": "system", "content": "你是一个金融文本分析专家。"},
            {"role": "user", "content": prompt}
        ]
        return self.chat(messages)

    def _extract_code(self, text: str) -> str:
        """从文本中提取代码块"""
        # 尝试提取Python代码块
        code_match = re.search(r'```python\s*(.*?)\s*```', text, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()

        # 尝试提取通用代码块
        code_match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()

        # 返回原文本
        return text.strip()


class MockLLMClient(LLMClient):
    """模拟LLM客户端，用于测试"""

    def __init__(self):
        super().__init__(api_key="mock")

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """模拟响应"""
        user_message = messages[-1]["content"]

        # 检测是否为任务规划请求（包含TASK_PLANNING_PROMPT中的内容）
        if "可用工具类别" in user_message or "task_type" in user_message or "步骤" in user_message:
            return json.dumps({
                "task_type": "analysis",
                "steps": [
                    {"step_id": 1, "module": "data_tools", "tool": "get_stock_data", "description": "获取股票数据"},
                    {"step_id": 2, "module": "analysis_tools", "tool": "calculate_returns", "description": "计算收益率"}
                ],
                "expected_output": "分析报告"
            }, ensure_ascii=False)

        return "print('Mock execution')"

    def generate_task_plan(self, user_input: str, **kwargs) -> Dict[str, Any]:
        return {
            "task_type": "analysis",
            "steps": [
                {"step_id": 1, "module": "data_tools", "tool": "get_stock_data", "description": f"获取{user_input}相关数据"},
                {"step_id": 2, "module": "analysis_tools", "tool": "descriptive_stats", "description": "统计分析"},
                {"step_id": 3, "module": "report_tools", "tool": "export_to_ppt", "description": "导出PPT报告"}
            ],
            "expected_output": "分析报告"
        }
