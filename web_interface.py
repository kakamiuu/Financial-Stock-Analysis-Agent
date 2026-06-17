#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金融分析报告智能体 - Web界面 v1.0
"""
import os
import sys

# 禁止 PaddleOCR 启动时检查模型源连通性
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import json
import traceback
import threading
from datetime import datetime

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from financial_agent import FinancialReportAgent
from financial_agent.config import get_ppt_output_dir
from finance_report_tools import tool_registry

# ==================== 全局状态 ====================
_agent_lock = threading.Lock()
_agent = None
_agent_config = {}  # 记录当前 agent 的配置，避免重复初始化

PPT_DIR = get_ppt_output_dir()

# 从 .env 读取默认值（用户自己的密钥）
_ENV_LLM_KEY = os.environ.get("DEEPSEEK_API_KEY", "") or os.environ.get("KIMI_API_KEY", "")
_ENV_TUSHARE = os.environ.get("TUSHARE_TOKEN", "")

PROVIDERS = {
    "DeepSeek": {
        "id": "deepseek",
        "models": ["deepseek-chat", "deepseek-coder", "deepseek-v4-pro"],
        "default": "deepseek-chat",
    },
    "Kimi (Moonshot)": {
        "id": "kimi",
        "models": ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
        "default": "moonshot-v1-8k",
    },
}


# ==================== Agent 管理 ====================

def _get_agent(provider_id, model, use_mock, llm_key, tushare_token):
    """获取或创建 Agent 实例。配置不变时复用，否则重建。"""
    global _agent, _agent_config
    cfg = (provider_id, model, use_mock, llm_key, tushare_token)
    if _agent is not None and _agent_config == cfg:
        return _agent, None

    with _agent_lock:
        if _agent is not None and _agent_config == cfg:
            return _agent, None
        try:
            if tushare_token:
                os.environ["TUSHARE_TOKEN"] = tushare_token
            _agent = FinancialReportAgent(
                use_mock=use_mock,
                provider=provider_id,
                model=model or None,
                api_key=llm_key or None,
                tushare_token=tushare_token or None,
            )
            _agent_config = cfg
            return _agent, None
        except Exception as e:
            return None, f"❌ Agent 初始化失败: {str(e)}"


# ==================== 通用结果提取 ====================

def _extract_ppt_path(result):
    """从 WorkflowResult 中提取 PPT/报告文件路径"""
    if result is None or not hasattr(result, "steps"):
        return None
    for step in result.steps:
        if step.result and isinstance(step.result, dict):
            inner = step.result.get("result", step.result) if "result" in step.result else step.result
            if isinstance(inner, dict) and inner.get("output_path"):
                return inner["output_path"]
    return None


def _format_steps(result):
    """格式化步骤摘要"""
    lines = []
    if hasattr(result, "steps"):
        for s in result.steps:
            icon = "✅" if s.status.value == "success" else "❌"
            lines.append(f"  {icon} [{s.module}] {s.description}")
            if s.error:
                lines.append(f"    ⚠️ {s.error[:100]}")
    return "\n".join(lines)


# ==================== 流式运行核心 ====================

def _stream_run(agent, prompt, lines):
    """共享的流式执行逻辑"""
    try:
        result = None
        for event in agent.run_stream(prompt):
            et = event[0]
            if et == "done":
                result = event[1]
            elif et in ("status",):
                lines.append(event[1])
                yield "\n".join(lines), gr.update()
            elif et in ("plan", "step_plan"):
                lines.append(event[1])
                yield "\n".join(lines), gr.update()
            elif et == "step_start":
                lines.append(f"\n▶ {event[1]}")
                yield "\n".join(lines), gr.update()
            elif et in ("step_done", "step_skip", "step_fail", "step_retry"):
                lines.append(event[1])
                yield "\n".join(lines), gr.update()

        if result is not None:
            lines.append("")
            lines.append(_format_steps(result))
            yield "\n".join(lines), _update_ppt(result)
        else:
            yield "⚠️ 未收到执行结果", gr.update()
    except Exception as e:
        yield f"❌ 执行出错: {str(e)}\n{traceback.format_exc()}", gr.update()


def _update_ppt(result):
    ppt = _extract_ppt_path(result)
    return gr.update(value=ppt) if ppt else gr.update()


# ==================== Tab 1: 智能分析 ====================

def run_analysis(prompt, provider_name, model, use_mock, llm_key, tushare_token):
    if not prompt.strip():
        yield "请输入分析内容", gr.update()
        return

    yield "⏳ 正在初始化...", gr.update()
    info = PROVIDERS.get(provider_name, PROVIDERS["DeepSeek"])
    agent, err = _get_agent(info["id"], model, use_mock, llm_key, tushare_token)
    if err:
        yield err, gr.update()
        return

    lines = [f"🚀 {prompt[:80]}{'…' if len(prompt) > 80 else ''}", "=" * 50]
    yield "\n".join(lines), gr.update()
    yield from _stream_run(agent, prompt, lines)


# ==================== Tab 2: 文件分析 ====================

def run_file_analysis(file_obj, prompt, provider_name, model, use_mock, llm_key, tushare_token):
    if file_obj is None:
        yield "❌ 请先上传文件", gr.update()
        return

    file_path = file_obj if isinstance(file_obj, str) else (
        file_obj.get("name", "") if isinstance(file_obj, dict) else getattr(file_obj, "name", "")
    )
    if not file_path or not os.path.exists(file_path):
        yield f"❌ 文件不存在: {file_path}", gr.update()
        return

    yield "⏳ 正在初始化...", gr.update()
    info = PROVIDERS.get(provider_name, PROVIDERS["DeepSeek"])
    agent, err = _get_agent(info["id"], model, use_mock, llm_key, tushare_token)
    if err:
        yield err, gr.update()
        return

    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    lines = ["=" * 60, f"📁 {filename}", "=" * 60]
    yield "\n".join(lines), gr.update()

    analysis_prompt = prompt.strip() or "分析这个文件，提取核心观点和推荐标的，生成PPT分析报告"
    analysis_prompt += f"\n报告文件路径: {file_path}"
    yield from _stream_run(agent, analysis_prompt, lines)


# ==================== Tab 3: 工具浏览器 ====================

def _all_tools():
    try:
        return tool_registry.get_all_tools_info()
    except Exception:
        return []


def search_tools(query, category):
    tools = _all_tools()
    if category and category != "全部":
        tools = [t for t in tools if t.get("category") == category]
    if query and query.strip():
        q = query.strip().lower()
        tools = [t for t in tools if q in t.get("name", "").lower() or q in t.get("description", "").lower()]
    return tools


def format_tool_table(query, category):
    tools = search_tools(query, category)
    if not tools:
        return [], f"共 0 个工具"
    rows = [[
        t.get("name", ""),
        t.get("category", ""),
        (t.get("description", "") or "")[:80],
        json.dumps(t.get("parameters", {}), ensure_ascii=False)[:120],
    ] for t in tools]
    return rows, f"共 {len(tools)} 个工具"


def on_tool_select(rows: list, evt: gr.SelectData):
    if evt is None or not rows:
        return "👆 点击上方工具列表查看详情"
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if idx is None or idx >= len(rows):
        return "👆 点击上方工具列表查看详情"
    row = rows[idx]
    info = tool_registry.get_tool_info(row[0])
    if not info:
        return "未找到该工具"
    params = info.get("parameters", {})
    param_lines = []
    for k, v in params.items():
        req = "必填" if v.get("required") else "可选"
        dft = f" (默认: {v['default']})" if "default" in v else ""
        param_lines.append(f"  • `{k}` ({v.get('type','any')}, {req}): {v.get('description','')}{dft}")
    return f"""### {row[0]}
**类别**: {info.get('category','')} | **返回**: {info.get('return_type','')}
**描述**: {info.get('description','')}

**参数**:
{chr(10).join(param_lines) if param_lines else '  无参数'}
"""


# ==================== Tab 5: 报告管理 ====================

def list_reports(count=10):
    try:
        os.makedirs(PPT_DIR, exist_ok=True)
        files = []
        for f in os.listdir(PPT_DIR):
            if f.endswith((".docx", ".pptx")):
                fp = os.path.join(PPT_DIR, f)
                st = os.stat(fp)
                files.append([
                    f,
                    datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    f"{st.st_size / 1024:.1f} KB",
                    os.path.splitext(f)[1].upper(),
                    fp,
                ])
        files.sort(key=lambda x: x[1], reverse=True)
        return files[:count] if files else [["暂无报告", "-", "-", "-", "-"]]
    except Exception:
        return [["读取失败", "-", "-", "-", "-"]]


def open_report_dir():
    try:
        os.makedirs(PPT_DIR, exist_ok=True)
        os.startfile(PPT_DIR)
        return f"📂 {PPT_DIR}"
    except Exception as e:
        return f"⚠️ {e}"


def clear_cache():
    global _agent
    try:
        if _agent and hasattr(_agent, "tool_executor") and _agent.tool_executor:
            _agent.tool_executor.clear_cache()
        return "✅ 缓存已清除"
    except Exception as e:
        return f"❌ {e}"


# ==================== UI 事件 ====================

def on_provider_change(name):
    info = PROVIDERS.get(name, PROVIDERS["DeepSeek"])
    return gr.update(choices=info["models"], value=info["default"])


# ==================== CSS ====================

CSS = """
/* ===== 全局 ===== */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Inter', 'Microsoft YaHei', -apple-system, sans-serif !important;
}

body {
    background: #f5f0e8 !important;
}

/* ===== 头部 ===== */
.header-section {
    position: relative;
    text-align: center;
    padding: 36px 24px 30px;
    background: linear-gradient(135deg, #5c3d2e 0%, #7d5a3c 30%, #8b6d4f 60%, #6b4c35 100%);
    border-radius: 16px;
    margin-bottom: 24px;
    border: 1px solid rgba(200, 164, 92, 0.2);
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(80, 50, 30, 0.12);
}
.header-section::before {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(255, 220, 160, 0.12) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.header-section::after {
    content: '';
    position: absolute;
    bottom: -60px; left: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(200, 164, 92, 0.08) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.header-section h1 {
    position: relative;
    font-size: 28px;
    font-weight: 700;
    color: #f5deb3;
    margin: 0 0 8px 0;
    letter-spacing: 0.5px;
}
.header-section h1 span {
    background: linear-gradient(135deg, #f5deb3, #ffdead);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.header-section p {
    position: relative;
    color: #d4c4a8;
    font-size: 14px;
    margin: 0;
    font-weight: 400;
}

/* ===== API Key 折叠区 ===== */
.api-toggle-btn {
    display: flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    padding: 12px 18px;
    background: #fefcf9;
    border: 1px solid rgba(180, 150, 120, 0.25);
    border-radius: 12px;
    font-size: 14px;
    font-weight: 600;
    color: #6b4c35;
    margin-bottom: 14px;
    transition: all 0.25s ease;
    user-select: none;
}
.api-toggle-btn:hover {
    background: #fdf6ee;
    border-color: rgba(200, 164, 92, 0.4);
    box-shadow: 0 2px 8px rgba(120, 80, 40, 0.06);
}
.api-toggle-btn .arrow {
    display: inline-block;
    transition: transform 0.3s ease;
    font-size: 11px;
}
.api-toggle-btn .arrow.open {
    transform: rotate(90deg);
}
.api-panel {
    overflow: hidden;
    max-height: 0;
    opacity: 0;
    transition: max-height 0.4s ease, opacity 0.3s ease, margin 0.3s ease;
    margin-bottom: 0;
}
.api-panel.open {
    max-height: 300px;
    opacity: 1;
    margin-bottom: 18px;
}

/* ===== API 配置区 ===== */
.api-row {
    background: #fefcf9;
    padding: 18px 22px;
    border-radius: 14px;
    border: 1px solid rgba(180, 150, 120, 0.2);
    box-shadow: 0 2px 10px rgba(80, 50, 30, 0.05);
}

/* ===== 标签页 ===== */
.tabs {
    border: none !important;
}
.tabs > .tab-nav {
    background: transparent !important;
    border-bottom: 1px solid rgba(180, 150, 120, 0.25) !important;
    gap: 6px !important;
    padding: 0 4px !important;
}
.tabs > .tab-nav > button {
    font-size: 14px !important;
    font-weight: 500 !important;
    padding: 12px 22px !important;
    border-radius: 10px 10px 0 0 !important;
    background: transparent !important;
    color: #8b7a65 !important;
    border: none !important;
    transition: all 0.25s ease !important;
    margin-bottom: -1px !important;
}
.tabs > .tab-nav > button:hover {
    color: #5c3d2e !important;
    background: rgba(180, 140, 100, 0.08) !important;
}
.tabs > .tab-nav > button.selected {
    color: #8b5e3c !important;
    background: rgba(200, 164, 92, 0.1) !important;
    border-bottom: 2px solid #c8a45c !important;
    font-weight: 600 !important;
}

/* ===== 按钮 ===== */
button.primary, .primary > button {
    background: linear-gradient(135deg, #8b5e3c 0%, #a0724a 50%, #8b5e3c 100%) !important;
    border: 1px solid rgba(160, 114, 74, 0.35) !important;
    color: #fefcf9 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
    font-size: 14px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 2px 8px rgba(120, 80, 40, 0.15) !important;
    letter-spacing: 0.3px !important;
}
button.primary:hover, .primary > button:hover {
    background: linear-gradient(135deg, #a0724a 0%, #b8855a 50%, #a0724a 100%) !important;
    box-shadow: 0 4px 16px rgba(140, 90, 50, 0.25) !important;
    transform: translateY(-1px) !important;
}

button:not(.primary):not(.tab-nav > button) {
    background: #fefcf9 !important;
    border: 1px solid rgba(180, 150, 120, 0.3) !important;
    color: #6b4c35 !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    padding: 8px 18px !important;
    font-size: 13px !important;
    transition: all 0.3s ease !important;
}
button:not(.primary):not(.tab-nav > button):hover {
    background: #fdf6ee !important;
    border-color: rgba(200, 164, 92, 0.4) !important;
    color: #4a3020 !important;
}

/* ===== 输入框 ===== */
input[type="text"], input[type="password"], textarea, select {
    background: #fefcf9 !important;
    border: 1px solid rgba(180, 150, 120, 0.3) !important;
    color: #3d3226 !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    font-size: 14px !important;
    transition: all 0.3s ease !important;
}
input[type="text"]:focus, input[type="password"]:focus, textarea:focus, select:focus {
    border-color: rgba(200, 164, 92, 0.55) !important;
    box-shadow: 0 0 0 3px rgba(200, 164, 92, 0.08) !important;
    outline: none !important;
}
input[type="text"]::placeholder, input[type="password"]::placeholder, textarea::placeholder {
    color: #b8a898 !important;
}
textarea {
    font-family: 'JetBrains Mono', 'Consolas', 'Microsoft YaHei', monospace !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}
label {
    color: #6b4c35 !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    margin-bottom: 6px !important;
}

/* ===== 结果输出框 ===== */
.result-box textarea {
    font-family: 'JetBrains Mono', 'Consolas', 'Microsoft YaHei', monospace !important;
    font-size: 13px !important;
    background: #fdf9f2 !important;
    color: #3d3226 !important;
    border: 1px solid rgba(180, 150, 120, 0.25) !important;
    border-radius: 12px !important;
    line-height: 1.7 !important;
    padding: 16px !important;
    box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.04) !important;
}

/* ===== DataFrame / 表格 ===== */
table, .dataframe {
    background: #fefcf9 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(180, 150, 120, 0.2) !important;
}
table th, .dataframe th {
    background: #faf3e8 !important;
    color: #6b4c35 !important;
    font-weight: 600 !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    padding: 12px 16px !important;
    border-bottom: 1px solid rgba(180, 150, 120, 0.3) !important;
}
table td, .dataframe td {
    background: #fefcf9 !important;
    color: #3d3226 !important;
    font-size: 13px !important;
    padding: 10px 16px !important;
    border-bottom: 1px solid rgba(180, 150, 120, 0.1) !important;
}
table tr:hover td, .dataframe tr:hover td {
    background: #fdf6ee !important;
}

/* ===== Checkbox ===== */
input[type="checkbox"] {
    accent-color: #c8a45c !important;
}

/* ===== Dropdown ===== */
select, .dropdown {
    background: #fefcf9 !important;
    border: 1px solid rgba(180, 150, 120, 0.3) !important;
    border-radius: 10px !important;
}

/* ===== Markdown 区域 ===== */
.md, .markdown {
    color: #5c4a38 !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}
.md h3, .markdown h3 {
    color: #8b5e3c !important;
    font-size: 17px !important;
    font-weight: 600 !important;
    margin-top: 12px !important;
    margin-bottom: 8px !important;
}
.md code, .markdown code {
    background: #faf3e8 !important;
    color: #8b5e3c !important;
    padding: 2px 7px !important;
    border-radius: 5px !important;
    font-size: 12px !important;
    border: 1px solid rgba(200, 164, 92, 0.2) !important;
}

/* ===== 文件上传 ===== */
.file-upload, .file-preview {
    background: #fefcf9 !important;
    border: 2px dashed rgba(180, 150, 120, 0.35) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
.file-upload:hover {
    border-color: rgba(200, 164, 92, 0.45) !important;
    background: #fdf9f2 !important;
}

/* ===== 滚动条 ===== */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #f5f0e8;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb {
    background: #d4c4a8;
    border-radius: 4px;
    border: 2px solid #f5f0e8;
}
::-webkit-scrollbar-thumb:hover {
    background: #b8a080;
}

/* ===== 小按钮（快速示例） ===== */
button[size="sm"] {
    font-size: 12px !important;
    padding: 6px 14px !important;
    border-radius: 20px !important;
    background: rgba(200, 164, 92, 0.08) !important;
    border: 1px solid rgba(200, 164, 92, 0.2) !important;
    color: #8b5e3c !important;
    font-weight: 500 !important;
    transition: all 0.25s ease !important;
}
button[size="sm"]:hover {
    background: rgba(200, 164, 92, 0.16) !important;
    border-color: rgba(200, 164, 92, 0.4) !important;
    color: #6b3a20 !important;
}

/* ===== Info 提示 ===== */
.info-text, .gr-info {
    color: #a09080 !important;
    font-size: 11px !important;
}

/* ===== 页脚 ===== */
.footer-bar {
    text-align: center;
    padding: 20px;
    color: #a09080;
    font-size: 12px;
    border-top: 1px solid rgba(180, 150, 120, 0.2);
    margin-top: 28px;
    letter-spacing: 0.3px;
}

/* ===== Accordion 折叠面板 ===== */
.api-accordion {
    border: 1px solid rgba(180, 150, 120, 0.2) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 10px rgba(80, 50, 30, 0.05) !important;
}
.api-accordion > .label-wrap {
    background: #fefcf9 !important;
    border-bottom: 1px solid rgba(180, 150, 120, 0.15) !important;
}
.api-accordion > .label-wrap > span {
    color: #6b4c35 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}
.api-accordion > .label-wrap:hover {
    background: #fdf6ee !important;
}
"""


# ==================== 构建界面 ====================

def create_ui():
    with gr.Blocks(title="金融分析智能体 v1.0") as demo:

        # 头部
        gr.HTML("""<div class="header-section">
            <h1><span>◆</span> Financial Stock Analysis Agent</h1>
            <p>股票分析 &nbsp;·&nbsp; 研报解读 &nbsp;·&nbsp; 自动报告 &nbsp;—&nbsp; 基于大模型的智能金融分析平台</p>
        </div>""")

        # ===== API 密钥配置（可折叠） =====
        with gr.Accordion("⚙ API 配置与模型设置", open=False, elem_classes="api-accordion"):
            with gr.Row():
                with gr.Column(scale=2):
                    llm_key_input = gr.Textbox(
                        label="LLM API Key",
                        placeholder="DeepSeek 或 Kimi 的 API Key …",
                        type="password",
                        value=_ENV_LLM_KEY,
                        info="留空则从 .env 读取" if _ENV_LLM_KEY else "必填，或创建 .env 文件设置 DEEPSEEK_API_KEY / KIMI_API_KEY",
                    )
                with gr.Column(scale=2):
                    tushare_input = gr.Textbox(
                        label="Tushare Token",
                        placeholder="Tushare Pro API Token …",
                        type="password",
                        value=_ENV_TUSHARE,
                        info="留空则从 .env 读取" if _ENV_TUSHARE else "可选，用于 PE/PB 分位、资金流向等深度数据",
                    )
            with gr.Row():
                with gr.Column(scale=1):
                    provider_dd = gr.Dropdown(
                        choices=list(PROVIDERS.keys()), value="DeepSeek",
                        label="模型提供商",
                    )
                with gr.Column(scale=1):
                    model_dd = gr.Dropdown(
                        choices=PROVIDERS["DeepSeek"]["models"],
                        value=PROVIDERS["DeepSeek"]["default"],
                        label="模型版本",
                    )
                with gr.Column(scale=1):
                    mock_cb = gr.Checkbox(label="演示模式（无 API）", value=False)

        # ===== 主标签页 =====
        with gr.Tabs():

            # ---------- Tab 1: 智能分析 ----------
            with gr.TabItem("▸ 智能分析"):
                with gr.Row():
                    with gr.Column(scale=2):
                        prompt_input = gr.Textbox(
                            label="分析需求",
                            placeholder="例如：分析贵州茅台600519近一年走势，MA/MACD/RSI/布林带，生成PPT报告",
                            lines=5,
                        )
                        with gr.Row():
                            submit_btn = gr.Button("▶ 开始分析", variant="primary", scale=2)
                            clear_btn = gr.Button("↺ 清空", scale=1)
                        gr.Markdown("**快速示例**")
                        with gr.Row():
                            gr.Button("茅台技术分析", size="sm").click(
                                fn=lambda: "分析600519贵州茅台近一年走势，技术指标（MA/MACD/RSI/布林带/KDJ），风险指标，生成PPT报告",
                                outputs=[prompt_input],
                            )
                            gr.Button("比亚迪走势", size="sm").click(
                                fn=lambda: "分析002594比亚迪近一年股价走势，K线/均线/MACD/RSI，收益率和波动率，PPT报告",
                                outputs=[prompt_input],
                            )
                    with gr.Column(scale=3):
                        out_text = gr.Textbox(label="执行日志", lines=24, interactive=False, elem_classes="result-box")
                        ppt_path = gr.Textbox(label="📑 报告路径", interactive=False)

            # ---------- Tab 2: 文件分析 ----------
            with gr.TabItem("▸ 文件分析"):
                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(label="上传文件", file_types=[".pdf", ".xlsx", ".xls", ".csv", ".txt"])
                        file_prompt = gr.Textbox(label="分析要求（可选）", lines=3, placeholder="例如：提取财务数据…")
                        file_btn = gr.Button("▶ 开始分析", variant="primary")
                    with gr.Column(scale=2):
                        file_out = gr.Textbox(label="执行日志", lines=24, interactive=False, elem_classes="result-box")
                        file_ppt = gr.Textbox(label="📑 报告路径", interactive=False)

            # ---------- Tab 3: 工具浏览器 ----------
            with gr.TabItem("▸ 工具浏览器"):
                with gr.Row():
                    with gr.Column(scale=1):
                        tool_cat = gr.Dropdown(
                            choices=["全部", "data", "preprocess", "analysis", "visualization", "backtest", "report"],
                            value="全部",
                            label="类别筛选",
                        )
                        tool_search = gr.Textbox(label="搜索", placeholder="输入关键词…")
                        tool_count = gr.Markdown("")
                    with gr.Column(scale=3):
                        tool_table = gr.DataFrame(
                            headers=["工具名", "类别", "描述", "参数"],
                            label="工具列表（点击行查看详情）",
                            interactive=False,
                            wrap=True,
                        )
                tool_detail = gr.Markdown("👆 点击工具列表中的行查看详情")

            # ---------- Tab 4: 报告管理 ----------
            with gr.TabItem("▸ 报告管理"):
                with gr.Row():
                    with gr.Column(scale=2):
                        report_table = gr.DataFrame(
                            headers=["文件名", "时间", "大小", "类型", "路径"],
                            label="已生成的报告",
                            interactive=False,
                            wrap=True,
                        )
                        with gr.Row():
                            gr.Button("↻ 刷新列表").click(fn=list_reports, outputs=[report_table])
                            dir_msg = gr.Textbox(label="", interactive=False, show_label=False, scale=2)
                            gr.Button("📂 打开报告目录", scale=1).click(fn=open_report_dir, outputs=[dir_msg])
                    with gr.Column(scale=1):
                        gr.Markdown("**缓存管理**")
                        cache_msg = gr.Textbox(label="", interactive=False)
                        gr.Button("✕ 清除缓存").click(fn=clear_cache, outputs=[cache_msg])
                        gr.Markdown(f"**报告目录**\n`{PPT_DIR}`")

        # 底部
        gr.HTML("""<div class="footer-bar">
            Financial Stock Analysis Agent v1.0 &nbsp;|&nbsp; Powered by LLM &amp; Gradio &nbsp;|&nbsp; 仅供参考，不构成投资建议
        </div>""")

        # ===== 事件绑定 =====
        provider_dd.change(fn=on_provider_change, inputs=[provider_dd], outputs=[model_dd])
        common = [provider_dd, model_dd, mock_cb, llm_key_input, tushare_input]

        # Tab 1
        submit_btn.click(fn=run_analysis, inputs=[prompt_input] + common, outputs=[out_text, ppt_path])
        clear_btn.click(fn=lambda: ("", "", ""), outputs=[prompt_input, out_text, ppt_path])
        prompt_input.submit(fn=run_analysis, inputs=[prompt_input] + common, outputs=[out_text, ppt_path])

        # Tab 2
        file_btn.click(fn=run_file_analysis, inputs=[file_input, file_prompt] + common, outputs=[file_out, file_ppt])

        # Tab 3
        tool_cat.change(fn=format_tool_table, inputs=[tool_search, tool_cat], outputs=[tool_table, tool_count])
        tool_search.change(fn=format_tool_table, inputs=[tool_search, tool_cat], outputs=[tool_table, tool_count])
        tool_table.select(fn=on_tool_select, inputs=[tool_table], outputs=[tool_detail])

        # Tab 4
        def _init_load():
            reports = list_reports()
            tools, cnt = format_tool_table("", "全部")
            return reports, tools, cnt

        demo.load(fn=_init_load, outputs=[report_table, tool_table, tool_count])

    return demo


# ==================== 启动 ====================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="金融分析智能体 v1.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成 Gradio 公共分享链接")
    parser.add_argument("--mock", action="store_true", help="演示模式（无需 API）")
    args = parser.parse_args()

    print("=" * 60)
    print("  金融分析智能体 v1.0")
    print(f"  http://localhost:{args.port}")
    if args.share:
        print("  公共分享链接: 启动后复制 gradio.live 地址")
    print("=" * 60)

    if args.mock:
        os.environ.setdefault("LLM_PROVIDER", "deepseek")
        with _agent_lock:
            global _agent, _agent_config
            _agent = FinancialReportAgent(use_mock=True)
            _agent_config = ("deepseek", None, True, "", "")

    demo = create_ui()
    demo.queue(default_concurrency_limit=3)

    # 自定义米色主题（细节由 CSS 覆盖）
    custom_theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="stone",
        neutral_hue="stone",
    ).set(
        body_background_fill="#f5f0e8",
        body_background_fill_dark="#f5f0e8",
        block_background_fill="#fefcf9",
        block_background_fill_dark="#fefcf9",
        block_border_width="1px",
        block_border_color="rgba(180, 150, 120, 0.2)",
        block_border_color_dark="rgba(180, 150, 120, 0.2)",
        input_background_fill="#fefcf9",
        input_background_fill_dark="#fefcf9",
        input_border_color="rgba(180, 150, 120, 0.3)",
        input_border_color_dark="rgba(180, 150, 120, 0.3)",
        button_primary_background_fill="#8b5e3c",
        button_primary_background_fill_dark="#8b5e3c",
        button_secondary_background_fill="#fefcf9",
        button_secondary_background_fill_dark="#fefcf9",
    )

    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        theme=custom_theme,
        css=CSS,
        inbrowser=True,
        show_error=True,
    )
    print("服务已启动，浏览器将自动打开。若未打开请访问 http://localhost:{}".format(args.port))


if __name__ == "__main__":
    main()
