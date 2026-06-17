"""
报告生成工具模块

提供金融分析报告生成相关的工具函数，支持生成HTML报告、PPT、
PDF等多种格式的研究报告。
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Any
from datetime import datetime
from .tool_registry import Tool, ToolMetadata, create_param_schema


class ReportToolSet:
    """报告生成工具集"""

    # 用于去除标题中已有编号的正则（避免 TOC 二次编号如 "1. 1. xxx"）
    _LEADING_NUM_RE = None  # lazy compiled in _strip_title_number

    @staticmethod
    def _strip_title_number(title: str) -> str:
        """去掉标题开头的编号（如 '1.', '1、', '一、', '(1)' 等），避免目录重复编号"""
        import re
        if ReportToolSet._LEADING_NUM_RE is None:
            ReportToolSet._LEADING_NUM_RE = re.compile(
                r'^[\s　]*'
                r'(?:'
                r'第[一二三四五六七八九十\d]+(?:章|节|部分|课)|'   # 第X章/节/部分
                r'[（(][一二三四五六七八九十\d]+[）)]|'            # (一) (1)
                r'[一二三四五六七八九十]+[、．.]?|'                # 一、二、
                r'\d+(?:\.\d+)*[、．.)）\s]+'                      # 1. 1) 1、1）
                r')'
                r'\s*'
            )
        return ReportToolSet._LEADING_NUM_RE.sub('', title).strip()
    
    @staticmethod
    def register(registry):
        """注册所有报告工具"""
        registry.register(ReportToolSet.create_report_structure())
        registry.register(ReportToolSet.generate_html_report())
        registry.register(ReportToolSet.generate_summary_table())
        registry.register(ReportToolSet.format_number())
        registry.register(ReportToolSet.create_report_section())
        registry.register(ReportToolSet.add_chart_to_report())
        registry.register(ReportToolSet.export_to_ppt())
        registry.register(ReportToolSet.export_to_docx())
        registry.register(ReportToolSet.generate_report_summary())
    
    @staticmethod
    def create_report_structure() -> Tool:
        """创建报告结构"""
        def func(report_type: str = "sector_rotation") -> Dict:
            """
            创建金融分析报告的标准结构
            
            Args:
                report_type: 报告类型，"sector_rotation"-行业轮动, "stock_selection"-选股,
                           "macro"-宏观研究, "derivatives"-衍生品
            
            Returns:
                报告结构模板
            """
            try:
                # 行业轮动报告结构（基于华泰金工研报模板）
                if report_type == "sector_rotation":
                    structure = {
                        "title": "基于主成分回归的行业轮动策略研究报告",
                        "sections": [
                            {
                                "id": "1",
                                "title": "本文研究导读",
                                "content": "",
                                "subsections": []
                            },
                            {
                                "id": "2", 
                                "title": "基于回归预测模型挖掘行业轮动背后规律",
                                "content": "",
                                "subsections": [
                                    {"id": "2.1", "title": "回归预测模型构建", "content": ""},
                                    {"id": "2.2", "title": "数据采集", "content": ""},
                                    {"id": "2.3", "title": "预处理", "content": ""},
                                    {"id": "2.4", "title": "多重共线性处理", "content": ""},
                                    {"id": "2.5", "title": "显著性检验", "content": ""}
                                ]
                            },
                            {
                                "id": "3",
                                "title": "回归预测模型实证分析",
                                "content": "",
                                "subsections": []
                            },
                            {
                                "id": "4",
                                "title": "基于主成分回归的行业轮动策略原理与实证检验",
                                "content": "",
                                "subsections": [
                                    {"id": "4.1", "title": "主成分回归模型构建", "content": ""},
                                    {"id": "4.2", "title": "分层回测", "content": ""},
                                    {"id": "4.3", "title": "多空回测", "content": ""},
                                    {"id": "4.4", "title": "参数敏感性分析", "content": ""}
                                ]
                            },
                            {
                                "id": "5",
                                "title": "基于主成分回归的行业轮动策略业绩归因",
                                "content": "",
                                "subsections": [
                                    {"id": "5.1", "title": "业绩归因模型", "content": ""},
                                    {"id": "5.2", "title": "业绩归因实证分析", "content": ""}
                                ]
                            },
                            {
                                "id": "6",
                                "title": "风险提示",
                                "content": "",
                                "subsections": []
                            }
                        ],
                        "charts": [],
                        "tables": []
                    }
                elif report_type == "stock_selection":
                    structure = {
                        "title": "量化选股策略研究报告",
                        "sections": [
                            {"id": "1", "title": "本文研究导读", "content": "", "subsections": []},
                            {"id": "2", "title": "策略原理", "content": "", "subsections": []},
                            {"id": "3", "title": "因子构建", "content": "", "subsections": []},
                            {"id": "4", "title": "实证分析", "content": "", "subsections": []},
                            {"id": "5", "title": "回测结果", "content": "", "subsections": []},
                            {"id": "6", "title": "风险提示", "content": "", "subsections": []}
                        ],
                        "charts": [],
                        "tables": []
                    }
                else:
                    structure = {
                        "title": "金融分析报告",
                        "sections": [
                            {"id": "1", "title": "研究导读", "content": "", "subsections": []},
                            {"id": "2", "title": "模型构建", "content": "", "subsections": []},
                            {"id": "3", "title": "实证分析", "content": "", "subsections": []},
                            {"id": "4", "title": "回测结果", "content": "", "subsections": []},
                            {"id": "5", "title": "风险提示", "content": "", "subsections": []}
                        ],
                        "charts": [],
                        "tables": []
                    }
                
                return {
                    "structure": structure,
                    "report_type": report_type,
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="create_report_structure",
            description="创建金融分析报告的标准结构模板",
            category="report",
            parameters={
                "report_type": create_param_schema("string", "报告类型", False, "sector_rotation",
                                                ["sector_rotation", "stock_selection", "macro", "derivatives"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def generate_html_report() -> Tool:
        """生成HTML报告"""
        def func(report_structure: Dict, title: Optional[str] = None,
                author: str = "AI研究员", institution: str = "金融工程研究") -> Dict:
            """
            生成HTML格式的研究报告
            
            Args:
                report_structure: 报告结构字典
                title: 报告标题
                author: 作者
                institution: 机构
            
            Returns:
                HTML报告
            """
            try:
                report_title = title or report_structure.get("title", "金融分析报告")
                sections = report_structure.get("sections", [])
                charts = report_structure.get("charts", [])
                tables = report_structure.get("tables", [])
                
                html_parts = [
                    "<!DOCTYPE html>",
                    "<html lang=\"zh-CN\">",
                    "<head>",
                    "<meta charset=\"UTF-8\">",
                    f"<title>{report_title}</title>",
                    """<style>
                        body {
                            font-family: 'Microsoft YaHei', 'SimHei', sans-serif;
                            line-height: 1.8;
                            max-width: 1200px;
                            margin: 0 auto;
                            padding: 40px;
                            color: #333;
                        }
                        .header {
                            text-align: center;
                            border-bottom: 3px solid #1f4e79;
                            padding-bottom: 20px;
                            margin-bottom: 40px;
                        }
                        .header h1 {
                            color: #1f4e79;
                            font-size: 28px;
                            margin-bottom: 10px;
                        }
                        .header .meta {
                            color: #666;
                            font-size: 14px;
                        }
                        .section {
                            margin: 30px 0;
                        }
                        .section h2 {
                            color: #1f4e79;
                            font-size: 22px;
                            border-left: 4px solid #1f4e79;
                            padding-left: 15px;
                            margin: 25px 0 15px 0;
                        }
                        .section h3 {
                            color: #333;
                            font-size: 18px;
                            margin: 20px 0 10px 0;
                        }
                        .section p {
                            text-align: justify;
                            text-indent: 2em;
                            margin: 10px 0;
                        }
                        .chart-container {
                            text-align: center;
                            margin: 30px 0;
                            padding: 20px;
                            background: #f9f9f9;
                            border-radius: 8px;
                        }
                        .chart-container img {
                            max-width: 100%;
                            height: auto;
                        }
                        .chart-title {
                            font-weight: bold;
                            margin-bottom: 15px;
                            color: #1f4e79;
                        }
                        table {
                            width: 100%;
                            border-collapse: collapse;
                            margin: 20px 0;
                        }
                        th, td {
                            border: 1px solid #ddd;
                            padding: 12px;
                            text-align: center;
                        }
                        th {
                            background-color: #1f4e79;
                            color: white;
                        }
                        tr:nth-child(even) {
                            background-color: #f9f9f9;
                        }
                        .highlight {
                            background-color: #fff3cd;
                            padding: 2px 5px;
                        }
                        .disclaimer {
                            background: #f5f5f5;
                            padding: 20px;
                            margin-top: 40px;
                            border-radius: 8px;
                            font-size: 14px;
                            color: #666;
                        }
                    </style>""",
                    "</head>",
                    "<body>",
                    # Header
                    "<div class='header'>",
                    f"<h1>{report_title}</h1>",
                    "<div class='meta'>",
                    f"<p>{institution}</p>",
                    f"<p>作者: {author} | 日期: {datetime.now().strftime('%Y年%m月%d日')}</p>",
                    "</div>",
                    "</div>",
                ]
                
                # 内容
                for section in sections:
                    html_parts.append(f"<div class='section'>")
                    html_parts.append(f"<h2>{section['id']} {section['title']}</h2>")
                    
                    if section.get('content'):
                        html_parts.append(f"<p>{section['content']}</p>")
                    
                    # 子章节
                    for sub in section.get('subsections', []):
                        html_parts.append(f"<h3>{sub['id']} {sub['title']}</h3>")
                        if sub.get('content'):
                            html_parts.append(f"<p>{sub['content']}</p>")
                    
                    html_parts.append("</div>")
                
                # 图表
                if charts:
                    html_parts.append("<div class='section'>")
                    html_parts.append("<h2>图表目录</h2>")
                    for chart in charts:
                        html_parts.append("<div class='chart-container'>")
                        html_parts.append(f"<div class='chart-title'>{chart.get('title', '')}</div>")
                        if chart.get('image_base64'):
                            html_parts.append(f"<img src='data:image/png;base64,{chart['image_base64']}' alt='{chart.get('title', '')}'>")
                        html_parts.append("</div>")
                    html_parts.append("</div>")
                
                # 表格
                if tables:
                    html_parts.append("<div class='section'>")
                    html_parts.append("<h2>表格目录</h2>")
                    for table in tables:
                        html_parts.append(f"<h3>{table.get('title', '')}</h3>")
                        html_parts.append(table.get('html', ''))
                    html_parts.append("</div>")
                
                # 免责声明
                html_parts.append("""
                <div class='disclaimer'>
                    <h3>风险提示</h3>
                    <p>本报告仅供参考，不构成投资建议。投资者应独立做出投资决策，自行承担投资风险。
                    历史业绩不代表未来表现，模型存在失效的可能。市场有风险，投资需谨慎。</p>
                </div>
                """)
                
                html_parts.extend(["</body>", "</html>"])
                
                html = "\n".join(html_parts)
                
                return {
                    "html": html,
                    "title": report_title,
                    "section_count": len(sections),
                    "chart_count": len(charts),
                    "table_count": len(tables)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="generate_html_report",
            description="生成HTML格式的研究报告",
            category="report",
            parameters={
                "report_structure": create_param_schema("object", "报告结构字典", True),
                "title": create_param_schema("string", "报告标题", False),
                "author": create_param_schema("string", "作者", False, "AI研究员"),
                "institution": create_param_schema("string", "机构", False, "金融工程研究")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def generate_summary_table() -> Tool:
        """生成汇总表格"""
        def func(data: Any = None, columns: List[str] = None,
                title: str = "业绩指标汇总") -> Dict:
            """
            生成业绩指标汇总表格，兼容多种输入格式：
            - DataFrame：直接使用
            - {行名: {列名: 值}}：转置后使用
            - {统计项: 数值}：自动转换为表格
            - 包含 statistics/summary 键的 dict：自动提取
            """
            try:
                if data is None:
                    return {"error": "缺少 data 参数", "html": ""}
                # 自动从 dict 中提取数据
                if isinstance(data, dict) and not any(isinstance(v, dict) for v in data.values()):
                    # 可能是 {统计项: 数值} 格式或包含嵌套键
                    if "statistics" in data and isinstance(data["statistics"], dict):
                        data = data["statistics"]
                    elif "summary" in data:
                        data = data["summary"]
                # 转换为 DataFrame
                if isinstance(data, pd.DataFrame):
                    df = data
                elif isinstance(data, dict):
                    # 检查是否为 {行名: {列名: 值}} 格式
                    if any(isinstance(v, dict) for v in data.values()):
                        df = pd.DataFrame(data).T
                    else:
                        df = pd.DataFrame(list(data.items()), columns=["指标", "数值"])
                        df = df.set_index("指标")
                elif isinstance(data, (list, tuple)):
                    df = pd.DataFrame(data)
                else:
                    return {"error": f"不支持的数据格式: {type(data).__name__}", "html": ""}
                # 列筛选
                if columns and isinstance(columns, list):
                    available = [c for c in columns if c in df.columns]
                    if available:
                        df = df[available]
                # 生成HTML
                html = f"<h3>{title}</h3>"
                def _safe_format(x):
                    try:
                        v = float(x)
                        return f"{v:.2%}" if abs(v) < 1 else f"{v:.2f}"
                    except (ValueError, TypeError):
                        return str(x)
                html += df.to_html(formatters={col: _safe_format for col in df.columns})
                return {"html": html, "title": title, "data": df}
            except Exception as e:
                return {"error": str(e), "html": ""}

        metadata = ToolMetadata(
            name="generate_summary_table",
            description="生成业绩指标汇总表格",
            category="report",
            parameters={
                "data": create_param_schema("object", "数据（DataFrame/dict/list均可）", True),
                "columns": create_param_schema("array", "列名列表", False, None),
                "title": create_param_schema("string", "表格标题", False, "业绩指标汇总")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def format_number() -> Tool:
        """格式化数字"""
        def func(value: float, format_type: str = "percentage",
                decimals: int = 2) -> Dict:
            """
            格式化数字为报告格式
            
            Args:
                value: 数值
                format_type: 格式类型，"percentage"-百分比，"number"-数字，"currency"-货币
                decimals: 小数位数
            
            Returns:
                格式化后的字符串
            """
            try:
                if format_type == "percentage":
                    formatted = f"{value * 100:.{decimals}f}%"
                elif format_type == "currency":
                    formatted = f"¥{value:,.{decimals}f}"
                else:
                    formatted = f"{value:.{decimals}f}"
                
                return {
                    "formatted": formatted,
                    "value": value,
                    "format_type": format_type
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="format_number",
            description="格式化数字为报告格式",
            category="report",
            parameters={
                "value": create_param_schema("number", "数值", True),
                "format_type": create_param_schema("string", "格式类型", False, "percentage",
                                                ["percentage", "number", "currency"]),
                "decimals": create_param_schema("integer", "小数位数", False, 2)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def create_report_section() -> Tool:
        """创建报告章节"""
        def func(section_id: str, title: str, content: str = "",
                subsections: Optional[List[Dict]] = None) -> Dict:
            """
            创建报告章节结构
            
            Args:
                section_id: 章节编号
                title: 章节标题
                content: 章节内容
                subsections: 子章节列表
            
            Returns:
                章节结构
            """
            try:
                section = {
                    "id": section_id,
                    "title": title,
                    "content": content,
                    "subsections": subsections or []
                }
                
                return {
                    "section": section
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="create_report_section",
            description="创建报告章节结构",
            category="report",
            parameters={
                "section_id": create_param_schema("string", "章节编号", True),
                "title": create_param_schema("string", "章节标题", True),
                "content": create_param_schema("string", "章节内容", False, ""),
                "subsections": create_param_schema("array", "子章节列表", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def add_chart_to_report() -> Tool:
        """添加图表到报告"""
        def func(report_structure: Dict, chart_base64: str, 
                chart_title: str, chart_type: str = "line") -> Dict:
            """
            添加图表到报告结构
            
            Args:
                report_structure: 报告结构
                chart_base64: 图表base64编码
                chart_title: 图表标题
                chart_type: 图表类型
            
            Returns:
                更新后的报告结构
            """
            try:
                chart = {
                    "title": chart_title,
                    "image_base64": chart_base64,
                    "type": chart_type
                }
                
                if "charts" not in report_structure:
                    report_structure["charts"] = []
                
                report_structure["charts"].append(chart)
                
                return {
                    "report_structure": report_structure,
                    "chart_count": len(report_structure["charts"])
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="add_chart_to_report",
            description="添加图表到报告结构",
            category="report",
            parameters={
                "report_structure": create_param_schema("object", "报告结构", True),
                "chart_base64": create_param_schema("string", "图表base64编码", True),
                "chart_title": create_param_schema("string", "图表标题", True),
                "chart_type": create_param_schema("string", "图表类型", False, "line")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def export_to_ppt() -> Tool:
        """导出到PPT"""
        def func(report_structure: Dict, output_path: str,
                template: Optional[str] = None) -> Dict:
            """
            导出报告为PPT格式

            Args:
                report_structure: 报告结构，包含 title 和 sections
                output_path: 输出路径（.pptx 文件路径）
                template: PPT模板路径（可选）

            Returns:
                导出结果
            """
            try:
                from pptx import Presentation
                from pptx.util import Inches, Pt, Emu
                from pptx.dml.color import RGBColor
                from pptx.enum.text import PP_ALIGN
                from pptx.enum.shapes import MSO_SHAPE
                import os
                from datetime import datetime

                # 创建演示文稿
                if template and os.path.exists(template):
                    prs = Presentation(template)
                else:
                    prs = Presentation()
                    prs.slide_width = Inches(13.333)
                    prs.slide_height = Inches(7.5)

                # ====== 华泰金工风格配色方案 ======
                WHITE = RGBColor(0xFF, 0xFF, 0xFF)
                DARK_BLUE = RGBColor(0x00, 0x3D, 0x6B)      # 华泰深蓝
                MEDIUM_BLUE = RGBColor(0x00, 0x5B, 0x96)     # 中蓝
                LIGHT_BLUE = RGBColor(0xD6, 0xE8, 0xF7)      # 浅蓝表头
                BLACK = RGBColor(0x00, 0x00, 0x00)
                DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
                MEDIUM_GRAY = RGBColor(0x66, 0x66, 0x66)
                LIGHT_GRAY = RGBColor(0x99, 0x99, 0x99)
                RED = RGBColor(0xCC, 0x00, 0x00)
                GREEN = RGBColor(0x00, 0x7A, 0x33)
                GOLD = RGBColor(0xC4, 0x9A, 0x2A)
                BG_LIGHT = RGBColor(0xF5, 0xF7, 0xFA)

                def add_slide():
                    """添加空白幻灯片"""
                    layout = prs.slide_layouts[6]
                    return prs.slides.add_slide(layout)

                def set_slide_bg(slide, color=WHITE):
                    """设置幻灯片背景色"""
                    background = slide.background
                    fill = background.fill
                    fill.solid()
                    fill.fore_color.rgb = color

                def _clean_md(t):
                    """去除 Markdown 格式标记（* #），让 PPT 文本更干净"""
                    import re as _re
                    if not t:
                        return t
                    # 粗体 **text** / __text__
                    t = _re.sub(r'\*\*(.+?)\*\*', r'\1', t)
                    t = _re.sub(r'__(.+?)__', r'\1', t)
                    # 斜体 *text* / _text_（单行内）
                    t = _re.sub(r'(?<!\*)\*(.+?)\*(?!\*)', r'\1', t)
                    t = _re.sub(r'(?<!_)_(.+?)_(?!_)', r'\1', t)
                    # 行首 # / * / - 列表/标题标记
                    t = _re.sub(r'^#{1,6}\s+', '', t, flags=_re.MULTILINE)
                    t = _re.sub(r'^[\*\-]\s+', '  ', t, flags=_re.MULTILINE)
                    # 清除残余的 * 和 #
                    t = t.replace('*', '').replace('#', '')
                    # 清理多余空白行
                    t = _re.sub(r'\n{3,}', '\n\n', t)
                    return t.strip()

                def add_textbox(slide, left, top, width, height, text, font_size=18,
                               bold=False, color=DARK_GRAY, alignment=PP_ALIGN.LEFT,
                               font_name="微软雅黑", italic=False):
                    """添加文本框"""
                    txBox = slide.shapes.add_textbox(
                        Inches(left), Inches(top), Inches(width), Inches(height)
                    )
                    tf = txBox.text_frame
                    tf.word_wrap = True
                    p = tf.paragraphs[0]
                    p.text = _clean_md(str(text))
                    p.font.size = Pt(font_size)
                    p.font.bold = bold
                    p.font.color.rgb = color
                    p.font.name = font_name
                    p.font.italic = italic
                    p.alignment = alignment
                    return txBox

                def add_header_bar(slide, title_text, subtitle_text=None, show_date=True):
                    """添加华泰风格页眉"""
                    bar = slide.shapes.add_shape(
                        MSO_SHAPE.RECTANGLE,
                        Inches(0), Inches(0), Inches(13.333), Inches(0.85)
                    )
                    bar.fill.solid()
                    bar.fill.fore_color.rgb = DARK_BLUE
                    bar.line.fill.background()

                    add_textbox(slide, 0.5, 0.1, 10, 0.65, title_text,
                               font_size=24, bold=True, color=WHITE)

                    if show_date:
                        date_str = datetime.now().strftime('%Y-%m-%d')
                        add_textbox(slide, 10.8, 0.22, 2.2, 0.35, date_str,
                                   font_size=10, color=RGBColor(0xBB, 0xCC, 0xDD),
                                   alignment=PP_ALIGN.RIGHT)

                    line = slide.shapes.add_shape(
                        MSO_SHAPE.RECTANGLE,
                        Inches(0.5), Inches(0.85), Inches(12.333), Inches(0.04)
                    )
                    line.fill.solid()
                    line.fill.fore_color.rgb = GOLD
                    line.line.fill.background()

                    if subtitle_text:
                        add_textbox(slide, 0.5, 0.95, 12, 0.4, subtitle_text,
                                   font_size=12, color=MEDIUM_GRAY, italic=True)

                def add_footer(slide, page_num=None):
                    """添加页脚（含免责声明提醒 + 来源标识 + 页码）"""
                    line = slide.shapes.add_shape(
                        MSO_SHAPE.RECTANGLE,
                        Inches(0.5), Inches(7.1), Inches(12.333), Inches(0.01)
                    )
                    line.fill.solid()
                    line.fill.fore_color.rgb = LIGHT_GRAY
                    line.line.fill.background()

                    # 左侧：来源标识
                    add_textbox(slide, 0.5, 7.15, 4, 0.3, "金融分析报告智能体 · 自动生成",
                               font_size=9, color=LIGHT_GRAY)
                    # 中间：免责声明提醒（行业规范要求）
                    add_textbox(slide, 4.7, 7.15, 5.5, 0.3,
                               "请务必阅读尾页重要声明及免责条款",
                               font_size=9, color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)
                    # 右侧：页码
                    if page_num is not None:
                        add_textbox(slide, 11, 7.15, 2, 0.3, str(page_num),
                                   font_size=9, color=LIGHT_GRAY, alignment=PP_ALIGN.RIGHT)

                def add_table(slide, left, top, width, height, data, col_widths=None):
                    """添加表格"""
                    rows = len(data)
                    cols = len(data[0]) if data else 0
                    if rows == 0 or cols == 0:
                        return

                    table_shape = slide.shapes.add_table(
                        rows, cols, Inches(left), Inches(top), Inches(width), Inches(height)
                    )
                    table = table_shape.table

                    if col_widths:
                        for i, w in enumerate(col_widths):
                            if i < cols:
                                table.columns[i].width = Inches(w)

                    for r in range(rows):
                        for c in range(cols):
                            cell = table.cell(r, c)
                            cell.text = str(data[r][c]) if data[r][c] is not None else ""
                            for paragraph in cell.text_frame.paragraphs:
                                paragraph.font.name = "微软雅黑"
                                if r == 0:
                                    paragraph.font.size = Pt(11)
                                    paragraph.font.bold = True
                                    paragraph.font.color.rgb = WHITE
                                    paragraph.alignment = PP_ALIGN.CENTER
                                else:
                                    paragraph.font.size = Pt(10)
                                    paragraph.font.color.rgb = DARK_GRAY
                                    paragraph.alignment = PP_ALIGN.CENTER
                            cell_fill = cell.fill
                            cell_fill.solid()
                            if r == 0:
                                cell_fill.fore_color.rgb = DARK_BLUE
                            elif r % 2 == 0:
                                cell_fill.fore_color.rgb = LIGHT_BLUE
                            else:
                                cell_fill.fore_color.rgb = WHITE
                    return table_shape

                def add_bullet_items(slide, items, left=0.7, top=1.3, width=11.5, font_size=14, color=DARK_GRAY):
                    """添加项目符号列表"""
                    txBox = slide.shapes.add_textbox(
                        Inches(left), Inches(top), Inches(width), Inches(5.5)
                    )
                    tf = txBox.text_frame
                    tf.word_wrap = True
                    for i, item in enumerate(items):
                        if i == 0:
                            p = tf.paragraphs[0]
                        else:
                            p = tf.add_paragraph()
                        p.text = f"● {_clean_md(str(item))}"
                        p.font.size = Pt(font_size)
                        p.font.color.rgb = color
                        p.font.name = "微软雅黑"
                        p.space_after = Pt(8)
                        p.space_before = Pt(3)

                def add_chart_placeholder(slide, left, top, width, height, chart_title="图表"):
                    """添加图表占位框"""
                    shape = slide.shapes.add_shape(
                        MSO_SHAPE.RECTANGLE,
                        Inches(left), Inches(top), Inches(width), Inches(height)
                    )
                    shape.fill.solid()
                    shape.fill.fore_color.rgb = RGBColor(0xF0, 0xF2, 0xF5)
                    shape.line.color.rgb = LIGHT_GRAY
                    shape.line.width = Pt(1)

                    add_textbox(slide, left + 0.2, top + 0.1, width - 0.4, 0.35,
                               f"📊 {chart_title}", font_size=11, color=MEDIUM_GRAY, italic=True)
                    add_textbox(slide, left + 0.5, top + height/2 - 0.3, width - 1, 0.5,
                               "[图表数据可视化区域]", font_size=13, color=LIGHT_GRAY,
                               alignment=PP_ALIGN.CENTER)

                def add_metric_box(slide, left, top, width, height, label, value, color=DARK_BLUE):
                    """添加关键指标框"""
                    shape = slide.shapes.add_shape(
                        MSO_SHAPE.ROUNDED_RECTANGLE,
                        Inches(left), Inches(top), Inches(width), Inches(height)
                    )
                    shape.fill.solid()
                    shape.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF7)
                    shape.line.color.rgb = MEDIUM_BLUE
                    shape.line.width = Pt(1.5)

                    add_textbox(slide, left + 0.1, top + 0.05, width - 0.2, 0.3,
                               label, font_size=10, color=MEDIUM_GRAY, alignment=PP_ALIGN.CENTER)
                    add_textbox(slide, left + 0.1, top + 0.3, width - 0.2, 0.45,
                               value, font_size=18, bold=True, color=color, alignment=PP_ALIGN.CENTER)

                # ====== 构建PPT内容 ======
                title = report_structure.get("title", "金融分析报告")
                sections = report_structure.get("sections", [])
                if not sections:
                    print("[WARN] export_to_ppt: report_structure 的 sections 为空，将生成仅有封面/目录/尾页的报告")
                    sections = [{
                        "id": "1", "title": "报告内容",
                        "content": "（报告内容未生成，请检查前置分析步骤是否成功执行。研报分析至少需要 read_file + analyze_research_report 两个步骤成功。）",
                        "subsections": []
                    }]
                page_num = 0

                # ====== 封面页 ======
                slide = add_slide()
                page_num += 1
                bg_shape = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0), Inches(0), Inches(13.333), Inches(7.5)
                )
                bg_shape.fill.solid()
                bg_shape.fill.fore_color.rgb = DARK_BLUE
                bg_shape.line.fill.background()

                gold_line = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0), Inches(2.8), Inches(13.333), Inches(0.05)
                )
                gold_line.fill.solid()
                gold_line.fill.fore_color.rgb = GOLD
                gold_line.line.fill.background()

                add_textbox(slide, 1, 1.5, 11, 0.7, "金融工程研究 / 深度研究",
                           font_size=16, color=GOLD, alignment=PP_ALIGN.CENTER)
                add_textbox(slide, 1, 3.0, 11, 1.5, title,
                           font_size=36, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)
                add_textbox(slide, 1, 4.5, 11, 0.7, "金融分析报告智能体 · 自动生成",
                           font_size=16, color=RGBColor(0xBB, 0xCC, 0xDD), alignment=PP_ALIGN.CENTER)
                add_textbox(slide, 1, 5.8, 11, 0.5,
                           f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                           font_size=12, color=RGBColor(0x88, 0xAA, 0xCC), alignment=PP_ALIGN.CENTER)

                gold_line2 = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0), Inches(6.5), Inches(13.333), Inches(0.03)
                )
                gold_line2.fill.solid()
                gold_line2.fill.fore_color.rgb = GOLD
                gold_line2.line.fill.background()

                add_textbox(slide, 1, 6.6, 11, 0.4,
                           "谨请参阅尾页重要声明及评级说明",
                           font_size=9, color=RGBColor(0x66, 0x88, 0xAA), alignment=PP_ALIGN.CENTER)

                # ====== 目录页 ======
                slide = add_slide()
                page_num += 1
                set_slide_bg(slide, WHITE)
                add_header_bar(slide, "目 录", "CONTENTS")

                # 目录：每环节一个编号，图表续页（id含"-"且页码>1）不占新编号
                toc_entries = []
                for section in sections:
                    if isinstance(section, dict):
                        sec_id = str(section.get("id", ""))
                        title = section.get("title", "")
                        if not title:
                            continue
                        # 复合ID如 "10-2"：页码>1的是续页，跳过
                        if "-" in sec_id:
                            parts = sec_id.split("-")
                            if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 1:
                                continue
                        clean = ReportToolSet._strip_title_number(title)
                        clean = re.sub(r'[（(]\d+/\d+[）)]', '', clean).strip()
                        toc_entries.append(clean)
                    else:
                        toc_entries.append(str(section))
                toc_entries = [(i + 1, t) for i, t in enumerate(toc_entries)]

                available_h = 5.2
                n_toc = len(toc_entries)
                toc_spacing = min(0.65, available_h / max(n_toc, 1))
                toc_font = 16 if toc_spacing >= 0.60 else (14 if toc_spacing >= 0.45 else 12)
                dot_size = 0.28 if toc_spacing >= 0.45 else 0.22
                num_font = 11 if toc_spacing >= 0.45 else 9
                # 两位数编号需要更宽的文本框，否则 "10" 会被截断成 "1"
                num_box_w = 0.50 if n_toc >= 10 else 0.30
                title_x = 0.85 + num_box_w  # 标题起始位置跟随编号宽度

                for j, (sec_n, sec_title) in enumerate(toc_entries):
                    y_pos = 1.5 + j * toc_spacing
                    dot = slide.shapes.add_shape(
                        MSO_SHAPE.OVAL,
                        Inches(0.8), Inches(y_pos + 0.12), Inches(dot_size), Inches(dot_size)
                    )
                    dot.fill.solid()
                    dot.fill.fore_color.rgb = DARK_BLUE
                    dot.line.fill.background()
                    add_textbox(slide, 0.83, y_pos + 0.1, num_box_w, 0.3, str(sec_n),
                               font_size=num_font, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)
                    add_textbox(slide, title_x, y_pos + 0.05, 12 - title_x, 0.45, sec_title,
                               font_size=toc_font, color=DARK_GRAY)
                add_footer(slide, page_num)

                # ====== 内容页 ======
                # ---- 排版辅助函数 ----
                TEXT_BOX_W = 11.5  # 文本区宽度（英寸）
                FOOTER_Y = 7.1     # 页脚线位置
                HEADER_H = 0.85    # 页眉高度

                def calc_lines(text, font_size, box_w=TEXT_BOX_W):
                    """估算文本在指定字号下需要的行数（含段落间距）"""
                    chars_per_line = max(1, int(box_w * 72 / font_size * 0.82))
                    total = 0
                    paras = [p.strip() for p in text.split('\n') if p.strip()]
                    if not paras:
                        paras = [text.strip()] if text.strip() else [""]
                    for para in paras:
                        lines = max(1, -(-len(para) // chars_per_line))
                        total += lines
                    # 段落间加 0.7 行的间距
                    total += max(0, len(paras) - 1) * 0.7
                    return max(1, total)

                def calc_text_height(lines, font_size):
                    """根据行数和字号计算文本实际高度（英寸）"""
                    line_h = font_size * 1.45 / 72
                    return lines * line_h

                def pick_font_size(text, available_height, box_w=TEXT_BOX_W):
                    """自动选择字号：短内容用大字号，长内容用小字号"""
                    for fs in [22, 20, 18, 16, 15, 14, 13, 12, 11]:
                        est_lines = calc_lines(text, fs, box_w)
                        est_h = calc_text_height(est_lines, fs)
                        if est_h <= available_height * 0.88:
                            return fs
                    return 11

                def split_by_lines(text, font_size, max_height, box_w=TEXT_BOX_W):
                    """按行数将文本拆分为多页，返回 [(page_text, font_size), ...]"""
                    paras = [p.strip() for p in text.split('\n') if p.strip()]
                    if not paras:
                        return [(text, font_size)]
                    chars_per_line = max(1, int(box_w * 72 / font_size * 0.82))
                    line_h = font_size * 1.45 / 72
                    max_lines = int(max_height / line_h)

                    pages = []
                    current_paras = []
                    current_lines = 0
                    for para in paras:
                        plines = max(1, -(-len(para) // chars_per_line))
                        para_cost = plines + 0.7
                        if current_paras and current_lines + para_cost > max_lines:
                            pages.append('\n'.join(current_paras))
                            current_paras = [para]
                            current_lines = para_cost
                        else:
                            current_paras.append(para)
                            current_lines += para_cost
                    if current_paras:
                        pages.append('\n'.join(current_paras))
                    return [(p, font_size) for p in pages] if pages else [(text, font_size)]

                MAX_TOTAL_CHARS = 10000
                MAX_ITEMS_PER_SLIDE = 10

                for i, section in enumerate(sections):
                    if isinstance(section, dict):
                        sec_title = ReportToolSet._strip_title_number(
                            section.get("title", f"第{i+1}部分"))
                        content = section.get("content", "")
                        items = section.get("items", [])
                        table_data = section.get("table", [])
                        metrics = section.get("metrics", [])
                        charts = section.get("charts", [])

                        if content:
                            text = str(content)
                            if len(text) > MAX_TOTAL_CHARS:
                                text = text[:MAX_TOTAL_CHARS] + "\n（内容已截断）"

                        # ---- 计算本 section 各页的排版 ----
                        # 先确定图表+分析文字总共需要的垂直空间（仅首页有图表）
                        chart_total_h = 0  # 首页图表区域总高度
                        chart_layout = None
                        _CHART_FS = 7.5          # 图表分析文字字号
                        _TITLE_H = 0.22          # 图表标题固定高度
                        _AVAIL_H = FOOTER_Y - HEADER_H - 0.3 - 0.45  # 图表可用总高度

                        if charts:
                            # 预计算每个图表的文字实际高度
                            _chart_info = []
                            for c in charts:
                                c_analysis = c.get("analysis", "")
                                c_suggestion = c.get("suggestion", "")
                                a_h = 0.0; s_h = 0.0
                                if c_analysis:
                                    a_lines = calc_lines(str(c_analysis), _CHART_FS, TEXT_BOX_W)
                                    a_h = calc_text_height(a_lines, _CHART_FS) + 0.08
                                if c_suggestion:
                                    s_lines = calc_lines(str(c_suggestion), _CHART_FS, TEXT_BOX_W - 0.3)
                                    s_h = calc_text_height(s_lines, _CHART_FS) + 0.12
                                _chart_info.append({"a_h": a_h, "s_h": s_h,
                                                    "extra_h": _TITLE_H + a_h + s_h})

                            n = len(charts)
                            if n == 1:
                                info = _chart_info[0]
                                img_h = min(4.5, _AVAIL_H - info["extra_h"] - 0.15)
                                img_h = max(1.5, img_h)
                                chart_total_h = img_h + info["extra_h"] + 0.15
                                chart_layout = {"cols": 1, "rows": 1, "img_h": img_h,
                                               "spacing_x": 0, "spacing_y": 0,
                                               "chart_info": _chart_info}
                            elif n == 2:
                                info0, info1 = _chart_info[0], _chart_info[1]
                                # 尝试一页2图：均分高度
                                per_max = (_AVAIL_H - 0.25) / 2
                                img_h0 = per_max - info0["extra_h"]
                                img_h1 = per_max - info1["extra_h"]
                                img_h = min(img_h0, img_h1, 2.8)
                                if img_h >= 1.2:
                                    # 2图能放下
                                    chart_total_h = (img_h + info0["extra_h"] +
                                                    img_h + info1["extra_h"] + 0.25)
                                    chart_layout = {"cols": 1, "rows": 2, "img_h": img_h,
                                                   "spacing_x": 0,
                                                   "spacing_y": img_h + info0["extra_h"] + 0.1,
                                                   "chart_info": _chart_info}
                                else:
                                    # 2图放不下，回退为每页1图（在渲染循环中处理多页）
                                    img_h = min(4.5, _AVAIL_H - info0["extra_h"] - 0.15)
                                    img_h = max(1.5, img_h)
                                    chart_total_h = img_h + info0["extra_h"] + 0.15
                                    chart_layout = {"cols": 1, "rows": 1, "img_h": img_h,
                                                   "spacing_x": 0, "spacing_y": 0,
                                                   "chart_info": _chart_info,
                                                   "split_pages": True}
                            else:
                                # 3+ 图表：每页最多2个，逐对计算
                                img_h = 2.2
                                nrows = -(-n // 2)
                                # 简化：使用固定 layout，文字过长时用较小图
                                for info in _chart_info:
                                    if info["extra_h"] > 1.0:
                                        img_h = 1.6
                                        break
                                chart_total_h = (img_h + max(info["extra_h"] for info in _chart_info)) * nrows + 0.3
                                chart_layout = {"cols": 2, "rows": nrows, "img_h": img_h,
                                               "spacing_x": 6.1,
                                               "spacing_y": img_h + max(info["extra_h"] for info in _chart_info) + 0.15,
                                               "chart_info": _chart_info}

                        # 首页可用高度 = 页脚线 - 页眉 - 指标卡 - 图表
                        first_page_avail = FOOTER_Y - HEADER_H - 0.45  # base from header bottom
                        if metrics:
                            first_page_avail -= 1.1  # metrics cards
                        if charts:
                            first_page_avail -= chart_total_h
                        first_page_avail = max(first_page_avail, 1.0)

                        # 续页可用高度（无图表、无指标卡）
                        cont_page_avail = FOOTER_Y - HEADER_H - 0.45
                        cont_page_avail = max(cont_page_avail, 1.5)

                        # ---- 分页：首页 + 续页 ----
                        content_pages = []  # [(text, font_size), ...]
                        if content:
                            text = str(content)
                            paras = [p.strip() for p in text.split('\n\n') if p.strip()]
                            if not paras:
                                paras = [text.strip()]

                            def split_paras_by_height(plist, fs, max_h):
                                """将段落列表按高度拆成多组，返回 [[para, ...], ...]"""
                                cpl = max(1, int(TEXT_BOX_W * 72 / fs * 0.82))
                                lh = fs * 1.45 / 72
                                mx = int(max_h / lh)
                                groups = []
                                cur = []
                                cur_ln = 0
                                for p in plist:
                                    pln = max(1, -(-len(p) // cpl))
                                    cost = pln + 0.7
                                    if cur and cur_ln + cost > mx:
                                        groups.append(cur)
                                        cur = [p]
                                        cur_ln = cost
                                    else:
                                        cur.append(p)
                                        cur_ln += cost
                                if cur:
                                    groups.append(cur)
                                return groups

                            # 第一页：可用高度较小（可能有图表/指标卡）
                            first_fs = pick_font_size(text, first_page_avail)
                            para_groups = split_paras_by_height(paras, first_fs, first_page_avail)
                            # 第一页文字
                            content_pages.append(('\n\n'.join(para_groups[0]), first_fs))
                            # 续页：用更大的空间重新排剩余段落
                            if len(para_groups) > 1:
                                remaining_paras = []
                                for grp in para_groups[1:]:
                                    remaining_paras.extend(grp)
                                remaining_text = '\n\n'.join(remaining_paras)
                                cont_fs = pick_font_size(remaining_text, cont_page_avail)
                                cont_groups = split_paras_by_height(remaining_paras, cont_fs, cont_page_avail)
                                for grp in cont_groups:
                                    content_pages.append(('\n\n'.join(grp), cont_fs))

                        # 首页文字
                        first_page_text = content_pages[0][0] if content_pages else ""
                        first_page_fs = content_pages[0][1] if content_pages else 14

                        # 项目列表分页
                        item_pages = []
                        if items:
                            for j in range(0, len(items), MAX_ITEMS_PER_SLIDE):
                                item_pages.append(items[j:j + MAX_ITEMS_PER_SLIDE])

                        total_pages = max(1, len(content_pages), len(item_pages))

                        for page_idx in range(total_pages):
                            slide = add_slide()
                            page_num += 1
                            set_slide_bg(slide, WHITE)

                            if total_pages > 1:
                                display_title = f"{sec_title}（{page_idx + 1}/{total_pages}）"
                            else:
                                display_title = sec_title

                            add_header_bar(slide, display_title)
                            current_y = 1.3

                            is_first = (page_idx == 0)
                            page_text = ""
                            page_fs = 14

                            if is_first:
                                page_text = first_page_text
                                page_fs = first_page_fs
                            elif page_idx < len(content_pages):
                                page_text = content_pages[page_idx][0]
                                page_fs = content_pages[page_idx][1]

                            # 关键指标卡片（仅首页）
                            if is_first and metrics:
                                card_count = len(metrics)
                                card_w = min(2.5, 11.5 / max(card_count, 1))
                                for j, metric in enumerate(metrics):
                                    m_left = 0.5 + j * (card_w + 0.3)
                                    add_metric_box(slide, m_left, current_y, card_w, 0.8,
                                                  metric.get("label", ""), metric.get("value", ""),
                                                  GREEN if metric.get("positive", True) else RED)
                                current_y += 1.1

                            # 正文
                            if page_text:
                                lines = calc_lines(page_text, page_fs)
                                text_h = min(calc_text_height(lines, page_fs), FOOTER_Y - current_y - 0.15)
                                add_textbox(slide, 0.7, current_y, TEXT_BOX_W, text_h + 0.3,
                                           page_text, font_size=page_fs, color=DARK_GRAY)
                                current_y += text_h + 0.25

                            # 项目列表
                            if is_first and items and not page_text:
                                add_bullet_items(slide, items[:MAX_ITEMS_PER_SLIDE], top=current_y,
                                                font_size=15 if len(items) <= 5 else 13)

                            # 表格（仅首页）
                            if is_first and table_data:
                                tbl_top = current_y + 0.1
                                tbl_h = min(3.2, 0.35 * len(table_data))
                                add_table(slide, 0.7, tbl_top, 11.5, tbl_h, table_data)
                                current_y = tbl_top + tbl_h + 0.2

                            # 图表（仅首页；若 split_pages 则只渲染第一张，其余另起页）
                            if is_first and charts and chart_layout:
                                _cl = chart_layout
                                _img_h = _cl["img_h"]
                                _chart_info = _cl.get("chart_info", [])
                                _split = _cl.get("split_pages", False)
                                _charts_to_render = charts
                                if _split:
                                    _charts_to_render = charts[:1]

                                for j, chart in enumerate(_charts_to_render):
                                    c_title = chart.get("title", f"图表{j+1}")
                                    c_b64 = chart.get("image_base64", "")
                                    c_analysis = chart.get("analysis", "")
                                    c_suggestion = chart.get("suggestion", "")
                                    col = j % _cl["cols"]
                                    row = j // _cl["cols"]
                                    c_left = 0.65 + col * _cl["spacing_x"]
                                    c_top = current_y + row * _cl["spacing_y"]
                                    target_w = TEXT_BOX_W if _cl["cols"] == 1 else 5.8
                                    # 取该图表的实际文字高度
                                    info_j = _chart_info[j] if j < len(_chart_info) else {}
                                    _a_h = info_j.get("a_h", 0.45 if c_analysis else 0)
                                    _s_h = info_j.get("s_h", 0.28 if c_suggestion else 0)
                                    if c_b64:
                                        try:
                                            import base64, io
                                            img_data = base64.b64decode(c_b64)
                                            img_stream = io.BytesIO(img_data)
                                            from PIL import Image
                                            pil_img = Image.open(img_stream)
                                            iw, ih = pil_img.size
                                            ratio = min(target_w / iw, _img_h / ih)
                                            disp_w = iw * ratio
                                            disp_h = ih * ratio
                                            img_stream.seek(0)
                                            pic = slide.shapes.add_picture(
                                                img_stream,
                                                Inches(c_left + (target_w - disp_w) / 2),
                                                Inches(c_top),
                                                Inches(disp_w), Inches(disp_h)
                                            )
                                            pic.line.color.rgb = LIGHT_GRAY
                                            pic.line.width = Pt(1)
                                            title_y = c_top + disp_h + 0.02
                                            add_textbox(slide, c_left + 0.05, title_y, target_w - 0.1, 0.22,
                                                       c_title, font_size=9, bold=True, color=DARK_BLUE)
                                            if c_analysis:
                                                analysis_y = title_y + 0.2
                                                add_textbox(slide, c_left + 0.05, analysis_y, target_w - 0.1, _a_h,
                                                           c_analysis, font_size=7.5, color=DARK_GRAY)
                                            if c_suggestion:
                                                sug_y = title_y + (0.2 + _a_h if c_analysis else 0.2)
                                                sug_box = slide.shapes.add_shape(
                                                    MSO_SHAPE.ROUNDED_RECTANGLE,
                                                    Inches(c_left + 0.05), Inches(sug_y),
                                                    Inches(target_w - 0.1), Inches(_s_h)
                                                )
                                                sug_box.fill.solid()
                                                sug_box.fill.fore_color.rgb = RGBColor(0xFF, 0xF8, 0xE1)
                                                sug_box.line.color.rgb = GOLD
                                                sug_box.line.width = Pt(0.8)
                                                add_textbox(slide, c_left + 0.15, sug_y + 0.02, target_w - 0.3, _s_h - 0.04,
                                                           f"💡 {c_suggestion}", font_size=7.5, bold=False, color=DARK_BLUE)
                                        except Exception as e:
                                            print(f"  [WARN] 图表图片嵌入失败 ({e})，使用占位框")
                                            add_chart_placeholder(slide, c_left, c_top, target_w, _img_h, c_title)
                                    else:
                                        add_chart_placeholder(slide, c_left, c_top, target_w, _img_h, c_title)

                            add_footer(slide, page_num)

                            # split_pages: 为剩余图表额外生成页面
                            if is_first and charts and chart_layout and chart_layout.get("split_pages"):
                                for extra_j in range(1, len(charts)):
                                    extra_slide = add_slide()
                                    page_num += 1
                                    set_slide_bg(extra_slide, WHITE)
                                    add_header_bar(extra_slide,
                                                   f"{sec_title}（{extra_j + 1}/{len(charts)}）")
                                    chart = charts[extra_j]
                                    c_title = chart.get("title", f"图表{extra_j+1}")
                                    c_b64 = chart.get("image_base64", "")
                                    c_analysis = chart.get("analysis", "")
                                    c_suggestion = chart.get("suggestion", "")
                                    info_j = _chart_info[extra_j] if extra_j < len(_chart_info) else {}
                                    _a_h = info_j.get("a_h", 0.45 if c_analysis else 0)
                                    _s_h = info_j.get("s_h", 0.28 if c_suggestion else 0)
                                    # 单图模式：图占较大空间
                                    _ex_img_h = min(4.5, FOOTER_Y - 1.3 - _TITLE_H - _a_h - _s_h - 0.3)
                                    _ex_img_h = max(1.5, _ex_img_h)
                                    target_w = TEXT_BOX_W
                                    c_left = 0.65
                                    c_top = 1.3
                                    if c_b64:
                                        try:
                                            import base64, io
                                            img_data = base64.b64decode(c_b64)
                                            img_stream = io.BytesIO(img_data)
                                            from PIL import Image
                                            pil_img = Image.open(img_stream)
                                            iw, ih = pil_img.size
                                            ratio = min(target_w / iw, _ex_img_h / ih)
                                            disp_w = iw * ratio
                                            disp_h = ih * ratio
                                            img_stream.seek(0)
                                            pic = extra_slide.shapes.add_picture(
                                                img_stream,
                                                Inches(c_left + (target_w - disp_w) / 2),
                                                Inches(c_top),
                                                Inches(disp_w), Inches(disp_h)
                                            )
                                            pic.line.color.rgb = LIGHT_GRAY
                                            pic.line.width = Pt(1)
                                            title_y = c_top + disp_h + 0.02
                                            add_textbox(extra_slide, c_left + 0.05, title_y, target_w - 0.1, 0.22,
                                                       c_title, font_size=9, bold=True, color=DARK_BLUE)
                                            if c_analysis:
                                                analysis_y = title_y + 0.2
                                                add_textbox(extra_slide, c_left + 0.05, analysis_y, target_w - 0.1, _a_h,
                                                           c_analysis, font_size=7.5, color=DARK_GRAY)
                                            if c_suggestion:
                                                sug_y = title_y + (0.2 + _a_h if c_analysis else 0.2)
                                                sug_box = extra_slide.shapes.add_shape(
                                                    MSO_SHAPE.ROUNDED_RECTANGLE,
                                                    Inches(c_left + 0.05), Inches(sug_y),
                                                    Inches(target_w - 0.1), Inches(_s_h)
                                                )
                                                sug_box.fill.solid()
                                                sug_box.fill.fore_color.rgb = RGBColor(0xFF, 0xF8, 0xE1)
                                                sug_box.line.color.rgb = GOLD
                                                sug_box.line.width = Pt(0.8)
                                                add_textbox(extra_slide, c_left + 0.15, sug_y + 0.02, target_w - 0.3, _s_h - 0.04,
                                                           f"💡 {c_suggestion}", font_size=7.5, bold=False, color=DARK_BLUE)
                                        except Exception as e:
                                            print(f"  [WARN] 图表分页图片嵌入失败 ({e})")
                                            add_chart_placeholder(extra_slide, c_left, c_top, target_w, _ex_img_h, c_title)
                                    else:
                                        add_chart_placeholder(extra_slide, c_left, c_top, target_w, _ex_img_h, c_title)
                                    add_footer(extra_slide, page_num)

                    else:
                        slide = add_slide()
                        page_num += 1
                        set_slide_bg(slide, WHITE)
                        add_header_bar(slide, f"第{i+1}部分")
                        txt = str(section)[:2000]
                        fs = pick_font_size(txt, FOOTER_Y - HEADER_H - 0.5)
                        add_textbox(slide, 0.7, 1.3, TEXT_BOX_W, 5.5, txt, font_size=fs, color=DARK_GRAY)
                        add_footer(slide, page_num)

                # ====== 尾页 ======
                slide = add_slide()
                page_num += 1
                bg_shape = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0), Inches(0), Inches(13.333), Inches(7.5)
                )
                bg_shape.fill.solid()
                bg_shape.fill.fore_color.rgb = DARK_BLUE
                bg_shape.line.fill.background()

                gold_line = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0), Inches(3.0), Inches(13.333), Inches(0.04)
                )
                gold_line.fill.solid()
                gold_line.fill.fore_color.rgb = GOLD
                gold_line.line.fill.background()

                add_textbox(slide, 1, 3.2, 11, 1.2, "感谢阅读",
                           font_size=40, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)
                add_textbox(slide, 1, 4.6, 11, 0.7, "金融分析报告智能体 · 自动生成",
                           font_size=16, color=RGBColor(0xBB, 0xCC, 0xDD), alignment=PP_ALIGN.CENTER)

                disclaimer_text = (
                    "免责声明\n"
                    "本报告基于可靠信息编制，但不对信息的准确性及完整性作任何保证。"
                    "本报告所载意见、评估及预测仅反映报告发布当日的观点和判断。"
                    "本报告不构成所述证券的买卖出价或征价，投资者应当充分考虑自身特定状况。"
                )
                add_textbox(slide, 1.5, 5.8, 10, 1.2, disclaimer_text,
                           font_size=9, color=RGBColor(0x88, 0xAA, 0xCC), alignment=PP_ALIGN.CENTER)

                # 尾页页脚（适配深色背景）
                end_footer_line = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE,
                    Inches(0.5), Inches(7.1), Inches(12.333), Inches(0.01)
                )
                end_footer_line.fill.solid()
                end_footer_line.fill.fore_color.rgb = RGBColor(0x44, 0x66, 0x88)
                end_footer_line.line.fill.background()
                add_textbox(slide, 0.5, 7.15, 4, 0.3, "金融分析报告智能体 · 自动生成",
                           font_size=9, color=RGBColor(0x88, 0xAA, 0xCC))
                add_textbox(slide, 4.7, 7.15, 5.5, 0.3,
                           "免责声明详见本页",
                           font_size=9, color=RGBColor(0x88, 0xAA, 0xCC), alignment=PP_ALIGN.CENTER)
                add_textbox(slide, 11, 7.15, 2, 0.3, str(page_num),
                           font_size=9, color=RGBColor(0x88, 0xAA, 0xCC), alignment=PP_ALIGN.RIGHT)

                # 保存
                output_dir = os.path.dirname(output_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                prs.save(output_path)

                return {
                    "success": True,
                    "output_path": output_path,
                    "status": f"PPT已生成: {output_path}",
                    "slide_count": len(prs.slides)
                }
            except ImportError:
                return {
                    "success": False,
                    "error": "请安装 python-pptx 库: pip install python-pptx",
                    "output_path": output_path
                }
            except Exception as e:
                return {
                    "success": False,
                    "error": str(e),
                    "output_path": output_path
                }
        
        metadata = ToolMetadata(
            name="export_to_ppt",
            description="导出报告为PPT格式，支持标题、章节、表格、图表占位、关键指标卡片等",
            category="report",
            parameters={
                "report_structure": create_param_schema("object", "报告结构", True),
                "output_path": create_param_schema("string", "输出路径", True),
                "template": create_param_schema("string", "PPT模板路径", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)

    @staticmethod
    def export_to_docx() -> Tool:
        """导出到Word文档（专业研报风格）"""
        def func(report_structure: Dict, output_path: str) -> Dict:
            try:
                from docx import Document
                from docx.shared import Inches, Pt, Cm, RGBColor, Emu
                from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
                from docx.enum.table import WD_TABLE_ALIGNMENT
                from docx.oxml.ns import qn, nsdecls
                from docx.oxml import parse_xml
                import os
                from datetime import datetime

                doc = Document()

                # ====== 配色方案 ======
                DARK_BLUE = RGBColor(0x00, 0x3D, 0x6B)
                MEDIUM_BLUE = RGBColor(0x00, 0x5B, 0x96)
                DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
                MEDIUM_GRAY = RGBColor(0x66, 0x66, 0x66)
                LIGHT_GRAY = RGBColor(0x99, 0x99, 0x99)
                RED = RGBColor(0xCC, 0x00, 0x00)
                GREEN = RGBColor(0x00, 0x7A, 0x33)
                GOLD = RGBColor(0xC4, 0x9A, 0x2A)
                WHITE = RGBColor(0xFF, 0xFF, 0xFF)
                BG_LIGHT_BLUE = "D6E8F7"
                HEADER_BG = "003D6B"

                # ====== 页面设置 ======
                for sec in doc.sections:
                    sec.top_margin = Cm(2.54)
                    sec.bottom_margin = Cm(2.54)
                    sec.left_margin = Cm(3.0)
                    sec.right_margin = Cm(3.0)

                # ====== 默认样式 ======
                style = doc.styles['Normal']
                font = style.font
                font.name = '微软雅黑'
                font.size = Pt(11)
                font.color.rgb = DARK_GRAY
                style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
                from docx.enum.text import WD_LINE_SPACING
                style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                style.paragraph_format.line_spacing = 1.35
                style.paragraph_format.space_after = Pt(6)

                # ====== 辅助函数 ======
                def set_run_font(run, size=11, bold=False, color=DARK_GRAY, font_name='微软雅黑'):
                    """统一设置run字体"""
                    run.font.name = font_name
                    run.element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
                    run.font.size = Pt(size)
                    run.font.bold = bold
                    run.font.color.rgb = color

                def add_separator(char="─", count=60, color=LIGHT_GRAY, size=8):
                    """添加分隔线"""
                    p = doc.add_paragraph()
                    p.paragraph_format.space_before = Pt(4)
                    p.paragraph_format.space_after = Pt(4)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(char * count)
                    set_run_font(run, size=size, color=color)
                    return p

                def add_heading_numbered(number, text, level=1):
                    """添加带编号的标题，匹配参考文档风格"""
                    if level == 1:
                        p = doc.add_paragraph()
                        p.paragraph_format.space_before = Pt(24)
                        p.paragraph_format.space_after = Pt(12)
                        run = p.add_run(f"{number}  {text}")
                        set_run_font(run, size=18, bold=True, color=DARK_BLUE)
                        # 下方分隔线
                        add_separator("─", 60, LIGHT_GRAY, 7)
                        return p
                    elif level == 2:
                        p = doc.add_paragraph()
                        p.paragraph_format.space_before = Pt(16)
                        p.paragraph_format.space_after = Pt(8)
                        run = p.add_run(f"{number}  {text}")
                        set_run_font(run, size=14, bold=True, color=MEDIUM_BLUE)
                        return p
                    else:
                        p = doc.add_paragraph()
                        p.paragraph_format.space_before = Pt(10)
                        p.paragraph_format.space_after = Pt(6)
                        run = p.add_run(f"{number}  {text}")
                        set_run_font(run, size=12, bold=True, color=DARK_GRAY)
                        return p

                def add_content_paragraph(text, size=11, indent=False, color=DARK_GRAY, bold=False):
                    """添加正文段落，支持多行文本和markdown风格的粗体标记"""
                    # 按换行分割
                    segments = text.split('\n')
                    for seg in segments:
                        seg = seg.strip()
                        if not seg:
                            continue
                        # 处理 **粗体** 标记
                        parts = []
                        remaining = seg
                        while '**' in remaining:
                            idx = remaining.index('**')
                            if idx > 0:
                                parts.append((remaining[:idx], False))
                            remaining = remaining[idx+2:]
                            if '**' in remaining:
                                end_idx = remaining.index('**')
                                parts.append((remaining[:end_idx], True))
                                remaining = remaining[end_idx+2:]
                            else:
                                parts.append((remaining, True))
                                remaining = ""
                        if remaining:
                            parts.append((remaining, False))

                        if not parts:
                            parts = [(seg, False)]

                        if len(parts) == 1 and not parts[0][1]:
                            # 简单段落
                            p = doc.add_paragraph()
                            if indent:
                                p.paragraph_format.first_line_indent = Cm(0.7)
                            p.paragraph_format.line_spacing = Pt(20)
                            p.paragraph_format.space_after = Pt(6)
                            run = p.add_run(parts[0][0])
                            set_run_font(run, size=size, bold=bold, color=color)
                        else:
                            p = doc.add_paragraph()
                            if indent:
                                p.paragraph_format.first_line_indent = Cm(0.7)
                            p.paragraph_format.line_spacing = Pt(20)
                            p.paragraph_format.space_after = Pt(6)
                            for part_text, part_bold in parts:
                                run = p.add_run(part_text)
                                set_run_font(run, size=size, bold=part_bold or bold, color=color)

                def add_bullet(text, size=11, color=DARK_GRAY, bold_prefix=""):
                    """添加项目符号段落"""
                    p = doc.add_paragraph()
                    p.paragraph_format.space_after = Pt(5)
                    p.paragraph_format.line_spacing = Pt(19)
                    p.paragraph_format.left_indent = Cm(0.5)
                    full_text = f"● {text}"
                    if bold_prefix:
                        run_b = p.add_run(f"● {bold_prefix}")
                        set_run_font(run_b, size=size, bold=True, color=color)
                        run_t = p.add_run(text)
                        set_run_font(run_t, size=size, color=color)
                    else:
                        run = p.add_run(full_text)
                        set_run_font(run, size=size, color=color)
                    return p

                def add_table_professional(data, col_widths=None):
                    """添加专业表格：深蓝表头、交替行颜色、居中对齐"""
                    rows = len(data)
                    cols = len(data[0]) if data else 0
                    if rows == 0 or cols == 0:
                        return None

                    table = doc.add_table(rows=rows, cols=cols)
                    table.alignment = WD_TABLE_ALIGNMENT.CENTER
                    table.style = 'Table Grid'

                    # 设置列宽
                    if col_widths:
                        for i, w in enumerate(col_widths):
                            if i < cols:
                                for row in table.rows:
                                    row.cells[i].width = Cm(w)

                    for r in range(rows):
                        for c in range(cols):
                            cell = table.cell(r, c)
                            val = data[r][c]
                            cell.text = str(val) if val is not None else ""

                            # 设置段落格式
                            for paragraph in cell.paragraphs:
                                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                paragraph.paragraph_format.space_before = Pt(3)
                                paragraph.paragraph_format.space_after = Pt(3)
                                paragraph.paragraph_format.line_spacing = Pt(16)
                                for run in paragraph.runs:
                                    set_run_font(run,
                                        size=9.5 if r == 0 else 9.5,
                                        bold=(r == 0),
                                        color=WHITE if r == 0 else DARK_GRAY)

                            # 单元格背景色
                            if r == 0:
                                fill_color = HEADER_BG
                            elif r % 2 == 0:
                                fill_color = BG_LIGHT_BLUE
                            else:
                                fill_color = "FFFFFF"
                            shading = parse_xml(
                                f'<w:shd {nsdecls("w")} w:fill="{fill_color}" w:val="clear"/>')
                            cell._tc.get_or_add_tcPr().append(shading)

                    # 表格后空行
                    doc.add_paragraph()
                    return table

                def add_cover_page(title, subtitle="", date_range=""):
                    """添加专业封面页"""
                    # 上部留白
                    for _ in range(5):
                        doc.add_paragraph()

                    # 报告类型
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run("金融工程研究 / 深度研究")
                    set_run_font(run, size=14, bold=True, color=GOLD)

                    doc.add_paragraph()

                    # 主标题（深蓝色）
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(title)
                    set_run_font(run, size=26, bold=True, color=DARK_BLUE)

                    # 副标题
                    if subtitle:
                        doc.add_paragraph()
                        p = doc.add_paragraph()
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        run = p.add_run(subtitle)
                        set_run_font(run, size=13, color=MEDIUM_GRAY)

                    doc.add_paragraph()

                    # 分析区间
                    if date_range:
                        p = doc.add_paragraph()
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        run = p.add_run(date_range)
                        set_run_font(run, size=11, color=MEDIUM_GRAY)

                    # 生成信息
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(f"金融分析报告智能体 · 自动生成 | {datetime.now().strftime('%Y年%m月%d日')}")
                    set_run_font(run, size=10, color=LIGHT_GRAY)

                    # 留白
                    for _ in range(4):
                        doc.add_paragraph()

                    # 底部分隔线
                    add_separator("─", 60, LIGHT_GRAY, 7)

                    # 封面免责
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(6)
                    run = p.add_run("谨请参阅尾页重要声明及评级说明")
                    set_run_font(run, size=9, color=LIGHT_GRAY)

                # ====== 构建文档 ======
                title = report_structure.get("title", "金融分析报告")
                sections = report_structure.get("sections", [])

                # ---- 提取日期范围信息（尝试从第1节content中提取） ----
                date_range_str = ""
                if sections:
                    sec1 = sections[0] if isinstance(sections[0], dict) else {}
                    sec_id = sec1.get("id", "")
                    if sec_id == "1":
                        # 不在封面上放日期范围，保持简洁
                        pass

                # ====== 封面 ======
                add_cover_page(title)
                doc.add_page_break()

                # ====== 目录页 ======
                # 目录标题
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(20)
                run = p.add_run("目  录")
                set_run_font(run, size=20, bold=True, color=DARK_BLUE)
                add_separator("─", 60, LIGHT_GRAY, 7)

                # 目录项 — 每环节一个编号，图表续页（id含"-"且页码>1）跳过
                sec_num = 0
                for section in sections:
                    if isinstance(section, dict):
                        sec_id = str(section.get("id", ""))
                        sec_title = section.get("title", "")
                        if not sec_title:
                            continue
                        # 复合ID如 "10-2"：续页跳过
                        if "-" in sec_id:
                            parts = sec_id.split("-")
                            if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 1:
                                continue
                        sec_num += 1
                        if sec_title.startswith("可视化图表"):
                            p = doc.add_paragraph()
                            p.paragraph_format.space_after = Pt(6)
                            run = p.add_run(f"  {sec_num}.  可视化图表")
                            set_run_font(run, size=12, color=DARK_BLUE)
                        else:
                            clean_title = ReportToolSet._strip_title_number(sec_title)
                            p = doc.add_paragraph()
                            p.paragraph_format.space_after = Pt(6)
                            run = p.add_run(f"  {sec_num}.  {clean_title}")
                            set_run_font(run, size=12, color=DARK_BLUE)
                    else:
                        sec_num += 1
                        p = doc.add_paragraph()
                        p.paragraph_format.space_after = Pt(6)
                        run = p.add_run(f"  {sec_num}.  {str(section)}")
                        set_run_font(run, size=12, color=DARK_BLUE)

                doc.add_page_break()

                # ====== 正文内容 ======
                sec_num = 0
                for i, section in enumerate(sections):
                    if isinstance(section, dict):
                        sec_title = ReportToolSet._strip_title_number(
                            section.get("title", f"第{i+1}部分"))
                        content = section.get("content", "")
                        items = section.get("items", [])
                        table_data = section.get("table", [])
                        charts = section.get("charts", [])

                        # 跳过分页标记
                        if sec_title.startswith("可视化图表"):
                            sec_num += 1
                        else:
                            sec_num += 1

                        # 可视化图表特殊处理
                        if charts and sec_title.startswith("可视化图表"):
                            p = doc.add_paragraph()
                            p.paragraph_format.space_before = Pt(20)
                            run = p.add_run(f"{sec_num}  {sec_title}")
                            set_run_font(run, size=16, bold=True, color=DARK_BLUE)
                            add_separator("─", 60, LIGHT_GRAY, 7)

                            if content:
                                add_content_paragraph(content, size=10)

                            for chart in charts:
                                c_title = chart.get("title", "图表")
                                c_analysis = chart.get("analysis", "")
                                c_suggestion = chart.get("suggestion", "")
                                c_b64 = chart.get("image_base64", "")

                                # 图表标题
                                p = doc.add_paragraph()
                                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                p.paragraph_format.space_before = Pt(12)
                                run = p.add_run(f"【{c_title}】")
                                set_run_font(run, size=11, bold=True, color=DARK_BLUE)

                                # 嵌入图片
                                if c_b64:
                                    try:
                                        import base64, io
                                        from PIL import Image
                                        img_data = base64.b64decode(c_b64)
                                        img_stream = io.BytesIO(img_data)
                                        img_stream.seek(0)
                                        # 按比例缩放到合适宽度
                                        doc.add_picture(img_stream, width=Inches(5.5))
                                        last_paragraph = doc.paragraphs[-1]
                                        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                    except Exception as e:
                                        p = doc.add_paragraph()
                                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                        run = p.add_run(f"[图表图片嵌入失败: {e}]")
                                        set_run_font(run, size=9, color=LIGHT_GRAY)
                                else:
                                    # 占位框
                                    p = doc.add_paragraph()
                                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                    run = p.add_run("[图表数据可视化区域]")
                                    set_run_font(run, size=9, color=LIGHT_GRAY)

                                # 图表分析
                                if c_analysis:
                                    p = doc.add_paragraph()
                                    p.paragraph_format.space_before = Pt(4)
                                    run = p.add_run(f"分析：{c_analysis}")
                                    set_run_font(run, size=9, color=DARK_GRAY)

                                # 投资建议
                                if c_suggestion:
                                    p = doc.add_paragraph()
                                    p.paragraph_format.space_before = Pt(2)
                                    run = p.add_run(f"💡 建议：{c_suggestion}")
                                    set_run_font(run, size=9, color=MEDIUM_BLUE)

                                doc.add_paragraph()  # 图表间空行
                        else:
                            # 普通章节
                            add_heading_numbered(sec_num, sec_title)

                            # 正文内容
                            if content:
                                # 检测内容是否包含项目符号
                                if '\n●' in content or content.startswith('●'):
                                    for line in content.split('\n'):
                                        line = line.strip()
                                        if line.startswith('●'):
                                            add_bullet(line[1:].strip(), size=11)
                                        elif line:
                                            add_content_paragraph(line, size=11)
                                else:
                                    add_content_paragraph(content, size=11, indent=True)

                            # 项目列表
                            if items:
                                for item in items:
                                    add_bullet(item, size=11)

                            # 表格
                            if table_data and len(table_data) > 1:
                                add_table_professional(table_data)

                    else:
                        sec_num += 1
                        add_heading_numbered(sec_num, f"第{i+1}部分")
                        add_content_paragraph(str(section)[:2000], size=11)

                    # 除了最后一节，章节间加分页符
                    if i < len(sections) - 1:
                        # 可视化图表节不强制分页
                        next_section = sections[i+1]
                        if isinstance(next_section, dict):
                            next_title = next_section.get("title", "")
                            current_is_chart = sec_title.startswith("可视化图表") if isinstance(sec_title, str) else False
                            next_is_chart = next_title.startswith("可视化图表") if isinstance(next_title, str) else False
                            if not current_is_chart and not next_is_chart:
                                doc.add_page_break()

                # ====== 尾页 ======
                doc.add_page_break()

                # 留白
                for _ in range(5):
                    doc.add_paragraph()

                add_separator("─", 60, LIGHT_GRAY, 7)

                # 免责声明标题
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(16)
                run = p.add_run("免责声明")
                set_run_font(run, size=18, bold=True, color=DARK_BLUE)

                doc.add_paragraph()

                # 完整免责声明
                disclaimer_full = [
                    "本报告由金融分析报告智能体基于公开市场数据自动生成，仅供投资者参考。",
                    "本报告不构成任何形式的投资建议或证券买卖推荐。",
                    "",
                    "本报告所载信息来源于公开数据，不对其准确性、完整性或时效性做任何保证。",
                    "本报告涉及的技术指标、评分体系和投资策略均基于历史数据回测或计算，",
                    "历史表现不代表未来收益，模型存在失效的可能。",
                    "",
                    "投资者应充分认识证券投资的风险，根据自身的财务状况、风险承受能力",
                    "和投资目标独立做出投资决策，并自行承担全部投资结果。",
                    "",
                    "报告中的分析观点仅反映报告生成时刻的市场状况和技术指标读数，",
                    "随市场变化可能失效，恕不另行通知。",
                    "",
                    "市场有风险，投资需谨慎。请勿将本报告作为唯一投资决策依据。",
                ]
                for line in disclaimer_full:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after = Pt(3)
                    if not line:
                        p.paragraph_format.space_after = Pt(8)
                        continue
                    run = p.add_run(line)
                    set_run_font(run, size=10, color=MEDIUM_GRAY)

                # 感谢阅读
                doc.add_paragraph()
                doc.add_paragraph()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(20)
                run = p.add_run("—  感谢阅读  —")
                set_run_font(run, size=16, bold=True, color=DARK_BLUE)

                # ====== 保存 ======
                output_dir = os.path.dirname(output_path)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                doc.save(output_path)

                print(f"[DOCX] 报告已生成: {output_path}")
                return {
                    "success": True,
                    "output_path": output_path,
                    "status": f"Word文档已生成: {output_path}"
                }
            except ImportError as e:
                return {
                    "success": False,
                    "error": f"缺少依赖库: {e}. 请运行 pip install python-docx Pillow",
                    "output_path": output_path
                }
            except Exception as e:
                import traceback
                traceback.print_exc()
                return {
                    "success": False,
                    "error": str(e),
                    "output_path": output_path
                }

        metadata = ToolMetadata(
            name="export_to_docx",
            description="导出报告为Word文档格式（.docx），专业研报风格，支持标题、章节、表格、图表嵌入等",
            category="report",
            parameters={
                "report_structure": create_param_schema("object", "报告结构", True),
                "output_path": create_param_schema("string", "输出路径", True)
            },
            return_type="dict"
        )
        return Tool(func, metadata)

    @staticmethod
    def generate_report_summary() -> Tool:
        """生成报告摘要"""
        def func(key_findings: List[str], metrics: Dict,
                recommendations: Optional[List[str]] = None) -> Dict:
            """
            生成报告执行摘要
            
            Args:
                key_findings: 核心发现列表
                metrics: 关键指标字典
                recommendations: 投资建议列表
            
            Returns:
                报告摘要
            """
            try:
                # 自动转换 list[dict] → dict（兼容 analyze_research_report 的 key_metrics 输出）
                if isinstance(metrics, list):
                    converted = {}
                    for item in metrics:
                        if isinstance(item, dict):
                            name = item.get("metric", item.get("name", ""))
                            val = item.get("value", "")
                            if name:
                                converted[name] = val
                    if converted:
                        metrics = converted
                    else:
                        return {"error": "metrics 参数为空列表或无法提取键值对，请提供有效的 dict 或 list[dict]"}

                # DataFrame → dict 自动转换
                if isinstance(metrics, pd.DataFrame):
                    metrics = metrics.to_dict()

                summary = {
                    "核心发现": key_findings,
                    "关键指标": metrics,
                    "投资建议": recommendations or []
                }

                def _safe_format_value(value) -> str:
                    """安全格式化指标值，处理 DataFrame/Series/ndarray 等非标量类型"""
                    if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray)):
                        return str(value)
                    if isinstance(value, float):
                        if abs(value) < 1:
                            return f"{value:.2%}"
                        return f"{value:.2f}"
                    if isinstance(value, (int, np.integer)):
                        return str(value)
                    if isinstance(value, (np.floating,)):
                        v = float(value)
                        if abs(v) < 1:
                            return f"{v:.2%}"
                        return f"{v:.2f}"
                    return str(value)

                # 生成文本摘要
                text_parts = ["【核心发现】"]
                for i, finding in enumerate(key_findings, 1):
                    text_parts.append(f"{i}. {finding}")

                text_parts.append("\n【关键指标】")
                if isinstance(metrics, dict):
                    for key, value in metrics.items():
                        text_parts.append(f"{key}: {_safe_format_value(value)}")
                elif isinstance(metrics, list):
                    for item in metrics:
                        text_parts.append(str(item))
                
                if recommendations:
                    text_parts.append("\n【投资建议】")
                    for i, rec in enumerate(recommendations, 1):
                        text_parts.append(f"{i}. {rec}")
                
                return {
                    "summary": summary,
                    "text": "\n".join(text_parts)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="generate_report_summary",
            description="生成报告执行摘要",
            category="report",
            parameters={
                "key_findings": create_param_schema("array", "核心发现列表", True),
                "metrics": create_param_schema("object", "关键指标字典", True),
                "recommendations": create_param_schema("array", "投资建议列表", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
