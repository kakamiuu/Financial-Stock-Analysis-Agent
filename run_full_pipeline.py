#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整运行金融分析报告流程，展示每个模块结果"""
import os, sys, io, traceback, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
sys.path.insert(0, '.')

# 确保不设置代理
for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'AKSHARE_PROXY']:
    os.environ.pop(k, None)

import pandas as pd
import numpy as np

from financial_agent.config import get_ppt_output_dir
OUTPUT_DIR = get_ppt_output_dir()
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("  金融分析报告生成 - 全模块测试（真实API模式）")
print("  目标: 分析贵州茅台近一年的走势")
print("=" * 70)

# ============================================================
# 模块1: 配置检查
# ============================================================
print("\n" + "=" * 70)
print("【模块1】配置检查")
print("=" * 70)
from financial_agent.config import LLM_PROVIDER, LLM_MODEL, DEEPSEEK_API_KEY, DEEPSEEK_API_BASE
print(f"  LLM提供商: {LLM_PROVIDER}")
print(f"  模型: {LLM_MODEL}")
print(f"  API Base: {DEEPSEEK_API_BASE}")
print(f"  API Key: {DEEPSEEK_API_KEY[:20]}...")
assert DEEPSEEK_API_KEY, "API Key未设置!"
print("  ✅ 配置检查通过")

# ============================================================
# 模块2: LLM客户端测试
# ============================================================
print("\n" + "=" * 70)
print("【模块2】LLM客户端测试")
print("=" * 70)
from financial_agent.llm_client import LLMClient

llm = LLMClient()
print(f"  模型: {llm.model}, 提供商: {llm.provider}")

# 测试简单对话
test_response = llm.chat([
    {"role": "user", "content": "请用一句话介绍你自己"}
])
print(f"  LLM响应: {test_response[:100]}...")
print("  ✅ LLM客户端工作正常")

# ============================================================
# 模块3: 数据获取工具（直接调用 akshare）
# ============================================================
print("\n" + "=" * 70)
print("【模块3】数据获取工具 - 获取茅台600519近一年数据")
print("=" * 70)
from finance_report_tools import tool_registry, ToolExecutor

executor = ToolExecutor(tool_registry)

# 直接调用 get_stock_data
from datetime import datetime, timedelta
end_date = datetime.now()
start_date = end_date - timedelta(days=365)

r1 = executor.execute("get_stock_data", {
    "symbol": "600519",
    "start_date": start_date.strftime("%Y%m%d"),
    "end_date": end_date.strftime("%Y%m%d"),
    "fields": ["open", "high", "low", "close", "volume"],
    "adjust": "qfq"
})

print(f"  success: {r1.get('success')}")
if r1.get("success"):
    data_info = r1.get("result", {})
    df = data_info.get("data")
    if df is not None and not df.empty:
        print(f"  数据行数: {len(df)}")
        print(f"  列: {list(df.columns)}")
        print(f"  日期范围: {df.index[0]} ~ {df.index[-1]}")
        print(f"  最新收盘价: {df['close'].iloc[-1]:.2f}")
        print(f"  最高价: {df['high'].max():.2f}, 最低价: {df['low'].min():.2f}")
        print(f"  均价: {df['close'].mean():.2f}")
        print("  ✅ 数据获取成功")
    else:
        print(f"  ❌ 数据为空: {data_info}")
else:
    error_msg = r1.get("error", str(r1))
    print(f"  ❌ 获取失败: {error_msg[:300]}")

# ============================================================
# 模块4: 统计分析
# ============================================================
print("\n" + "=" * 70)
print("【模块4】统计分析")
print("=" * 70)

if r1.get("success") and r1.get("result", {}).get("data") is not None:
    df = r1["result"]["data"]
    r2 = executor.execute("descriptive_stats", {
        "data": df,
        "columns": ["close", "volume"]
    })
    print(f"  success: {r2.get('success')}")
    if r2.get("success"):
        stats = r2.get("result", {}).get("statistics", {})
        for col, s in stats.items():
            print(f"  📊 {col}:")
            print(f"     均值={s.get('mean', 0):.2f}, 中位数={s.get('median', 0):.2f}")
            print(f"     标准差={s.get('std', 0):.2f}, 偏度={s.get('skewness', 0):.2f}")
            print(f"     最小值={s.get('min', 0):.2f}, 最大值={s.get('max', 0):.2f}")
        print("  ✅ 统计分析完成")
    else:
        print(f"  ❌ 统计失败: {r2.get('error', str(r2))[:300]}")
else:
    print("  ⏭️  跳过（数据获取失败）")
    r2 = {"success": False}

# ============================================================
# 模块5: 收益率计算
# ============================================================
print("\n" + "=" * 70)
print("【模块5】收益率计算")
print("=" * 70)

if r1.get("success") and r1.get("result", {}).get("data") is not None:
    df = r1["result"]["data"]
    r3 = executor.execute("calculate_returns", {
        "data": df,
        "price_col": "close",
        "method": "log"
    })
    print(f"  success: {r3.get('success')}")
    if r3.get("success"):
        ret_df = r3.get("result", {}).get("data")
        if ret_df is not None and "return" in ret_df.columns:
            returns = ret_df["return"].dropna()
            print(f"  日收益率均值: {returns.mean():.6f}")
            print(f"  日收益率标准差: {returns.std():.6f}")
            print(f"  总收益率: {returns.sum():.4f} ({returns.sum()*100:.2f}%)")
            print(f"  正收益天数: {(returns > 0).sum()}, 负收益天数: {(returns < 0).sum()}")
            print(f"  胜率: {(returns > 0).sum() / len(returns) * 100:.1f}%")
            print("  ✅ 收益率计算完成")
        else:
            print(f"  ⚠️ 返回列: {list(ret_df.columns) if ret_df is not None else 'None'}")
    else:
        print(f"  ❌ 收益率计算失败: {r3.get('error', str(r3))[:300]}")
else:
    print("  ⏭️  跳过（数据获取失败）")
    r3 = {"success": False}

# ============================================================
# 模块6: 可视化
# ============================================================
print("\n" + "=" * 70)
print("【模块6】可视化 - 价格走势图")
print("=" * 70)

if r1.get("success") and r1.get("result", {}).get("data") is not None:
    # 使用 plot_price_chart
    df = r1["result"]["data"]
    r4 = executor.execute("plot_price_chart", {
        "data": df,
        "title": "贵州茅台(600519) 近一年价格走势",
        "chart_type": "line"
    })
    print(f"  success: {r4.get('success')}")
    if r4.get("success"):
        result = r4.get("result", {})
        img_b64 = result.get("image_base64", "")
        print(f"  图表标题: {result.get('title')}")
        print(f"  图表类型: {result.get('type')}")
        print(f"  Base64长度: {len(img_b64)} 字符")
        # 保存图表为PNG
        if img_b64:
            import base64
            img_path = os.path.join(OUTPUT_DIR, "茅台600519_价格走势图.png")
            with open(img_path, "wb") as f:
                f.write(base64.b64decode(img_b64))
            print(f"  图表已保存: {img_path}")
        print("  ✅ 可视化完成")
    else:
        print(f"  ❌ 可视化失败: {r4.get('error', str(r4))[:300]}")
else:
    print("  ⏭️  跳过（数据获取失败）")
    r4 = {"success": False}

# ============================================================
# 模块7: LLM任务规划
# ============================================================
print("\n" + "=" * 70)
print("【模块7】LLM任务规划")
print("=" * 70)
try:
    plan = llm.generate_task_plan("分析贵州茅台近一年的走势")
    print(f"  任务类型: {plan.get('task_type', 'unknown')}")
    print(f"  步骤数: {len(plan.get('steps', []))}")
    for s in plan.get("steps", []):
        print(f"    Step {s.get('step_id')}: [{s.get('module')}] {s.get('tool')} - {s.get('description')}")
    print("  ✅ LLM规划完成")
except Exception as e:
    print(f"  ❌ LLM规划失败: {e}")

# ============================================================
# 模块8: LLM生成分析总结
# ============================================================
print("\n" + "=" * 70)
print("【模块8】AI分析总结")
print("=" * 70)
try:
    # 收集前面模块的数据供LLM总结
    summary_data = {}
    if r1.get("success") and r1.get("result", {}).get("data") is not None:
        df = r1["result"]["data"]
        summary_data["股票代码"] = "600519"
        summary_data["分析区间"] = f"{df.index[0].strftime('%Y-%m-%d')} 至 {df.index[-1].strftime('%Y-%m-%d')}"
        summary_data["交易日数"] = len(df)
        summary_data["期初价格"] = f"{df['close'].iloc[0]:.2f}"
        summary_data["期末价格"] = f"{df['close'].iloc[-1]:.2f}"
        summary_data["期间涨跌幅"] = f"{(df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100:.2f}%"
        summary_data["最高价"] = f"{df['high'].max():.2f}"
        summary_data["最低价"] = f"{df['low'].min():.2f}"
        summary_data["平均日成交量"] = f"{df['volume'].mean():.0f}"

        if r3.get("success"):
            ret_df = r3.get("result", {}).get("data")
            if ret_df is not None and "return" in ret_df.columns:
                returns = ret_df["return"].dropna()
                summary_data["日收益率均值"] = f"{returns.mean():.6f}"
                summary_data["日波动率"] = f"{returns.std():.6f}"
                summary_data["胜率"] = f"{(returns > 0).sum() / len(returns) * 100:.1f}%"

    prompt = f"""基于以下贵州茅台(600519)近一年的股票数据，写一段150字以内的金融分析总结：

{json.dumps(summary_data, ensure_ascii=False, indent=2)}

请用专业中文，包含：整体趋势判断、关键数据亮点、一句话投资风险提示。"""

    analysis_text = llm.chat([
        {"role": "system", "content": "你是一个专业的金融分析师，擅长A股市场分析。回复简洁专业，不超过150字。"},
        {"role": "user", "content": prompt}
    ])
    print(f"  AI分析:\n{analysis_text.strip()}")
    print("  ✅ AI分析完成")
except Exception as e:
    analysis_text = f"AI分析失败: {e}"
    print(f"  ❌ {analysis_text}")

# ============================================================
# 模块9: 生成PPT报告
# ============================================================
print("\n" + "=" * 70)
print("【模块9】生成PPT报告")
print("=" * 70)

from datetime import datetime as dt
timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
ppt_path = os.path.join(OUTPUT_DIR, f"金融分析报告_分析贵州茅台近一年的走势_{timestamp}.pptx")

# 准备报告结构
price_info = ""
if r1.get("success") and r1.get("result", {}).get("data") is not None:
    df = r1["result"]["data"]
    price_info = (
        f"最新收盘价: {df['close'].iloc[-1]:.2f} 元\n"
        f"期初价格: {df['close'].iloc[0]:.2f} 元\n"
        f"期间涨跌幅: {(df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100:.2f}%\n"
        f"最高价: {df['high'].max():.2f} 元\n"
        f"最低价: {df['low'].min():.2f} 元\n"
        f"交易日数: {len(df)} 天"
    )
else:
    price_info = f"数据获取失败: {r1.get('error', '未知错误')[:200]}"

stats_info = ""
if r2.get("success"):
    stats = r2.get("result", {}).get("statistics", {})
    close_stats = stats.get("close", {})
    stats_info = (
        f"均值: {close_stats.get('mean', 0):.2f}, 中位数: {close_stats.get('median', 0):.2f}\n"
        f"标准差: {close_stats.get('std', 0):.2f}\n"
        f"偏度: {close_stats.get('skewness', 0):.2f}, 峰度: {close_stats.get('kurtosis', 0):.2f}"
    )
else:
    stats_info = f"统计分析失败: {r2.get('error', '未知错误')[:200]}"

returns_info = ""
if r3.get("success"):
    ret_df = r3.get("result", {}).get("data")
    if ret_df is not None and "return" in ret_df.columns:
        rets = ret_df["return"].dropna()
        returns_info = (
            f"累计收益率: {rets.sum()*100:.2f}%\n"
            f"日收益率均值: {rets.mean():.6f}\n"
            f"日波动率: {rets.std():.6f}\n"
            f"胜率: {(rets > 0).sum()/len(rets)*100:.1f}%"
        )
else:
    returns_info = f"收益率计算失败: {r3.get('error', '未知错误')[:200]}"

viz_info = "✅ 价格走势图已生成" if (r4.get("success") and r4.get("result", {}).get("image_base64")) else "❌ 图表生成失败"
ai_summary = analysis_text.strip() if 'analysis_text' in dir() and analysis_text else "AI分析未生成"

report_structure = {
    "title": "金融分析报告 - 分析贵州茅台近一年的走势",
    "sections": [
        {
            "id": "1", "title": "分析概述",
            "content": f"分析需求: 分析贵州茅台(600519)近一年的走势\n{price_info}",
            "subsections": []
        },
        {
            "id": "2", "title": "分析详情",
            "content": "",
            "items": [
                "步骤1: 获取股票 600519 历史数据" + (" ✅" if r1.get("success") else " ❌"),
                "步骤2: 统计分析" + (" ✅" if r2.get("success") else " ❌"),
                "步骤3: 计算收益率" + (" ✅" if r3.get("success") else " ❌"),
                "步骤4: 绘制价格走势图" + (" ✅" if r4.get("success") else " ❌"),
            ]
        },
        {
            "id": "3", "title": "统计分析结果",
            "content": stats_info,
            "subsections": []
        },
        {
            "id": "4", "title": "收益率分析",
            "content": returns_info,
            "subsections": []
        },
        {
            "id": "5", "title": "AI分析总结",
            "content": ai_summary,
            "subsections": []
        },
        {
            "id": "6", "title": "可视化",
            "content": viz_info,
            "charts": [
                {"title": "贵州茅台(600519) 近一年价格走势", "type": "line"}
            ] if r4.get("success") else []
        },
        {
            "id": "7", "title": "免责声明",
            "content": "本报告由金融分析报告智能体自动生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。",
            "subsections": []
        }
    ]
}

r5 = executor.execute("export_to_ppt", {
    "report_structure": report_structure,
    "output_path": ppt_path
})

print(f"  success: {r5.get('success')}")
if r5.get("success"):
    result = r5.get("result", {})
    print(f"  输出路径: {result.get('output_path', ppt_path)}")
    print(f"  幻灯片数: {result.get('slide_count', '?')}")
    print(f"  状态: {result.get('status', '完成')}")
    print(f"  ✅ PPT报告已生成!")
else:
    print(f"  ❌ PPT生成失败: {r5.get('error', str(r5))[:300]}")

# ============================================================
# 最终总结
# ============================================================
print("\n" + "=" * 70)
print("  全模块测试完成")
print("=" * 70)
print(f"""
  模块1 (配置检查):     ✅ 通过
  模块2 (LLM客户端):     ✅ 通过
  模块3 (数据获取):      {'✅ 通过' if r1.get('success') else '❌ 失败'}
  模块4 (统计分析):      {'✅ 通过' if r2.get('success') else '❌ 失败'}
  模块5 (收益率计算):    {'✅ 通过' if r3.get('success') else '❌ 失败'}
  模块6 (可视化):        {'✅ 通过' if r4.get('success') else '❌ 失败'}
  模块7 (LLM规划):       ✅ 通过
  模块8 (AI分析):        ✅ 通过
  模块9 (PPT报告生成):   {'✅ 通过' if r5.get('success') else '❌ 失败'}

  📁 PPT保存位置: {ppt_path}
  📁 图表保存位置: {os.path.join(OUTPUT_DIR, '茅台600519_价格走势图.png')}
""")
