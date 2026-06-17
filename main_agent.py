#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金融分析报告生成智能体 - 主程序入口

整合了三大模块功能:
1. 数据清理模块
2. 代码解释器模块
3. 金融分析工具模块 (当前目录)

使用方式:
  1. 交互模式: python main_agent.py
  2. 单条命令: python main_agent.py -p "分析茅台股票近一年的走势"
  3. 文件分析: python main_agent.py -f "report.pdf"
  4. 策略回测: python main_agent.py --strategy "momentum" --symbols "000001.SZ,000002.SZ"
"""
import os
import sys
import argparse
from datetime import datetime

# 设置Windows终端UTF-8编码，解决中文乱码问题
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from financial_agent import FinancialReportAgent, InteractiveAgent, safe_json_serialize


def print_banner():
    """打印欢迎横幅"""
    print("""
+==================================================================+
|                                                                  |
|           Financial Stock Analysis Agent v1.0                    |
|                                                                  |
|   Integration: Data Cleaning + Code Interpreter + Finance Tools  |
|                                                                  |
+==================================================================+
    """)


def check_api_key():
    """检查API密钥配置"""
    from financial_agent.config import LLM_API_KEY

    if not LLM_API_KEY:
        print("[!] 警告: 未检测到 LLM API Key")
        print("   请按照以下步骤配置：")
        print("   1. 访问 https://platform.moonshot.cn/ 获取 API Key")
        print("   2. 在项目根目录创建 .env 文件")
        print("   3. 添加: KIMI_API_KEY=你的API密钥")
        print()
        return False
    return True


def single_command_mode(prompt: str, use_mock: bool = False):
    """单命令模式"""
    print_banner()

    if not use_mock and not check_api_key():
        print("提示: 使用 --mock 参数可以离线测试（无需API密钥）")
        print()

    try:
        # 初始化智能体
        agent = FinancialReportAgent(use_mock=use_mock)

        # 执行请求
        result = agent.run(prompt)

        # 打印结果
        print("\n" + "="*60)
        print("📊 执行结果总结")
        print("="*60)

        if result.success:
            print(f"✅ 状态: 成功")
            print(f"⏱️ 总耗时: {result.total_time:.2f}s")
            print(f"📋 执行步骤: {len(result.steps)}个")

            # 显示详细结果
            for step in result.steps:
                print(f"\n  Step {step.step_id}: [{step.module}] {step.description}")
                if step.result:
                    if hasattr(step.result, 'output'):
                        print(f"    输出: {step.result.output[:200] if step.result.output else '无'}")
                    else:
                        print(f"    结果: {safe_json_serialize(step.result)}")
        else:
            print(f"❌ 状态: 失败")
            print(f"❌ 错误: {result.error}")

        print("="*60)

        return result.success

    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def file_analysis_mode(file_path: str, analysis_prompt: str = None, use_mock: bool = False):
    """文件分析模式"""
    print_banner()

    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return False

    try:
        agent = FinancialReportAgent(use_mock=use_mock)
        result = agent.analyze_file(file_path, analysis_prompt)

        print("\n" + "="*60)
        if result.success:
            print(f"✅ 文件分析完成!")
            print(f"📁 文件: {file_path}")
            print(f"⏱️ 耗时: {result.total_time:.2f}s")
        else:
            print(f"❌ 分析失败: {result.error}")
        print("="*60)

        return result.success

    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def strategy_mode(
    strategy_name: str,
    symbols: str,
    start_date: str,
    end_date: str,
    use_mock: bool = False
):
    """策略回测模式"""
    print_banner()

    # 解析股票代码
    symbol_list = [s.strip() for s in symbols.split(',')]

    print(f"策略: {strategy_name}")
    print(f"股票: {symbol_list}")
    print(f"区间: {start_date} - {end_date}")
    print()

    try:
        agent = FinancialReportAgent(use_mock=use_mock)
        result = agent.generate_strategy_report(
            strategy_name=strategy_name,
            symbols=symbol_list,
            start_date=start_date,
            end_date=end_date
        )

        print("\n" + "="*60)
        if result.success:
            print(f"✅ 策略回测完成!")
            print(f"⏱️ 耗时: {result.total_time:.2f}s")
        else:
            print(f"❌ 回测失败: {result.error}")
        print("="*60)

        return result.success

    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def interactive_mode(use_mock: bool = False):
    """交互模式"""
    print_banner()

    if not use_mock and not check_api_key():
        print("提示: 使用 --mock 参数可以离线测试（无需API密钥）")
        print()

    try:
        agent = FinancialReportAgent(use_mock=use_mock)
        interactive = InteractiveAgent(agent)
        interactive.start()
    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


def demo_mode():
    """演示模式"""
    print_banner()
    print("[DEMO] 演示模式（使用模拟数据）\n")

    agent = FinancialReportAgent(use_mock=True)

    demo_tasks = [
        "计算1到100的和",
        "分析CSV文件中的销售数据",
        "生成股票收益率统计报告"
    ]

    for i, task in enumerate(demo_tasks, 1):
        print(f"\n{'='*60}")
        print(f"[Example {i}] {task}")
        print('='*60)

        result = agent.run(task)

        if result.success:
            print(f"[OK] 成功! 耗时: {result.total_time:.2f}s")
        else:
            print(f"[FAIL] 失败: {result.error}")

    print("\n" + "="*60)
    print("[DONE] 演示完成!")
    print("="*60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="金融分析报告生成智能体",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main_agent.py                          # 交互模式
  python main_agent.py -p "分析茅台股票"         # 单条命令
  python main_agent.py -f report.pdf            # 分析PDF文件
  python main_agent.py --demo                   # 演示模式
  python main_agent.py --mock -p "测试"          # 使用模拟LLM
        """
    )

    parser.add_argument(
        "-p", "--prompt",
        help="单条命令模式，直接执行指定的提示"
    )

    parser.add_argument(
        "-f", "--file",
        help="文件分析模式，分析指定的文件"
    )

    parser.add_argument(
        "--analysis-prompt",
        help="文件分析时的分析提示"
    )

    parser.add_argument(
        "--strategy",
        help="策略名称（用于策略回测）"
    )

    parser.add_argument(
        "--symbols",
        help="股票代码，逗号分隔（如: 000001.SZ,000002.SZ）"
    )

    parser.add_argument(
        "--start-date",
        default=(datetime.now().replace(year=datetime.now().year-1)).strftime("%Y%m%d"),
        help="回测开始日期 (YYYYMMDD)，默认一年前"
    )

    parser.add_argument(
        "--end-date",
        default=datetime.now().strftime("%Y%m%d"),
        help="回测结束日期 (YYYYMMDD)，默认今天"
    )

    parser.add_argument(
        "--mock",
        action="store_true",
        help="使用模拟LLM（无需API密钥）"
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="运行演示示例"
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="强制使用交互模式"
    )

    args = parser.parse_args()

    # 确定运行模式
    if args.demo:
        demo_mode()
    elif args.strategy and args.symbols:
        strategy_mode(
            args.strategy,
            args.symbols,
            args.start_date,
            args.end_date,
            use_mock=args.mock
        )
    elif args.file:
        file_analysis_mode(
            args.file,
            args.analysis_prompt,
            use_mock=args.mock
        )
    elif args.prompt:
        success = single_command_mode(args.prompt, use_mock=args.mock)
        sys.exit(0 if success else 1)
    else:
        interactive_mode(use_mock=args.mock)


if __name__ == "__main__":
    main()
