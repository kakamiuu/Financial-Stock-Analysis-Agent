"""
可视化工具模块

提供金融分析报告所需的图表生成工具，包括净值曲线、热力图、
板块动力图等各种可视化图表。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
from matplotlib import rcParams
from typing import Dict, List, Optional, Union, Tuple, Any
import io
import base64
import statsmodels.api as sm

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

from .tool_registry import Tool, ToolMetadata, create_param_schema


class VisualizationToolSet:
    """可视化工具集"""
    
    @staticmethod
    def register(registry):
        """注册所有可视化工具"""
        registry.register(VisualizationToolSet.plot_nav_curve())
        registry.register(VisualizationToolSet.plot_price_chart())
        registry.register(VisualizationToolSet.plot_correlation_heatmap())
        registry.register(VisualizationToolSet.plot_sector_momentum())
        registry.register(VisualizationToolSet.plot_return_distribution())
        registry.register(VisualizationToolSet.plot_cumulative_returns())
        registry.register(VisualizationToolSet.plot_drawdown())
        registry.register(VisualizationToolSet.plot_rolling_metrics())
        registry.register(VisualizationToolSet.plot_factor_exposure())
        registry.register(VisualizationToolSet.plot_backtest_results())
        registry.register(VisualizationToolSet.create_sector_power_graph())
        registry.register(VisualizationToolSet.generate_chart_summary())
        # ---- 新增图表类型 ----
        registry.register(VisualizationToolSet.plot_macd())
        registry.register(VisualizationToolSet.plot_rsi())
        registry.register(VisualizationToolSet.plot_bollinger())
        registry.register(VisualizationToolSet.plot_kdj())
        registry.register(VisualizationToolSet.plot_ma_cross())
        registry.register(VisualizationToolSet.plot_pie_chart())
        registry.register(VisualizationToolSet.plot_stacked_area())
        registry.register(VisualizationToolSet.plot_radar())
        registry.register(VisualizationToolSet.plot_volume())
        registry.register(VisualizationToolSet.plot_money_flow())
        registry.register(VisualizationToolSet.plot_trading_signals())
        registry.register(VisualizationToolSet.plot_box())
        registry.register(VisualizationToolSet.plot_waterfall())
        registry.register(VisualizationToolSet.plot_scatter_matrix())
    
    @staticmethod
    def _fig_to_base64(fig) -> str:
        """将matplotlib图形转换为base64编码"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)
        return img_base64
    
    @staticmethod
    def plot_nav_curve() -> Tool:
        """绘制净值曲线"""
        def func(nav_data: Dict[str, pd.Series], title: str = "净值曲线",
                figsize: Tuple[int, int] = (12, 6),
                benchmark: Optional[str] = None) -> Dict:
            """
            绘制多资产净值曲线图
            
            Args:
                nav_data: 净值数据字典，{名称: 净值序列}
                title: 图表标题
                figsize: 图表尺寸
                benchmark: 基准名称
            
            Returns:
                图表base64编码
            """
            try:
                fig, ax = plt.subplots(figsize=figsize)
                
                for name, nav in nav_data.items():
                    if name == benchmark:
                        ax.plot(nav.index, nav, label=name, linewidth=2, linestyle='--', alpha=0.7)
                    else:
                        ax.plot(nav.index, nav, label=name, linewidth=2)
                
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_xlabel('日期', fontsize=12)
                ax.set_ylabel('净值', fontsize=12)
                ax.legend(loc='upper left')
                ax.grid(True, alpha=0.3)
                
                # 添加起始和结束净值标注
                for name, nav in nav_data.items():
                    start_nav = nav.iloc[0]
                    end_nav = nav.iloc[-1]
                    ax.annotate(f'{end_nav:.2f}', 
                              xy=(nav.index[-1], end_nav),
                              xytext=(5, 0), textcoords='offset points',
                              fontsize=9)
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "nav_curve"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_nav_curve",
            description="绘制多资产净值曲线图",
            category="visualization",
            parameters={
                "nav_data": create_param_schema("object", "净值数据字典 {名称: 净值序列}", True),
                "title": create_param_schema("string", "图表标题", False, "净值曲线"),
                "figsize": create_param_schema("array", "图表尺寸 [宽, 高]", False, [12, 6]),
                "benchmark": create_param_schema("string", "基准名称", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_price_chart() -> Tool:
        """绘制个股价格走势图（K线或收盘价折线）"""
        def func(data: Any, title: str = "价格走势图",
                chart_type: str = "line") -> Dict:
            """
            绘制个股价格走势图，自动检测DataFrame或dict格式。

            Args:
                data: 价格数据（DataFrame需包含close列，或dict中包含data键的DataFrame）
                title: 图表标题
                chart_type: 图表类型，"line"-收盘价折线，"candle"-K线图（需open/high/low/close列）

            Returns:
                图表base64编码
            """
            try:
                import pandas as pd

                # 解析输入数据
                df = data
                if isinstance(data, dict):
                    # 尝试从dict中提取DataFrame
                    if "data" in data:
                        df = data["data"]
                    elif "close" in data:
                        df = pd.DataFrame(data)
                    else:
                        # 尝试将整个dict转DataFrame
                        df = pd.DataFrame(data)

                if isinstance(df, pd.Series):
                    df = df.to_frame("close")

                if not isinstance(df, pd.DataFrame):
                    return {"error": f"无法识别的数据格式: {type(data)}"}

                if df.empty:
                    return {"error": "数据为空"}

                # 确保有日期索引或日期列
                if not isinstance(df.index, pd.DatetimeIndex):
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"])
                        df = df.set_index("date")
                    elif "日期" in df.columns:
                        df["日期"] = pd.to_datetime(df["日期"])
                        df = df.set_index("日期")

                fig, ax = plt.subplots(figsize=(12, 6))

                if chart_type == "candle" and all(c in df.columns for c in ["open", "high", "low", "close"]):
                    # 简化K线图（用条形图表示涨跌）
                    up = df[df["close"] >= df["open"]]
                    down = df[df["close"] < df["open"]]
                    width = max(0.5, (df.index[1] - df.index[0]).days * 0.6) if len(df) > 1 else 0.5

                    ax.bar(up.index, up["close"] - up["open"], width, bottom=up["open"], color="#FF4444", alpha=0.8)
                    ax.bar(down.index, down["close"] - down["open"], width, bottom=down["open"], color="#00AA00", alpha=0.8)
                    ax.plot(up.index, up["close"], "r.", markersize=2, alpha=0.5)
                    ax.plot(down.index, down["close"], "g.", markersize=2, alpha=0.5)
                else:
                    # 收盘价折线图
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    ax.plot(df.index, df[close_col], color="#003D6B", linewidth=1.5, label=title)
                    ax.fill_between(df.index, df[close_col].min(), df[close_col], alpha=0.15, color="#003D6B")
                    ax.legend(loc="upper left")

                ax.set_title(title, fontsize=14, fontweight="bold")
                ax.set_xlabel("日期", fontsize=12)
                ax.set_ylabel("价格", fontsize=12)
                ax.grid(True, alpha=0.3)
                fig.autofmt_xdate()

                img_base64 = VisualizationToolSet._fig_to_base64(fig)

                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "price_chart"
                }
            except Exception as e:
                import traceback
                return {"error": str(e), "traceback": traceback.format_exc()}

        metadata = ToolMetadata(
            name="plot_price_chart",
            description="绘制个股价格走势图，支持折线图和K线图",
            category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据DataFrame或包含'data'键的字典", True),
                "title": create_param_schema("string", "图表标题", False, "价格走势图"),
                "chart_type": create_param_schema("string", "图表类型", False, "line", ["line", "candle"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)

    @staticmethod
    def plot_correlation_heatmap() -> Tool:
        """绘制相关性热力图"""
        def func(corr_matrix: pd.DataFrame, title: str = "相关性矩阵",
                figsize: Tuple[int, int] = (10, 8),
                cmap: str = "RdYlBu_r") -> Dict:
            """
            绘制相关性热力图
            
            Args:
                corr_matrix: 相关系数矩阵
                title: 图表标题
                figsize: 图表尺寸
                cmap: 颜色映射
            
            Returns:
                图表base64编码
            """
            try:
                fig, ax = plt.subplots(figsize=figsize)
                
                im = ax.imshow(corr_matrix, cmap=cmap, aspect='auto', vmin=-1, vmax=1)
                
                # 设置坐标轴
                ax.set_xticks(np.arange(len(corr_matrix.columns)))
                ax.set_yticks(np.arange(len(corr_matrix.index)))
                ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
                ax.set_yticklabels(corr_matrix.index)
                
                # 在每个格子上显示数值
                for i in range(len(corr_matrix.index)):
                    for j in range(len(corr_matrix.columns)):
                        text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                     ha="center", va="center", color="black", fontsize=9)
                
                ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
                plt.colorbar(im, ax=ax)
                plt.tight_layout()
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "correlation_heatmap"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_correlation_heatmap",
            description="绘制相关性热力图",
            category="visualization",
            parameters={
                "corr_matrix": create_param_schema("object", "相关系数矩阵DataFrame", True),
                "title": create_param_schema("string", "图表标题", False, "相关性矩阵"),
                "figsize": create_param_schema("array", "图表尺寸", False, [10, 8]),
                "cmap": create_param_schema("string", "颜色映射", False, "RdYlBu_r")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_sector_momentum() -> Tool:
        """绘制板块动力图"""
        def func(regression_coef: pd.DataFrame, sectors: List[str],
                title: str = "板块动力图", figsize: Tuple[int, int] = (10, 10)) -> Dict:
            """
            绘制板块动力图（有向图）
            基于回归系数可视化板块间的传导关系
            
            Args:
                regression_coef: 回归系数矩阵，行为因变量，列为自变量
                sectors: 板块名称列表
                title: 图表标题
                figsize: 图表尺寸
            
            Returns:
                图表base64编码
            """
            try:
                import networkx as nx
                
                fig, ax = plt.subplots(figsize=figsize)
                
                # 创建有向图
                G = nx.DiGraph()
                G.add_nodes_from(sectors)
                
                # 添加边（显著的回归系数）
                for i, target in enumerate(sectors):
                    for j, source in enumerate(sectors):
                        if i != j:
                            coef = regression_coef.iloc[i, j] if target in regression_coef.index and source in regression_coef.columns else 0
                            if abs(coef) > 0.1:  # 显著性阈值
                                G.add_edge(source, target, weight=abs(coef), 
                                          sign='positive' if coef > 0 else 'negative')
                
                # 布局
                pos = nx.spring_layout(G, k=3, seed=42)
                
                # 绘制节点
                nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                                      node_size=3000, ax=ax)
                nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
                
                # 绘制边
                for (u, v, d) in G.edges(data=True):
                    color = 'red' if d['sign'] == 'positive' else 'green'
                    style = 'solid' if d['sign'] == 'positive' else 'dashed'
                    nx.draw_networkx_edges(G, pos, [(u, v)], 
                                          edge_color=color, 
                                          style=style,
                                          width=d['weight']*2,
                                          arrows=True,
                                          arrowsize=20,
                                          ax=ax)
                
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.axis('off')
                
                # 添加图例
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], color='red', lw=2, label='正向影响'),
                    Line2D([0], [0], color='green', lw=2, linestyle='--', label='负向影响')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "sector_momentum"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_sector_momentum",
            description="绘制板块动力图，展示板块间的传导关系",
            category="visualization",
            parameters={
                "regression_coef": create_param_schema("object", "回归系数矩阵", True),
                "sectors": create_param_schema("array", "板块名称列表", True),
                "title": create_param_schema("string", "图表标题", False, "板块动力图"),
                "figsize": create_param_schema("array", "图表尺寸", False, [10, 10])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_return_distribution() -> Tool:
        """绘制收益率分布图"""
        def func(returns: pd.Series = None, data: pd.Series = None,
                title: str = "收益率分布",
                figsize: Tuple[int, int] = (10, 6),
                bins: int = 50) -> Dict:
            """
            绘制收益率分布直方图及核密度估计

            Args:
                returns: 收益率序列（也接受 data 别名）
                title: 图表标题
                figsize: 图表尺寸
                bins: 直方图柱子数量

            Returns:
                图表base64编码
            """
            try:
                # 兼容 LLM 规划器可能传入的 data 参数名
                if returns is None and data is not None:
                    returns = data
                # 防御：若传入DataFrame则提取单列
                if isinstance(returns, pd.DataFrame):
                    if 'return' in returns.columns:
                        returns = returns['return']
                    else:
                        returns = returns.iloc[:, 0]
                returns = pd.Series(returns).dropna()

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

                # 直方图
                ax1.hist(returns, bins=bins, density=True, alpha=0.7, color='steelblue')
                ax1.axvline(returns.mean(), color='red', linestyle='--', label=f'均值: {returns.mean():.4f}')
                ax1.axvline(returns.median(), color='green', linestyle='--', label=f'中位数: {returns.median():.4f}')
                ax1.set_xlabel('收益率')
                ax1.set_ylabel('频率')
                ax1.set_title('收益率分布直方图')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Q-Q图
                from scipy import stats
                stats.probplot(returns, dist="norm", plot=ax2)
                ax2.set_title('Q-Q图 (正态性检验)')
                ax2.grid(True, alpha=0.3)
                
                plt.suptitle(title, fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "return_distribution"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_return_distribution",
            description="绘制收益率分布直方图及正态性检验",
            category="visualization",
            parameters={
                "returns": create_param_schema("object", "收益率序列", True),
                "title": create_param_schema("string", "图表标题", False, "收益率分布"),
                "figsize": create_param_schema("array", "图表尺寸", False, [10, 6]),
                "bins": create_param_schema("integer", "直方图柱子数量", False, 50)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_cumulative_returns() -> Tool:
        """绘制累计收益率对比图"""
        def func(returns_dict: Dict[str, pd.Series], 
                title: str = "累计收益率对比",
                figsize: Tuple[int, int] = (12, 6)) -> Dict:
            """
            绘制多策略累计收益率对比图
            
            Args:
                returns_dict: 收益率字典 {策略名: 收益率序列}
                title: 图表标题
                figsize: 图表尺寸
            
            Returns:
                图表base64编码
            """
            try:
                fig, ax = plt.subplots(figsize=figsize)
                
                for name, returns in returns_dict.items():
                    cumulative = (1 + returns).cumprod()
                    ax.plot(cumulative.index, cumulative, label=name, linewidth=2)
                
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_xlabel('日期', fontsize=12)
                ax.set_ylabel('累计收益率', fontsize=12)
                ax.legend(loc='upper left')
                ax.grid(True, alpha=0.3)
                
                # 格式化y轴为百分比
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y-1)))
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "cumulative_returns"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_cumulative_returns",
            description="绘制多策略累计收益率对比图",
            category="visualization",
            parameters={
                "returns_dict": create_param_schema("object", "收益率字典 {策略名: 收益率序列}", True),
                "title": create_param_schema("string", "图表标题", False, "累计收益率对比"),
                "figsize": create_param_schema("array", "图表尺寸", False, [12, 6])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_drawdown() -> Tool:
        """绘制回撤图"""
        def func(nav: pd.Series, title: str = "回撤分析",
                figsize: Tuple[int, int] = (12, 6)) -> Dict:
            """
            绘制回撤曲线
            
            Args:
                nav: 净值序列
                title: 图表标题
                figsize: 图表尺寸
            
            Returns:
                图表base64编码
            """
            try:
                if isinstance(nav, pd.DataFrame):
                    nav = nav.iloc[:, 0]  # 取第一列
                nav = pd.Series(nav).dropna()

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                              gridspec_kw={'height_ratios': [3, 1]})

                # 净值曲线
                ax1.plot(nav.index, nav, linewidth=2, color='steelblue')
                ax1.set_ylabel('净值', fontsize=12)
                ax1.set_title(title, fontsize=14, fontweight='bold')
                ax1.grid(True, alpha=0.3)

                # 计算回撤
                rolling_max = nav.expanding().max()
                drawdown = (nav - rolling_max) / rolling_max
                
                # 回撤曲线
                ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
                ax2.plot(drawdown.index, drawdown, color='red', linewidth=1)
                ax2.set_ylabel('回撤', fontsize=12)
                ax2.set_xlabel('日期', fontsize=12)
                ax2.grid(True, alpha=0.3)
                
                # 标注最大回撤
                max_dd = drawdown.min()
                max_dd_date = drawdown.idxmin()
                ax2.annotate(f'最大回撤: {max_dd:.2%}',
                           xy=(max_dd_date, max_dd),
                           xytext=(10, -20), textcoords='offset points',
                           arrowprops=dict(arrowstyle='->', color='red'))
                
                plt.tight_layout()
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "max_drawdown": float(max_dd),
                    "max_drawdown_date": str(max_dd_date),
                    "type": "drawdown"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_drawdown",
            description="绘制回撤曲线分析图",
            category="visualization",
            parameters={
                "nav": create_param_schema("object", "净值序列", True),
                "title": create_param_schema("string", "图表标题", False, "回撤分析"),
                "figsize": create_param_schema("array", "图表尺寸", False, [12, 6])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_rolling_metrics() -> Tool:
        """绘制滚动指标图"""
        def func(returns: pd.Series = None, data: pd.Series = None,
                window: int = 63,
                metrics: List[str] = ["mean", "volatility", "sharpe"],
                title: str = "滚动指标分析",
                figsize: Tuple[int, int] = (14, 8)) -> Dict:
            """
            绘制滚动窗口指标图

            Args:
                returns: 收益率序列（也接受 data 别名）
                window: 滚动窗口大小（默认63个交易日≈3个月）
                metrics: 要计算的指标列表
                title: 图表标题
                figsize: 图表尺寸

            Returns:
                图表base64编码
            """
            try:
                # 兼容 LLM 规划器可能传入的 data 参数名
                if returns is None and data is not None:
                    returns = data
                if isinstance(returns, pd.DataFrame):
                    returns = returns.iloc[:, 0]  # 取第一列作为收益率序列
                returns = pd.Series(returns).dropna()
                n_valid = len(returns)
                if n_valid < 5:
                    return {"error": f"有效收益率数据仅{n_valid}天，不足以绘制滚动指标（至少需要5天）", "title": title, "type": "rolling_metrics", "image_base64": ""}

                # 数据不足时自动缩小窗口，确保至少能计算出一个有效值
                if n_valid < window:
                    original_window = window
                    window = max(5, n_valid // 3)
                    print(f"[INFO] 滚动窗口从 {original_window} 自动调整为 {window}（有效数据仅 {n_valid} 天）")

                n_metrics = len(metrics)
                fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, sharex=True)
                
                if n_metrics == 1:
                    axes = [axes]
                
                for i, metric in enumerate(metrics):
                    ax = axes[i]
                    
                    if metric == "mean":
                        rolling = returns.rolling(window=window).mean() * 252
                        ax.plot(rolling.index, rolling, color='blue')
                        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
                        ax.set_ylabel('年化收益率')
                        
                    elif metric == "volatility":
                        rolling = returns.rolling(window=window).std() * np.sqrt(252)
                        ax.plot(rolling.index, rolling, color='orange')
                        ax.set_ylabel('年化波动率')
                        
                    elif metric == "sharpe":
                        mean = returns.rolling(window=window).mean() * 252
                        vol = returns.rolling(window=window).std() * np.sqrt(252)
                        rolling = mean / vol
                        ax.plot(rolling.index, rolling, color='green')
                        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
                        ax.set_ylabel('夏普比率')
                        
                    elif metric == "max_drawdown":
                        cumulative = (1 + returns).cumprod()
                        rolling_max = cumulative.rolling(window=window, min_periods=1).max()
                        rolling = (cumulative - rolling_max) / rolling_max
                        ax.fill_between(rolling.index, rolling, 0, alpha=0.3, color='red')
                        ax.plot(rolling.index, rolling, color='red')
                        ax.set_ylabel('滚动回撤')
                    
                    ax.set_title(f'{metric.capitalize()} (窗口={window})')
                    ax.grid(True, alpha=0.3)
                
                axes[-1].set_xlabel('日期')
                plt.suptitle(title, fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                img_base64 = VisualizationToolSet._fig_to_base64(fig)
                
                return {
                    "image_base64": img_base64,
                    "title": title,
                    "window": window,
                    "type": "rolling_metrics"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_rolling_metrics",
            description="绘制滚动窗口指标图（收益率、波动率、夏普比率等）",
            category="visualization",
            parameters={
                "returns": create_param_schema("object", "收益率序列", True),
                "window": create_param_schema("integer", "滚动窗口大小", False, 63),
                "metrics": create_param_schema("array", "指标列表", False, ["mean", "volatility", "sharpe"]),
                "title": create_param_schema("string", "图表标题", False, "滚动指标分析"),
                "figsize": create_param_schema("array", "图表尺寸", False, [14, 8])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_factor_exposure() -> Tool:
        """绘制因子暴露图"""
        def func(factor_loadings: pd.DataFrame, 
                title: str = "因子暴露分析",
                figsize: Tuple[int, int] = (10, 6)) -> Dict:
            """
            绘制多因子暴露柱状图
            
            Args:
                factor_loadings: 因子载荷DataFrame，行是资产，列是因子
                title: 图表标题
                figsize: 图表尺寸
            
            Returns:
                图表base64编码
            """
            try:
                # 类型校验：必须为 DataFrame，LLM 可能传入标量或非 DataFrame 对象
                if not isinstance(factor_loadings, pd.DataFrame):
                    if isinstance(factor_loadings, pd.Series):
                        factor_loadings = factor_loadings.to_frame()
                    elif isinstance(factor_loadings, (list, tuple)):
                        factor_loadings = pd.DataFrame(factor_loadings)
                    else:
                        return {"error": f"factor_loadings 期望 DataFrame 类型，实际收到 {type(factor_loadings).__name__}，内容: {str(factor_loadings)[:200]}"}

                if factor_loadings.empty:
                    return {"error": "factor_loadings 为空，无法绘制因子暴露图"}

                fig, ax = plt.subplots(figsize=figsize)

                factor_loadings.plot(kind='bar', ax=ax, width=0.8)
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_xlabel('资产', fontsize=12)
                ax.set_ylabel('因子暴露', fontsize=12)
                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                ax.legend(title='因子', loc='upper right')
                ax.grid(True, alpha=0.3, axis='y')

                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()

                img_base64 = VisualizationToolSet._fig_to_base64(fig)

                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "factor_exposure"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_factor_exposure",
            description="绘制多因子暴露柱状图",
            category="visualization",
            parameters={
                "factor_loadings": create_param_schema("object", "因子载荷DataFrame", True),
                "title": create_param_schema("string", "图表标题", False, "因子暴露分析"),
                "figsize": create_param_schema("array", "图表尺寸", False, [10, 6])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def plot_backtest_results() -> Tool:
        """绘制回测结果综合图"""
        def func(backtest_result: Dict, title: str = "回测结果分析",
                figsize: Tuple[int, int] = (16, 12)) -> Dict:
            """
            绘制综合回测结果图（净值、回撤、月度收益等）
            
            Args:
                backtest_result: 回测结果字典，包含nav, returns, monthly_returns等
                title: 图表标题
                figsize: 图表尺寸
            
            Returns:
                图表base64编码
            """
            try:
                # 兼容嵌套回测结果（如 sector_rotation_strategy 返回的 layered_backtest / long_short_backtest）
                if isinstance(backtest_result, dict):
                    if 'nav' not in backtest_result and 'layered_backtest' in backtest_result:
                        inner = backtest_result['layered_backtest']
                        if isinstance(inner, dict):
                            backtest_result = inner
                    elif 'nav' not in backtest_result and 'long_short_backtest' in backtest_result:
                        inner = backtest_result['long_short_backtest']
                        if isinstance(inner, dict):
                            backtest_result = inner

                # 提取并校验 nav
                nav = backtest_result.get('nav') if isinstance(backtest_result, dict) else None
                if isinstance(nav, pd.DataFrame):
                    nav = nav.iloc[:, 0]
                nav = pd.Series(nav) if nav is not None else pd.Series(dtype=float)
                nav = nav.dropna()
                if nav.empty:
                    return {"error": "回测结果中 nav 为空，无法绘制净值曲线"}
                nav = pd.to_numeric(nav, errors='coerce').dropna()
                if nav.empty:
                    return {"error": "回测结果中 nav 无法转为数值，请检查数据格式"}

                # 提取 returns（优先用已有字段，否则从 nav 推算）
                returns = backtest_result.get('returns') if isinstance(backtest_result, dict) else None
                if returns is None or (hasattr(returns, 'empty') and returns.empty):
                    returns = nav.pct_change().dropna()

                fig = plt.figure(figsize=figsize)
                gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])

                # 1. 净值曲线
                ax1 = fig.add_subplot(gs[0, :])
                benchmark_nav = backtest_result.get('benchmark_nav') if isinstance(backtest_result, dict) else None
                if isinstance(benchmark_nav, pd.DataFrame):
                    benchmark_nav = benchmark_nav.iloc[:, 0]

                ax1.plot(nav.index, nav.values, label='策略', linewidth=2)
                if benchmark_nav is not None:
                    ax1.plot(benchmark_nav.index, benchmark_nav, label='基准',
                           linewidth=2, linestyle='--', alpha=0.7)
                ax1.set_title('净值曲线', fontsize=12, fontweight='bold')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # 2. 回撤
                ax2 = fig.add_subplot(gs[1, 0])
                rolling_max = nav.expanding().max()
                drawdown = (nav.values - rolling_max.values) / rolling_max.values
                ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
                ax2.plot(range(len(drawdown)), drawdown, color='red', linewidth=1)
                ax2.set_title('回撤', fontsize=12, fontweight='bold')
                ax2.grid(True, alpha=0.3)

                # 3. 月度收益热力图
                ax3 = fig.add_subplot(gs[1, 1])
                monthly = returns.resample('M').apply(lambda x: (1+x).prod()-1)
                monthly_df = monthly.to_frame('returns')
                monthly_df['year'] = monthly_df.index.year
                monthly_df['month'] = monthly_df.index.month
                pivot = monthly_df.pivot(index='year', columns='month', values='returns')
                pivot.columns = ['1月', '2月', '3月', '4月', '5月', '6月',
                               '7月', '8月', '9月', '10月', '11月', '12月']

                im = ax3.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=-0.3, vmax=0.3)
                ax3.set_xticks(range(len(pivot.columns)))
                ax3.set_yticks(range(len(pivot.index)))
                ax3.set_xticklabels(pivot.columns)
                ax3.set_yticklabels(pivot.index)
                ax3.set_title('月度收益率热力图', fontsize=12, fontweight='bold')

                # 4. 年度收益柱状图
                ax4 = fig.add_subplot(gs[2, :])
                annual = returns.resample('Y').apply(lambda x: (1+x).prod()-1)
                colors = ['green' if x > 0 else 'red' for x in annual]
                ax4.bar(range(len(annual)), annual, color=colors, alpha=0.7)
                ax4.set_xticks(range(len(annual)))
                ax4.set_xticklabels([str(d.year) for d in annual.index], rotation=45)
                ax4.set_title('年度收益率', fontsize=12, fontweight='bold')
                ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                ax4.grid(True, alpha=0.3, axis='y')

                plt.suptitle(title, fontsize=14, fontweight='bold')
                plt.tight_layout()

                img_base64 = VisualizationToolSet._fig_to_base64(fig)

                return {
                    "image_base64": img_base64,
                    "title": title,
                    "type": "backtest_results"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="plot_backtest_results",
            description="绘制综合回测结果图",
            category="visualization",
            parameters={
                "backtest_result": create_param_schema("object", "回测结果字典", True),
                "title": create_param_schema("string", "图表标题", False, "回测结果分析"),
                "figsize": create_param_schema("array", "图表尺寸", False, [16, 12])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def create_sector_power_graph() -> Tool:
        """创建板块动力关系图"""
        def func(sector_returns: pd.DataFrame, lag: int = 1,
                significance_level: float = 0.05,
                title: str = "板块动力图") -> Dict:
            """
            创建板块动力图（基于时间序列回归分析）
            
            Args:
                sector_returns: 板块收益率DataFrame
                lag: 滞后阶数
                significance_level: 显著性水平
                title: 图表标题
            
            Returns:
                板块动力图和回归系数
            """
            try:
                sectors = sector_returns.columns.tolist()
                n_sectors = len(sectors)
                
                # 构建回归系数矩阵
                coef_matrix = pd.DataFrame(np.zeros((n_sectors, n_sectors)),
                                         columns=sectors, index=sectors)
                pvalue_matrix = pd.DataFrame(np.ones((n_sectors, n_sectors)),
                                           columns=sectors, index=sectors)
                
                for i, target in enumerate(sectors):
                    y = sector_returns[target].iloc[lag:]
                    X = sector_returns.iloc[:-lag]
                    X = sm.add_constant(X)
                    
                    model = sm.OLS(y, X).fit()
                    
                    for j, source in enumerate(sectors):
                        if source in model.params.index:
                            coef_matrix.loc[target, source] = model.params[source]
                            pvalue_matrix.loc[target, source] = model.pvalues[source]
                
                # 标记显著性
                significant_coef = coef_matrix.copy()
                significant_coef[pvalue_matrix > significance_level] = 0
                
                # 绘制动力图
                viz_result = VisualizationToolSet.plot_sector_momentum().func(
                    significant_coef, sectors, title
                )
                
                return {
                    "coef_matrix": coef_matrix,
                    "pvalue_matrix": pvalue_matrix,
                    "significant_coef": significant_coef,
                    "visualization": viz_result,
                    "interpretation": "红色实线表示显著正相关，绿色虚线表示显著负相关"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="create_sector_power_graph",
            description="创建板块动力图，展示板块间收益率的传导关系",
            category="visualization",
            parameters={
                "sector_returns": create_param_schema("object", "板块收益率DataFrame", True),
                "lag": create_param_schema("integer", "滞后阶数", False, 1),
                "significance_level": create_param_schema("number", "显著性水平", False, 0.05),
                "title": create_param_schema("string", "图表标题", False, "板块动力图")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def generate_chart_summary() -> Tool:
        """生成图表摘要"""
        def func(charts: List[Dict], title: str = "图表汇总") -> Dict:
            """
            将多个图表组合成一个HTML报告
            
            Args:
                charts: 图表列表，每个包含image_base64和title
                title: 总标题
            
            Returns:
                HTML报告
            """
            try:
                html_parts = [
                    f"<!DOCTYPE html><html><head>",
                    f"<title>{title}</title>",
                    "<style>",
                    "body { font-family: Arial, sans-serif; margin: 20px; }",
                    ".chart-container { margin: 30px 0; text-align: center; }",
                    ".chart-title { font-size: 16px; font-weight: bold; margin: 10px 0; }",
                    "img { max-width: 100%; height: auto; border: 1px solid #ddd; }",
                    "</style></head><body>",
                    f"<h1>{title}</h1>"
                ]
                
                for chart in charts:
                    img_data = chart.get("image_base64", "")
                    chart_title = chart.get("title", "图表")
                    html_parts.append(f"""
                    <div class="chart-container">
                        <div class="chart-title">{chart_title}</div>
                        <img src="data:image/png;base64,{img_data}" alt="{chart_title}">
                    </div>
                    """)
                
                html_parts.append("</body></html>")
                html = "\n".join(html_parts)
                
                return {
                    "html": html,
                    "chart_count": len(charts),
                    "title": title
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="generate_chart_summary",
            description="将多个图表组合成HTML报告",
            category="visualization",
            parameters={
                "charts": create_param_schema("array", "图表列表", True),
                "title": create_param_schema("string", "总标题", False, "图表汇总")
            },
            return_type="dict"
        )
        return Tool(func, metadata)

    # ============================================================
    # 新增图表类型
    # ============================================================

    @staticmethod
    def plot_macd() -> Tool:
        """绘制MACD指标图"""
        def func(data, fast: int = 12, slow: int = 26, signal: int = 9,
                 title: str = "MACD指标", figsize=(14, 8)) -> Dict:
            try:
                df = data
                if isinstance(data, dict):
                    df = data.get("data", data.get("close"))
                if isinstance(df, pd.Series):
                    close = df
                elif isinstance(df, pd.DataFrame):
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    close = df[close_col]
                else:
                    return {"error": f"无法解析数据格式: {type(data)}"}

                close = pd.Series(close).dropna()
                ema_fast = close.ewm(span=fast, adjust=False).mean()
                ema_slow = close.ewm(span=slow, adjust=False).mean()
                dif = ema_fast - ema_slow
                dea = dif.ewm(span=signal, adjust=False).mean()
                macd_bar = 2 * (dif - dea)

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                               gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
                ax1.plot(close.index, close, color='#003D6B', linewidth=1, label='收盘价')
                ax1.set_ylabel('价格', fontsize=12)
                ax1.legend(loc='upper left')
                ax1.grid(True, alpha=0.3)

                colors = ['#FF4444' if v >= 0 else '#00AA00' for v in macd_bar]
                ax2.bar(macd_bar.index, macd_bar, color=colors, width=0.8, alpha=0.7, label='MACD柱')
                ax2.plot(dif.index, dif, color='#003D6B', linewidth=1.2, label=f'DIF({fast},{slow})')
                ax2.plot(dea.index, dea, color='#FF8800', linewidth=1.2, label=f'DEA({signal})')
                ax2.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
                ax2.set_ylabel('MACD', fontsize=12)
                ax2.legend(loc='upper left')
                ax2.grid(True, alpha=0.3)

                fig.suptitle(title, fontsize=14, fontweight='bold')
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "macd"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_macd", description="绘制MACD指标图（DIF/DEA/柱状图）", category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据DataFrame或Series", True),
                "fast": create_param_schema("integer", "快线周期", False, 12),
                "slow": create_param_schema("integer", "慢线周期", False, 26),
                "signal": create_param_schema("integer", "信号线周期", False, 9),
                "title": create_param_schema("string", "图表标题", False, "MACD指标")
            }, return_type="dict"))

    @staticmethod
    def plot_rsi() -> Tool:
        """绘制RSI相对强弱指标图"""
        def func(data, period: int = 14, title: str = "RSI相对强弱指标",
                 overbought: float = 70, oversold: float = 30, figsize=(14, 8)) -> Dict:
            try:
                df = data
                if isinstance(data, dict):
                    df = data.get("data", data.get("close"))
                if isinstance(df, pd.Series):
                    close = df
                elif isinstance(df, pd.DataFrame):
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    close = df[close_col]
                else:
                    return {"error": f"无法解析数据格式: {type(data)}"}

                close = pd.Series(close).dropna()
                delta = close.diff()
                gain = delta.where(delta > 0, 0.0)
                loss = (-delta).where(delta < 0, 0.0)
                avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
                avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                               gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
                ax1.plot(close.index, close, color='#003D6B', linewidth=1, label='收盘价')
                ax1.set_ylabel('价格', fontsize=12)
                ax1.legend(loc='upper left')
                ax1.grid(True, alpha=0.3)

                ax2.plot(rsi.index, rsi, color='#6A3D9A', linewidth=1.5, label=f'RSI({period})')
                ax2.axhline(y=overbought, color='red', linestyle='--', alpha=0.6, label=f'超买线({overbought})')
                ax2.axhline(y=oversold, color='green', linestyle='--', alpha=0.6, label=f'超卖线({oversold})')
                ax2.axhline(y=50, color='gray', linestyle='-', alpha=0.3)
                ax2.fill_between(rsi.index, oversold, overbought, alpha=0.05, color='blue')
                ax2.set_ylim(0, 100)
                ax2.set_ylabel('RSI', fontsize=12)
                ax2.legend(loc='upper left')
                ax2.grid(True, alpha=0.3)

                fig.suptitle(title, fontsize=14, fontweight='bold')
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "rsi"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_rsi", description="绘制RSI相对强弱指标图", category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据", True),
                "period": create_param_schema("integer", "RSI周期", False, 14),
                "title": create_param_schema("string", "图表标题", False, "RSI相对强弱指标"),
                "overbought": create_param_schema("number", "超买阈值", False, 70),
                "oversold": create_param_schema("number", "超卖阈值", False, 30)
            }, return_type="dict"))

    @staticmethod
    def plot_bollinger() -> Tool:
        """绘制布林带图"""
        def func(data, period: int = 20, std_dev: float = 2.0,
                 title: str = "布林带", figsize=(14, 6)) -> Dict:
            try:
                df = data
                if isinstance(data, dict):
                    df = data.get("data", data.get("close"))
                if isinstance(df, pd.Series):
                    close = df
                elif isinstance(df, pd.DataFrame):
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    close = df[close_col]
                else:
                    return {"error": f"无法解析数据格式: {type(data)}"}

                close = pd.Series(close).dropna()
                ma = close.rolling(window=period).mean()
                std = close.rolling(window=period).std()
                upper = ma + std_dev * std
                lower = ma - std_dev * std

                fig, ax = plt.subplots(figsize=figsize)
                ax.plot(close.index, close, color='#003D6B', linewidth=1, label='收盘价', zorder=3)
                ax.plot(ma.index, ma, color='#FF8800', linewidth=1.2, label=f'MA({period})', zorder=4)
                ax.fill_between(upper.index, lower, upper, alpha=0.15, color='#6495ED', label=f'布林带(±{std_dev}σ)', zorder=1)
                ax.plot(upper.index, upper, color='#6495ED', linewidth=0.8, linestyle='--', zorder=2)
                ax.plot(lower.index, lower, color='#6495ED', linewidth=0.8, linestyle='--', zorder=2)
                # 标注触及上下轨的突破点
                break_upper = close[close > upper]
                break_lower = close[close < lower]
                if len(break_upper) > 0:
                    ax.scatter(break_upper.index, break_upper, color='red', s=20, zorder=5, label='突破上轨')
                if len(break_lower) > 0:
                    ax.scatter(break_lower.index, break_lower, color='green', s=20, zorder=5, label='跌破下轨')

                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_ylabel('价格', fontsize=12)
                ax.legend(loc='upper left')
                ax.grid(True, alpha=0.3)
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "bollinger"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_bollinger", description="绘制布林带图（价格+上下轨+突破点标注）", category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据", True),
                "period": create_param_schema("integer", "均线周期", False, 20),
                "std_dev": create_param_schema("number", "标准差倍数", False, 2.0),
                "title": create_param_schema("string", "图表标题", False, "布林带")
            }, return_type="dict"))

    @staticmethod
    def plot_kdj() -> Tool:
        """绘制KDJ随机指标图"""
        def func(data, n: int = 9, title: str = "KDJ随机指标", figsize=(14, 8)) -> Dict:
            try:
                df = data
                if isinstance(data, dict):
                    df = data.get("data")
                if not isinstance(df, pd.DataFrame):
                    return {"error": "KDJ需要包含high/low/close列的DataFrame"}
                if df.empty:
                    return {"error": "数据为空"}

                high = df["high"] if "high" in df.columns else df.iloc[:, 0]
                low = df["low"] if "low" in df.columns else df.iloc[:, 1]
                close = df["close"] if "close" in df.columns else df.iloc[:, 2]

                low_n = low.rolling(window=n).min()
                high_n = high.rolling(window=n).max()
                rsv = (close - low_n) / (high_n - low_n) * 100

                k = rsv.ewm(com=2, adjust=False).mean()
                d = k.ewm(com=2, adjust=False).mean()
                j = 3 * k - 2 * d

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                               gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
                ax1.plot(close.index, close, color='#003D6B', linewidth=1, label='收盘价')
                ax1.set_ylabel('价格', fontsize=12)
                ax1.legend(loc='upper left')
                ax1.grid(True, alpha=0.3)

                ax2.plot(k.index, k, color='#FF8800', linewidth=1, label='K值')
                ax2.plot(d.index, d, color='#003D6B', linewidth=1, label='D值')
                ax2.plot(j.index, j, color='#AA336A', linewidth=0.8, alpha=0.6, label='J值')
                ax2.axhline(y=80, color='red', linestyle='--', alpha=0.5, label='超买(80)')
                ax2.axhline(y=20, color='green', linestyle='--', alpha=0.5, label='超卖(20)')
                ax2.set_ylim(0, 100)
                ax2.set_ylabel('KDJ', fontsize=12)
                ax2.legend(loc='upper left')
                ax2.grid(True, alpha=0.3)

                fig.suptitle(title, fontsize=14, fontweight='bold')
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "kdj"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_kdj", description="绘制KDJ随机指标图（K/D/J三线）", category="visualization",
            parameters={
                "data": create_param_schema("object", "含high/low/close的DataFrame", True),
                "n": create_param_schema("integer", "周期", False, 9),
                "title": create_param_schema("string", "图表标题", False, "KDJ随机指标")
            }, return_type="dict"))

    @staticmethod
    def plot_ma_cross() -> Tool:
        """绘制多均线图及金叉死叉信号标注"""
        def func(data, ma_periods=None, title: str = "均线分析", figsize=(14, 6)) -> Dict:
            try:
                if ma_periods is None:
                    ma_periods = [5, 10, 20, 60]
                df = data
                if isinstance(data, dict):
                    df = data.get("data", data.get("close"))
                if isinstance(df, pd.Series):
                    close = df
                elif isinstance(df, pd.DataFrame):
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    close = df[close_col]
                else:
                    return {"error": f"无法解析数据格式: {type(data)}"}
                close = pd.Series(close).dropna()

                fig, ax = plt.subplots(figsize=figsize)
                ax.plot(close.index, close, color='#333333', linewidth=0.8, alpha=0.6, label='收盘价')

                colors = ['#FF4444', '#FF8800', '#003D6B', '#6A3D9A', '#33A02C', '#B15928']
                ma_lines = []
                for i, p in enumerate(ma_periods):
                    ma = close.rolling(window=p).mean()
                    color = colors[i % len(colors)]
                    ax.plot(ma.index, ma, color=color, linewidth=1.5, label=f'MA{p}')
                    ma_lines.append(ma)

                # 标注金叉死叉（最短两条均线之间）
                if len(ma_periods) >= 2:
                    ma_short = ma_lines[0]
                    ma_long = ma_lines[1]
                    cross_up = (ma_short > ma_long) & (ma_short.shift(1) <= ma_long.shift(1))
                    cross_down = (ma_short < ma_long) & (ma_short.shift(1) >= ma_long.shift(1))
                    if cross_up.any():
                        ax.scatter(ma_short.index[cross_up], close[cross_up],
                                   marker='^', color='red', s=60, zorder=5, label='金叉')
                    if cross_down.any():
                        ax.scatter(ma_short.index[cross_down], close[cross_down],
                                   marker='v', color='green', s=60, zorder=5, label='死叉')

                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_ylabel('价格', fontsize=12)
                ax.legend(loc='upper left', ncol=3)
                ax.grid(True, alpha=0.3)
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "ma_cross"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_ma_cross", description="绘制多周期均线图并标注金叉死叉信号", category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据", True),
                "ma_periods": create_param_schema("array", "均线周期列表", False, [5, 10, 20, 60]),
                "title": create_param_schema("string", "图表标题", False, "均线分析")
            }, return_type="dict"))

    @staticmethod
    def plot_pie_chart() -> Tool:
        """绘制饼图/环形图（行业配置、资产配置等）"""
        def func(values, labels=None, title: str = "配置占比", donut: bool = True,
                 figsize=(10, 8), show_percent: bool = True) -> Dict:
            try:
                if isinstance(values, dict):
                    labels = list(values.keys()) if labels is None else labels
                    values = list(values.values())
                if isinstance(values, pd.Series):
                    labels = values.index.tolist() if labels is None else labels
                    values = values.values.tolist()
                # list[dict] → 尝试提取数值字段
                if isinstance(values, list) and len(values) > 0 and isinstance(values[0], dict):
                    extracted_vals = []
                    extracted_labels = []
                    for item in values:
                        name = item.get("metric", item.get("name", item.get("label", "")))
                        val = item.get("value", item.get("val", 0))
                        try:
                            extracted_vals.append(float(val))
                            extracted_labels.append(str(name) if name else f"项{len(extracted_labels)+1}")
                        except (ValueError, TypeError):
                            continue
                    if extracted_vals:
                        values = extracted_vals
                        labels = extracted_labels if labels is None else labels
                    else:
                        return {"error": "无法从 list[dict] 中提取数值，请提供具体的 values 和 labels 列表"}
                # 过滤非数值元素
                if isinstance(values, list):
                    clean_vals = []
                    for v in values:
                        try:
                            clean_vals.append(float(v))
                        except (ValueError, TypeError):
                            clean_vals.append(0)
                    if not clean_vals:
                        return {"error": "values 列表为空或全部非数值"}
                    values = clean_vals
                if labels is None:
                    labels = [f"类别{i+1}" for i in range(len(values))]

                fig, ax = plt.subplots(figsize=figsize)
                colors = plt.cm.Set3(np.linspace(0, 1, len(values)))
                explode = [0.03] * len(values)

                wedges, texts, autotexts = ax.pie(
                    values, labels=None, autopct='%1.1f%%' if show_percent else None,
                    startangle=90, colors=colors, explode=explode,
                    pctdistance=0.78 if donut else 0.6
                )

                if donut:
                    centre_circle = plt.Circle((0, 0), 0.55, fc='white', linewidth=0)
                    ax.add_artist(centre_circle)
                    ax.text(0, 0, title, ha='center', va='center', fontsize=14, fontweight='bold')

                for autotext in autotexts if autotexts else []:
                    autotext.set_fontsize(9)
                    autotext.set_fontweight('bold')

                ax.legend(wedges, labels, title="分类", loc="center left",
                          bbox_to_anchor=(1, 0, 0.5, 1), fontsize=9)
                if not donut:
                    ax.set_title(title, fontsize=14, fontweight='bold')
                ax.axis('equal')
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "pie_chart"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_pie_chart", description="绘制饼图或环形图，用于展示行业/资产配置占比", category="visualization",
            parameters={
                "values": create_param_schema("object", "数值（list/dict/Series）", True),
                "labels": create_param_schema("array", "类别标签", False),
                "title": create_param_schema("string", "图表标题", False, "配置占比"),
                "donut": create_param_schema("boolean", "是否为环形图", False, True),
                "show_percent": create_param_schema("boolean", "是否显示百分比", False, True)
            }, return_type="dict"))

    @staticmethod
    def plot_stacked_area() -> Tool:
        """绘制堆叠面积图（行业占比随时间变化）"""
        def func(data, title: str = "堆叠面积图", figsize=(14, 6),
                 normalize: bool = False) -> Dict:
            try:
                if isinstance(data, dict):
                    data = pd.DataFrame(data)
                if not isinstance(data, pd.DataFrame):
                    return {"error": "需要DataFrame格式数据"}

                df = data.copy()
                if normalize and df.sum(axis=1).abs().sum() > 0:
                    df = df.div(df.sum(axis=1), axis=0)
                if not isinstance(df.index, pd.DatetimeIndex) and 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.set_index('date')

                fig, ax = plt.subplots(figsize=figsize)
                ax.stackplot(df.index, *[df[col] for col in df.columns],
                             labels=df.columns.tolist(), alpha=0.8)

                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_xlabel('日期', fontsize=12)
                ax.set_ylabel('占比' if normalize else '数值', fontsize=12)
                ax.legend(loc='upper left', fontsize=9)
                ax.grid(True, alpha=0.3, axis='y')
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "stacked_area"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_stacked_area", description="绘制堆叠面积图，展示多组数据随时间变化的占比", category="visualization",
            parameters={
                "data": create_param_schema("object", "多列DataFrame", True),
                "title": create_param_schema("string", "图表标题", False, "堆叠面积图"),
                "normalize": create_param_schema("boolean", "是否归一化到100%", False, False)
            }, return_type="dict"))

    @staticmethod
    def plot_radar() -> Tool:
        """绘制雷达图（多维度指标对比）"""
        def func(data, labels=None, title: str = "多维指标雷达图", figsize=(10, 10)) -> Dict:
            try:
                if isinstance(data, pd.DataFrame):
                    labels = data.columns.tolist() if labels is None else labels
                    series_list = [(name, data.loc[name].values) for name in data.index]
                elif isinstance(data, dict):
                    if labels is None:
                        first_key = list(data.keys())[0]
                        labels = list(range(len(data[first_key]))) if isinstance(data[first_key], (list, np.ndarray)) else None
                    series_list = [(k, v) for k, v in data.items()]
                else:
                    return {"error": "需要DataFrame或dict格式数据"}

                n = len(labels)
                angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
                angles += angles[:1]

                fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

                colors = plt.cm.Set2(np.linspace(0, 1, len(series_list)))
                for idx, (name, values) in enumerate(series_list):
                    vals = list(values) + [list(values)[0]]
                    ax.fill(angles, vals, color=colors[idx], alpha=0.1)
                    ax.plot(angles, vals, color=colors[idx], linewidth=2, label=name)
                    ax.scatter(angles[:-1], list(values), color=colors[idx], s=40, zorder=5)

                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(labels, fontsize=10)
                ax.set_yticklabels([])
                ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
                ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "radar"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_radar", description="绘制雷达图，用于多维度指标对比（如多只股票的多因子评分）", category="visualization",
            parameters={
                "data": create_param_schema("object", "DataFrame（行=资产，列=指标）或dict", True),
                "labels": create_param_schema("array", "指标名称列表", False),
                "title": create_param_schema("string", "图表标题", False, "多维指标雷达图")
            }, return_type="dict"))

    @staticmethod
    def plot_volume() -> Tool:
        """绘制成交量柱状图（量价配合分析）"""
        def func(data, title: str = "量价分析", figsize=(14, 8),
                 ma_periods=None) -> Dict:
            try:
                if ma_periods is None:
                    ma_periods = [5, 20]
                df = data
                if isinstance(data, dict):
                    df = data.get("data", data)
                if not isinstance(df, pd.DataFrame):
                    return {"error": "需要DataFrame格式数据"}

                # 找到价格和成交量列
                price_col = None
                vol_col = None
                for c in df.columns:
                    cl = c.lower()
                    if cl in ('close', '收盘', '收盘价') and price_col is None:
                        price_col = c
                    elif cl in ('volume', 'vol', '成交量') and vol_col is None:
                        vol_col = c
                if price_col is None:
                    price_col = df.columns[0]
                if vol_col is None:
                    vol_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

                if not isinstance(df.index, pd.DatetimeIndex):
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"])
                        df = df.set_index("date")

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                               gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
                ax1.plot(df.index, df[price_col], color='#003D6B', linewidth=1.2, label=price_col)
                for i, p in enumerate(ma_periods):
                    ax1.plot(df.index, df[price_col].rolling(p).mean(),
                             linewidth=1, alpha=0.7, label=f'MA{p}')
                ax1.set_ylabel('价格', fontsize=12)
                ax1.legend(loc='upper left')
                ax1.grid(True, alpha=0.3)

                # 涨红跌绿成交量
                price_diff = df[price_col].diff()
                vol_colors = ['#FF4444' if d >= 0 else '#00AA00' for d in price_diff]
                ax2.bar(df.index, df[vol_col], color=vol_colors, alpha=0.7, width=0.8)
                ax2.set_ylabel('成交量', fontsize=12)
                ax2.grid(True, alpha=0.3, axis='y')

                fig.suptitle(title, fontsize=14, fontweight='bold')
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "volume"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_volume", description="绘制量价分析图（价格走势+成交量柱状图，涨红跌绿）", category="visualization",
            parameters={
                "data": create_param_schema("object", "含价格和成交量的DataFrame", True),
                "title": create_param_schema("string", "图表标题", False, "量价分析"),
                "ma_periods": create_param_schema("array", "成交量均线周期", False, [5, 20])
            }, return_type="dict"))

    @staticmethod
    def plot_money_flow() -> Tool:
        """绘制资金流向图"""
        def func(inflow, outflow=None, title: str = "资金流向分析", figsize=(14, 8)) -> Dict:
            try:
                if outflow is None and isinstance(inflow, pd.DataFrame):
                    df = inflow
                    inflow = df.get("inflow", df.iloc[:, 0])
                    outflow = df.get("outflow", df.iloc[:, 1]) if len(df.columns) > 1 else pd.Series(0, index=inflow.index)

                inflow = pd.Series(inflow)
                outflow = pd.Series(outflow)
                net_flow = inflow.values - outflow.values

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                               gridspec_kw={'height_ratios': [2, 2]})
                x = range(len(inflow))
                ax1.bar(x, inflow, color='#FF4444', alpha=0.7, label='流入')
                ax1.bar(x, -outflow, color='#00AA00', alpha=0.7, label='流出')
                ax1.axhline(y=0, color='black', linewidth=0.5)
                ax1.set_ylabel('金额', fontsize=12)
                ax1.set_title('资金流入/流出', fontsize=12)
                ax1.legend()
                ax1.grid(True, alpha=0.3, axis='y')

                net_colors = ['#FF4444' if v >= 0 else '#00AA00' for v in net_flow]
                ax2.bar(x, net_flow, color=net_colors, alpha=0.7)
                ax2.axhline(y=0, color='black', linewidth=0.5)
                ax2.set_ylabel('净流入', fontsize=12)
                ax2.set_title('资金净流入', fontsize=12)
                ax2.grid(True, alpha=0.3, axis='y')

                if len(inflow) > 0 and hasattr(inflow, 'index'):
                    step = max(1, len(inflow) // 15)
                    ticks = list(range(0, len(inflow), step))
                    tick_labels = [str(inflow.index[i])[:10] for i in ticks]
                    ax2.set_xticks(ticks)
                    ax2.set_xticklabels(tick_labels, rotation=45, ha='right')

                fig.suptitle(title, fontsize=14, fontweight='bold')
                plt.tight_layout()
                return {
                    "image_base64": VisualizationToolSet._fig_to_base64(fig),
                    "title": title,
                    "total_inflow": float(sum(inflow)),
                    "total_outflow": float(sum(outflow)),
                    "net_flow": float(sum(net_flow)),
                    "type": "money_flow"
                }
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_money_flow", description="绘制资金流向图（流入/流出/净流入）", category="visualization",
            parameters={
                "inflow": create_param_schema("object", "流入数据（Series/DataFrame/list）", True),
                "outflow": create_param_schema("object", "流出数据", False),
                "title": create_param_schema("string", "图表标题", False, "资金流向分析")
            }, return_type="dict"))

    @staticmethod
    def plot_trading_signals() -> Tool:
        """绘制带买卖信号标注的价格走势图"""
        def func(data, buy_signals=None, sell_signals=None,
                 title: str = "交易信号分析", figsize=(14, 6)) -> Dict:
            try:
                df = data
                if isinstance(data, dict):
                    if 'buy' in data and 'sell' in data:
                        buy_signals = data.get('buy')
                        sell_signals = data.get('sell')
                        df = data.get('data', data.get('close'))
                    else:
                        df = data.get("data", data.get("close"))
                if isinstance(df, pd.Series):
                    price = df
                elif isinstance(df, pd.DataFrame):
                    close_col = "close" if "close" in df.columns else df.columns[0]
                    price = df[close_col]
                else:
                    return {"error": f"无法解析数据格式: {type(data)}"}

                price = pd.Series(price).dropna()

                fig, ax = plt.subplots(figsize=figsize)
                ax.plot(price.index, price, color='#003D6B', linewidth=1.2, label='价格')

                if buy_signals is not None:
                    if isinstance(buy_signals, pd.Series):
                        buy_idx = buy_signals[buy_signals == True].index
                        buy_vals = price.loc[buy_idx] if not buy_idx.empty else []
                    elif isinstance(buy_signals, (list, np.ndarray)):
                        buy_idx = buy_signals if len(buy_signals) > 0 else []
                        buy_vals = [price.iloc[int(i)] if isinstance(i, (int, np.integer)) else price.loc[i] for i in buy_idx]
                    else:
                        buy_idx, buy_vals = [], []
                    if len(buy_idx) > 0:
                        ax.scatter(buy_idx, buy_vals, marker='^', color='red', s=80,
                                   edgecolors='darkred', linewidths=0.5, zorder=5, label='买入信号')

                if sell_signals is not None:
                    if isinstance(sell_signals, pd.Series):
                        sell_idx = sell_signals[sell_signals == True].index
                        sell_vals = price.loc[sell_idx] if not sell_idx.empty else []
                    elif isinstance(sell_signals, (list, np.ndarray)):
                        sell_idx = sell_signals if len(sell_signals) > 0 else []
                        sell_vals = [price.iloc[int(i)] if isinstance(i, (int, np.integer)) else price.loc[i] for i in sell_idx]
                    else:
                        sell_idx, sell_vals = [], []
                    if len(sell_idx) > 0:
                        ax.scatter(sell_idx, sell_vals, marker='v', color='green', s=80,
                                   edgecolors='darkgreen', linewidths=0.5, zorder=5, label='卖出信号')

                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_ylabel('价格', fontsize=12)
                ax.legend(loc='upper left')
                ax.grid(True, alpha=0.3)
                fig.autofmt_xdate()
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "trading_signals"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_trading_signals", description="绘制带买卖信号标注的价格走势图", category="visualization",
            parameters={
                "data": create_param_schema("object", "价格数据或包含buy/sell信号的dict", True),
                "buy_signals": create_param_schema("object", "买入信号（布尔Series或索引列表）", False),
                "sell_signals": create_param_schema("object", "卖出信号（布尔Series或索引列表）", False),
                "title": create_param_schema("string", "图表标题", False, "交易信号分析")
            }, return_type="dict"))

    @staticmethod
    def plot_box() -> Tool:
        """绘制箱线图（多资产收益率分布对比）"""
        def func(data, title: str = "收益率分布对比", figsize=(12, 6),
                 horizontal: bool = False) -> Dict:
            try:
                if isinstance(data, dict):
                    data = pd.DataFrame(data)
                if isinstance(data, pd.Series):
                    data = data.to_frame()
                if not isinstance(data, pd.DataFrame):
                    return {"error": f"需要DataFrame格式数据，收到: {type(data)}"}

                fig, ax = plt.subplots(figsize=figsize)

                boxprops = dict(linewidth=1.2)
                medianprops = dict(linewidth=1.5, color='red')
                flierprops = dict(marker='o', markerfacecolor='gray', markersize=4, alpha=0.5)

                vert = not horizontal
                bp = ax.boxplot([data[col].dropna() for col in data.columns],
                                vert=vert, patch_artist=True,
                                boxprops=boxprops, medianprops=medianprops,
                                flierprops=flierprops)

                colors = plt.cm.Set3(np.linspace(0, 1, len(data.columns)))
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

                if horizontal:
                    ax.set_yticklabels(data.columns, fontsize=10)
                    ax.set_xlabel('收益率', fontsize=12)
                else:
                    ax.set_xticklabels(data.columns, rotation=45, ha='right', fontsize=10)
                    ax.set_ylabel('收益率', fontsize=12)
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "box"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_box", description="绘制箱线图，对比多资产/多策略收益率分布", category="visualization",
            parameters={
                "data": create_param_schema("object", "多列DataFrame（每列一个资产）", True),
                "title": create_param_schema("string", "图表标题", False, "收益率分布对比"),
                "horizontal": create_param_schema("boolean", "是否水平方向", False, False)
            }, return_type="dict"))

    @staticmethod
    def plot_waterfall() -> Tool:
        """绘制瀑布图（收益归因分解）"""
        def func(values, labels=None, title: str = "收益归因瀑布图",
                 base_label: str = "初始值", final_label: str = "最终值",
                 figsize=(14, 6)) -> Dict:
            try:
                if isinstance(values, dict):
                    labels = list(values.keys()) if labels is None else labels
                    values = list(values.values())
                if labels is None:
                    labels = [f"因子{i+1}" for i in range(len(values))]
                if isinstance(values, pd.Series):
                    labels = values.index.tolist() if labels is None else labels
                    values = values.values.tolist()

                # 构建瀑布图各段: [base, v1, v2, ..., vn, final]
                running = 0
                balances = [0]
                for v in values:
                    running += v
                    balances.append(running)

                all_labels = [base_label] + list(labels) + [final_label]

                fig, ax = plt.subplots(figsize=figsize)
                x = range(len(all_labels))

                # 每个bar: (bottom, height, color)
                bar_specs = []
                # 第一段: 起始值
                bar_specs.append((0, balances[0], '#6495ED'))
                # 中间各因子
                cum = balances[0]
                for v in values:
                    if v >= 0:
                        bar_specs.append((cum, v, '#FF4444'))
                    else:
                        bar_specs.append((cum + v, -v, '#00AA00'))
                    cum += v
                # 最后一段: 终值（从0到最终值）
                bar_specs.append((0, balances[-1], '#6495ED'))

                for i, (bottom, h, color) in enumerate(bar_specs):
                    if h == 0:
                        continue
                    ax.bar(i, h, bottom=bottom, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
                    ax.text(i, bottom + h / 2, f'{h:+.2f}' if abs(h) < 100 else f'{h:+.0f}',
                            ha='center', va='center', fontsize=9, fontweight='bold')

                # 连接线
                for i in range(1, len(all_labels)):
                    ax.plot([i - 1 + 0.4, i - 0.4], [balances[i-1], balances[i-1]],
                            color='gray', linewidth=1, zorder=10)

                ax.set_xticks(x)
                ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=10)
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.axhline(y=0, color='black', linewidth=0.5)
                ax.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "waterfall"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_waterfall", description="绘制瀑布图，展示收益归因或财务数据变动分解", category="visualization",
            parameters={
                "values": create_param_schema("object", "数值列表/dict/Series", True),
                "labels": create_param_schema("array", "各段标签", False),
                "title": create_param_schema("string", "图表标题", False, "收益归因瀑布图"),
                "base_label": create_param_schema("string", "起始标签", False, "初始值"),
                "final_label": create_param_schema("string", "最终标签", False, "最终值")
            }, return_type="dict"))

    @staticmethod
    def plot_scatter_matrix() -> Tool:
        """绘制配对散点图（多资产相关性矩阵散点）"""
        def func(data, title: str = "多资产散点矩阵", figsize=(12, 10)) -> Dict:
            try:
                if isinstance(data, dict):
                    data = pd.DataFrame(data)
                if not isinstance(data, pd.DataFrame):
                    return {"error": f"需要DataFrame格式数据，收到: {type(data)}"}
                if data.shape[1] < 2:
                    return {"error": "至少需要2列数据"}

                n = len(data.columns)
                fig, axes = plt.subplots(n, n, figsize=figsize)
                colors = plt.cm.viridis(np.linspace(0, 1, n))

                for i in range(n):
                    for j in range(n):
                        ax = axes[i][j] if n > 1 else axes
                        col_i, col_j = data.columns[i], data.columns[j]
                        if i == j:
                            ax.hist(data[col_i].dropna(), bins=30, color=colors[i], alpha=0.7, edgecolor='white')
                            ax.set_title(col_i, fontsize=9, fontweight='bold')
                        else:
                            ax.scatter(data[col_j], data[col_i], alpha=0.4, s=8, color=colors[(i+j) % n])
                            corr = data[col_i].corr(data[col_j])
                            ax.text(0.95, 0.05, f'r={corr:.2f}', transform=ax.transAxes,
                                    ha='right', va='bottom', fontsize=8,
                                    bbox=dict(boxstyle='round,pad=0.2', facecolor='wheat', alpha=0.8))
                        if j == 0:
                            ax.set_ylabel(col_i, fontsize=9)
                        if i == n - 1:
                            ax.set_xlabel(col_j, fontsize=9, rotation=30, ha='right')
                        ax.tick_params(labelsize=7)
                        if i != j:
                            ax.grid(True, alpha=0.2)

                fig.suptitle(title, fontsize=14, fontweight='bold')
                plt.tight_layout()
                return {"image_base64": VisualizationToolSet._fig_to_base64(fig), "title": title, "type": "scatter_matrix"}
            except Exception as e:
                return {"error": str(e)}

        return Tool(func, ToolMetadata(
            name="plot_scatter_matrix", description="绘制配对散点图矩阵，展示多资产两两相关性及分布", category="visualization",
            parameters={
                "data": create_param_schema("object", "多列DataFrame", True),
                "title": create_param_schema("string", "图表标题", False, "多资产散点矩阵")
            }, return_type="dict"))
