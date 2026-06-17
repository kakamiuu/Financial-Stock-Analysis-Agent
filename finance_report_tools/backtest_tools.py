"""
回测工具模块

提供金融策略回测相关的工具函数，包括分层回测、多空回测、
业绩归因等华泰金工研报中的回测方法。
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from datetime import datetime
from .tool_registry import Tool, ToolMetadata, create_param_schema


class BacktestToolSet:
    """回测工具集"""
    
    @staticmethod
    def register(registry):
        """注册所有回测工具"""
        registry.register(BacktestToolSet.layered_backtest())
        registry.register(BacktestToolSet.long_short_backtest())
        registry.register(BacktestToolSet.calculate_performance_metrics())
        registry.register(BacktestToolSet.rolling_backtest())
        registry.register(BacktestToolSet.parameter_sensitivity())
        registry.register(BacktestToolSet.build_sector_rotation_strategy())
        registry.register(BacktestToolSet.cycle_based_sector_rotation_backtest())
        registry.register(BacktestToolSet.three_cycle_backtest())
    
    @staticmethod
    def layered_backtest() -> Tool:
        """分层回测"""
        def func(predictions: pd.DataFrame, returns: pd.DataFrame,
                 n_layers: int = 3, rebalance_freq: str = "W",
                 fee_rate: float = 0.001) -> Dict:
            """
            分层回测（华泰金工研报方法）
            
            在每个调仓日，根据预测值将标的分为n层，每层等权配置，
            观察各层收益表现是否单调。
            
            Args:
                predictions: 预测值DataFrame，索引为日期，列为标的
                returns: 实际收益率DataFrame，索引为日期，列为标的
                n_layers: 分层数量
                rebalance_freq: 调仓频率，"D"-日，"W"-周，"M"-月
                fee_rate: 单边手续费率
            
            Returns:
                分层回测结果
            """
            try:
                # 对齐数据
                common_dates = predictions.index.intersection(returns.index)
                predictions = predictions.loc[common_dates]
                returns = returns.loc[common_dates]
                
                # 生成调仓日
                if rebalance_freq == "W":
                    rebalance_dates = predictions.resample('W').last().dropna().index
                elif rebalance_freq == "M":
                    rebalance_dates = predictions.resample('M').last().dropna().index
                else:
                    rebalance_dates = predictions.index
                
                # 初始化各层净值
                layer_navs = {f"Layer_{i+1}": pd.Series(1.0, index=[returns.index[0]]) 
                             for i in range(n_layers)}
                layer_returns = {f"Layer_{i+1}": [] for i in range(n_layers)}
                
                # 遍历调仓日
                for i in range(len(rebalance_dates) - 1):
                    current_date = rebalance_dates[i]
                    next_date = rebalance_dates[i + 1]
                    
                    # 获取当前预测值
                    pred = predictions.loc[current_date].dropna()
                    
                    # 按预测值排序分层
                    sorted_assets = pred.sort_values(ascending=False)
                    layer_size = len(sorted_assets) // n_layers
                    
                    # 计算各层在下一期的收益
                    period_returns = returns.loc[next_date]
                    
                    for layer in range(n_layers):
                        layer_name = f"Layer_{layer+1}"
                        
                        # 获取该层标的
                        start_idx = layer * layer_size
                        if layer == n_layers - 1:
                            end_idx = len(sorted_assets)
                        else:
                            end_idx = (layer + 1) * layer_size
                        
                        layer_assets = sorted_assets.index[start_idx:end_idx]
                        
                        # 计算等权收益
                        layer_ret = period_returns[layer_assets].mean()
                        layer_ret = layer_ret * (1 - 2 * fee_rate)  # 扣除双边手续费
                        
                        # 更新净值
                        last_nav = layer_navs[layer_name].iloc[-1]
                        new_nav = last_nav * (1 + layer_ret)
                        layer_navs[layer_name][next_date] = new_nav
                        layer_returns[layer_name].append(layer_ret)
                
                # 构建净值DataFrame
                nav_df = pd.DataFrame({name: nav for name, nav in layer_navs.items()})
                nav_df = nav_df.fillna(method='ffill')
                
                # 计算各层业绩指标
                performance = {}
                for layer in range(n_layers):
                    layer_name = f"Layer_{layer+1}"
                    nav = nav_df[layer_name]
                    rets = nav.pct_change().dropna()
                    
                    performance[layer_name] = BacktestToolSet._calculate_metrics(rets)
                
                # 判断是否单调
                returns_ranking = [performance[f"Layer_{i+1}"]["annual_return"] 
                                 for i in range(n_layers)]
                is_monotonic = all(returns_ranking[i] >= returns_ranking[i+1] 
                                 for i in range(len(returns_ranking)-1))
                
                return {
                    "nav": nav_df,
                    "performance": performance,
                    "is_monotonic": is_monotonic,
                    "returns_ranking": returns_ranking,
                    "n_layers": n_layers,
                    "rebalance_dates": len(rebalance_dates)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="layered_backtest",
            description="分层回测，检验预测能力的单调性（华泰金工研报方法）",
            category="backtest",
            parameters={
                "predictions": create_param_schema("object", "预测值DataFrame", True),
                "returns": create_param_schema("object", "实际收益率DataFrame", True),
                "n_layers": create_param_schema("integer", "分层数量", False, 3),
                "rebalance_freq": create_param_schema("string", "调仓频率", False, "W", ["D", "W", "M"]),
                "fee_rate": create_param_schema("number", "单边手续费率", False, 0.001)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def long_short_backtest() -> Tool:
        """多空回测"""
        def func(predictions: pd.DataFrame, returns: pd.DataFrame,
                 long_pct: float = 0.2, short_pct: float = 0.2,
                 rebalance_freq: str = "W", fee_rate: float = 0.001,
                 long_only: bool = False) -> Dict:
            """
            多空对冲回测
            
            Args:
                predictions: 预测值DataFrame
                returns: 实际收益率DataFrame
                long_pct: 多头仓位比例（选前x%）
                short_pct: 空头仓位比例（选后x%）
                rebalance_freq: 调仓频率
                fee_rate: 手续费率
                long_only: 是否只做多头
            
            Returns:
                多空回测结果
            """
            try:
                # 对齐数据
                common_dates = predictions.index.intersection(returns.index)
                predictions = predictions.loc[common_dates]
                returns = returns.loc[common_dates]
                
                # 生成调仓日
                if rebalance_freq == "W":
                    rebalance_dates = predictions.resample('W').last().dropna().index
                elif rebalance_freq == "M":
                    rebalance_dates = predictions.resample('M').last().dropna().index
                else:
                    rebalance_dates = predictions.index
                
                nav = pd.Series(1.0, index=[returns.index[0]])
                strategy_returns = []
                long_returns = []
                short_returns = []
                
                for i in range(len(rebalance_dates) - 1):
                    current_date = rebalance_dates[i]
                    next_date = rebalance_dates[i + 1]
                    
                    pred = predictions.loc[current_date].dropna().sort_values(ascending=False)
                    n_assets = len(pred)
                    
                    # 多头组合
                    n_long = max(1, int(n_assets * long_pct))
                    long_assets = pred.index[:n_long]
                    long_ret = returns.loc[next_date, long_assets].mean()
                    
                    if long_only:
                        # 纯多头
                        total_ret = long_ret * (1 - fee_rate)
                    else:
                        # 多空对冲
                        n_short = max(1, int(n_assets * short_pct))
                        short_assets = pred.index[-n_short:]
                        short_ret = returns.loc[next_date, short_assets].mean()
                        
                        total_ret = (long_ret - short_ret) / 2 * (1 - 2 * fee_rate)
                        short_returns.append(short_ret)
                    
                    last_nav = nav.iloc[-1]
                    new_nav = last_nav * (1 + total_ret)
                    nav[next_date] = new_nav
                    strategy_returns.append(total_ret)
                    long_returns.append(long_ret)
                
                # 计算业绩指标
                nav = nav.fillna(method='ffill')
                strategy_rets = pd.Series(strategy_returns, index=rebalance_dates[1:])
                
                metrics = BacktestToolSet._calculate_metrics(strategy_rets)
                
                return {
                    "nav": nav,
                    "returns": strategy_rets,
                    "long_returns": pd.Series(long_returns),
                    "short_returns": pd.Series(short_returns) if not long_only else None,
                    "metrics": metrics,
                    "long_only": long_only,
                    "win_rate": (strategy_rets > 0).mean(),
                    "profit_loss_ratio": abs(strategy_rets[strategy_rets > 0].mean() / 
                                            strategy_rets[strategy_rets < 0].mean())
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="long_short_backtest",
            description="多空对冲回测",
            category="backtest",
            parameters={
                "predictions": create_param_schema("object", "预测值DataFrame", True),
                "returns": create_param_schema("object", "实际收益率DataFrame", True),
                "long_pct": create_param_schema("number", "多头仓位比例", False, 0.2),
                "short_pct": create_param_schema("number", "空头仓位比例", False, 0.2),
                "rebalance_freq": create_param_schema("string", "调仓频率", False, "W", ["D", "W", "M"]),
                "fee_rate": create_param_schema("number", "手续费率", False, 0.001),
                "long_only": create_param_schema("boolean", "是否只做多头", False, False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def calculate_performance_metrics() -> Tool:
        """计算业绩指标"""
        def func(returns: pd.Series, risk_free_rate: float = 0.03,
                benchmark_returns: Optional[pd.Series] = None) -> Dict:
            """
            计算策略业绩评价指标
            
            Args:
                returns: 策略收益率序列（日频）
                risk_free_rate: 无风险利率（年化）
                benchmark_returns: 基准收益率序列
            
            Returns:
                业绩指标字典
            """
            try:
                metrics = BacktestToolSet._calculate_metrics(
                    returns, risk_free_rate, benchmark_returns
                )
                return metrics
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="calculate_performance_metrics",
            description="计算策略业绩评价指标",
            category="backtest",
            parameters={
                "returns": create_param_schema("object", "策略收益率序列", True),
                "risk_free_rate": create_param_schema("number", "无风险利率（年化）", False, 0.03),
                "benchmark_returns": create_param_schema("object", "基准收益率序列", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def _calculate_metrics(returns: pd.Series, risk_free_rate: float = 0.03,
                          benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """内部方法：计算业绩指标"""
        returns = returns.dropna()
        
        # 基本指标
        total_return = (1 + returns).prod() - 1
        n_years = len(returns) / 252  # 假设日频数据
        annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
        annual_volatility = returns.std() * np.sqrt(252)
        
        # 夏普比率
        sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        max_drawdown_date = drawdown.idxmin()
        
        # 卡玛比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # 胜率
        win_rate = (returns > 0).mean()
        
        # 盈亏比
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
        profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        
        metrics = {
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "annual_volatility": float(annual_volatility),
            "sharpe_ratio": float(sharpe_ratio),
            "max_drawdown": float(max_drawdown),
            "max_drawdown_date": str(max_drawdown_date),
            "calmar_ratio": float(calmar_ratio),
            "win_rate": float(win_rate),
            "profit_loss_ratio": float(profit_loss_ratio),
            "skewness": float(returns.skew()),
            "kurtosis": float(returns.kurtosis()),
        }
        
        # 相对基准的指标
        if benchmark_returns is not None:
            benchmark_returns = benchmark_returns.loc[returns.index].dropna()
            if len(benchmark_returns) > 0:
                excess_returns = returns - benchmark_returns
                tracking_error = excess_returns.std() * np.sqrt(252)
                information_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252) if excess_returns.std() > 0 else 0
                
                metrics["excess_return"] = float(excess_returns.mean() * 252)
                metrics["tracking_error"] = float(tracking_error)
                metrics["information_ratio"] = float(information_ratio)
                metrics["beta"] = float(returns.cov(benchmark_returns) / benchmark_returns.var()) if benchmark_returns.var() > 0 else 0
                metrics["alpha"] = float(returns.mean() * 252 - metrics["beta"] * benchmark_returns.mean() * 252)
        
        return metrics
    
    @staticmethod
    def rolling_backtest() -> Tool:
        """滚动回测"""
        def func(train_func, predict_func, data: pd.DataFrame,
                 train_window: int, step: int = 1,
                 min_train_size: Optional[int] = None) -> Dict:
            """
            滚动窗口回测（Walk-forward analysis）
            
            Args:
                train_func: 训练函数，接收训练数据，返回模型
                predict_func: 预测函数，接收模型和预测数据，返回预测值
                data: 完整数据
                train_window: 训练窗口大小
                step: 滚动步长
                min_train_size: 最小训练样本数
            
            Returns:
                滚动回测结果
            """
            try:
                if min_train_size is None:
                    min_train_size = train_window // 2
                
                predictions = []
                actuals = []
                dates = []
                
                for i in range(train_window, len(data), step):
                    if i < min_train_size:
                        continue
                    
                    # 训练数据
                    train_data = data.iloc[i-train_window:i]
                    # 预测数据（下一期）
                    predict_data = data.iloc[i:i+step]
                    
                    if len(predict_data) == 0:
                        break
                    
                    # 训练模型
                    model = train_func(train_data)
                    
                    # 预测
                    pred = predict_func(model, predict_data)
                    
                    predictions.append(pred)
                    actuals.append(predict_data)
                    dates.extend(predict_data.index)
                
                return {
                    "predictions": predictions,
                    "actuals": actuals,
                    "dates": dates,
                    "n_iterations": len(predictions)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="rolling_backtest",
            description="滚动窗口回测（Walk-forward analysis）",
            category="backtest",
            parameters={
                "train_func": create_param_schema("object", "训练函数", True),
                "predict_func": create_param_schema("object", "预测函数", True),
                "data": create_param_schema("object", "完整数据", True),
                "train_window": create_param_schema("integer", "训练窗口大小", True),
                "step": create_param_schema("integer", "滚动步长", False, 1),
                "min_train_size": create_param_schema("integer", "最小训练样本数", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def parameter_sensitivity() -> Tool:
        """参数敏感性分析"""
        def func(backtest_func, param_grid: Dict[str, List],
                 returns: pd.DataFrame, predictions: Optional[pd.DataFrame] = None) -> Dict:
            """
            参数敏感性分析
            
            Args:
                backtest_func: 回测函数
                param_grid: 参数网格
                returns: 收益率数据
                predictions: 预测数据
            
            Returns:
                参数敏感性分析结果
            """
            try:
                from itertools import product
                
                # 生成参数组合
                param_names = list(param_grid.keys())
                param_values = list(param_grid.values())
                param_combinations = list(product(*param_values))
                
                results = []
                
                for params in param_combinations:
                    param_dict = dict(zip(param_names, params))
                    
                    # 执行回测
                    if predictions is not None:
                        result = backtest_func(predictions, returns, **param_dict)
                    else:
                        result = backtest_func(returns, **param_dict)
                    
                    metrics = result.get("metrics", result.get("performance", {}))
                    
                    if isinstance(metrics, dict) and len(metrics) > 0:
                        # 提取主要指标
                        summary = {
                            "params": param_dict,
                            "annual_return": metrics.get("annual_return", 0),
                            "sharpe_ratio": metrics.get("sharpe_ratio", 0),
                            "max_drawdown": metrics.get("max_drawdown", 0),
                            "calmar_ratio": metrics.get("calmar_ratio", 0)
                        }
                        results.append(summary)
                
                # 转换为DataFrame便于分析
                results_df = pd.DataFrame(results)
                
                # 找出最优参数
                best_sharpe = max(results, key=lambda x: x.get("sharpe_ratio", 0))
                best_return = max(results, key=lambda x: x.get("annual_return", 0))
                best_calmar = max(results, key=lambda x: x.get("calmar_ratio", 0))
                
                return {
                    "results": results_df,
                    "best_sharpe": best_sharpe,
                    "best_return": best_return,
                    "best_calmar": best_calmar,
                    "param_names": param_names
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="parameter_sensitivity",
            description="参数敏感性分析，遍历参数网格寻找最优参数",
            category="backtest",
            parameters={
                "backtest_func": create_param_schema("object", "回测函数", True),
                "param_grid": create_param_schema("object", "参数网格", True),
                "returns": create_param_schema("object", "收益率数据", True),
                "predictions": create_param_schema("object", "预测数据", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def build_sector_rotation_strategy() -> Tool:
        """构建行业轮动策略"""
        def func(sector_returns: pd.DataFrame, train_window: int = 242,
                 n_components: int = 5, rebalance_freq: str = "W",
                 top_n: int = 2) -> Dict:
            """
            基于主成分回归的行业轮动策略（华泰金工研报方法）
            
            Args:
                sector_returns: 行业收益率DataFrame
                train_window: 训练窗口长度（周数）
                n_components: 主成分个数
                rebalance_freq: 调仓频率
                top_n: 每期选择的行业数量
            
            Returns:
                策略回测结果
            """
            try:
                from sklearn.decomposition import PCA
                from sklearn.linear_model import LinearRegression
                
                # 重采样到周频
                weekly_returns = sector_returns.resample('W').apply(lambda x: (1+x).prod()-1)
                
                # 初始化
                dates = weekly_returns.index[train_window:]
                predictions = pd.DataFrame(index=dates, columns=weekly_returns.columns)
                
                # 滚动训练和预测
                for i in range(train_window, len(weekly_returns)):
                    # 训练数据
                    train_data = weekly_returns.iloc[i-train_window:i]
                    
                    # 对每期进行主成分回归
                    pred_values = {}
                    for sector in weekly_returns.columns:
                        y = train_data[sector].iloc[1:]
                        X = train_data.iloc[:-1]
                        
                        # 标准化
                        X_scaled = (X - X.mean()) / X.std()
                        
                        # PCA
                        pca = PCA(n_components=n_components)
                        X_pca = pca.fit_transform(X_scaled)
                        
                        # 回归
                        model = LinearRegression()
                        model.fit(X_pca, y)
                        
                        # 预测
                        last_X = X_scaled.iloc[-1:]
                        last_X_pca = pca.transform(last_X)
                        pred = model.predict(last_X_pca)[0]
                        pred_values[sector] = pred
                    
                    predictions.loc[weekly_returns.index[i]] = pred_values
                
                # 执行分层回测
                backtest_result = BacktestToolSet.layered_backtest().func(
                    predictions, weekly_returns, n_layers=6, 
                    rebalance_freq=rebalance_freq
                )
                
                # 执行多空回测
                ls_result = BacktestToolSet.long_short_backtest().func(
                    predictions, weekly_returns,
                    long_pct=top_n/len(weekly_returns.columns),
                    short_pct=top_n/len(weekly_returns.columns),
                    rebalance_freq=rebalance_freq
                )
                
                return {
                    "predictions": predictions,
                    "layered_backtest": backtest_result,
                    "long_short_backtest": ls_result,
                    "train_window": train_window,
                    "n_components": n_components
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="build_sector_rotation_strategy",
            description="基于主成分回归的行业轮动策略（华泰金工研报方法）",
            category="backtest",
            parameters={
                "sector_returns": create_param_schema("object", "行业收益率DataFrame", True),
                "train_window": create_param_schema("integer", "训练窗口长度", False, 242),
                "n_components": create_param_schema("integer", "主成分个数", False, 5),
                "rebalance_freq": create_param_schema("string", "调仓频率", False, "W", ["W", "M"]),
                "top_n": create_param_schema("integer", "每期选择的行业数量", False, 2)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def cycle_based_sector_rotation_backtest() -> Tool:
        """基于三周期的行业轮动策略回测"""
        def func(sector_returns: pd.DataFrame, 
                 cycle_periods: List[int] = None,
                 train_window: int = 50,
                 rebalance_freq: str = "M",
                 fee_rate: float = 0.0015,
                 top_n: int = 1) -> Dict:
            """
            基于周期三因子定价模型的行业轮动策略回测
            
            参考华泰金工研报《周期视角下的行业轮动实证分析》
            
            策略逻辑：
            1. 提取六大板块的对数同比序列
            2. 使用高斯滤波提取三周期信号（21、42、100个月）
            3. 滚动训练多元线性回归定价方程
            4. 根据预测涨跌幅排名，持有预测排名第一的板块
            
            Args:
                sector_returns: 六大板块收益率DataFrame
                cycle_periods: 三周期长度列表，默认[21, 42, 100]
                train_window: 训练窗口长度（月份），默认50
                rebalance_freq: 调仓频率，"W"-周，"M"-月
                fee_rate: 单边手续费率，默认千分之1.5
                top_n: 每期持有的板块数量，默认1
            
            Returns:
                回测结果
            """
            try:
                from scipy.fft import fft, fftfreq
                from sklearn.linear_model import LinearRegression
                
                if cycle_periods is None:
                    cycle_periods = [21, 42, 100]
                
                # 计算对数同比
                log_returns = np.log(1 + sector_returns)
                log_price = log_returns.cumsum()
                log_yoy = log_price.diff(12)  # 12个月同比
                
                # 重采样到月频
                if rebalance_freq == "M":
                    log_yoy_monthly = log_yoy.resample('M').last()
                    returns_monthly = sector_returns.resample('M').apply(lambda x: (1+x).prod()-1)
                else:
                    log_yoy_monthly = log_yoy
                    returns_monthly = sector_returns
                
                # 提取各板块的三周期信号并预测
                sectors = log_yoy_monthly.columns.tolist()
                predictions = pd.DataFrame(index=log_yoy_monthly.index, columns=sectors)
                
                for sector in sectors:
                    series = log_yoy_monthly[sector].dropna()
                    
                    # 滚动预测
                    pred_list = []
                    dates = []
                    
                    for i in range(train_window, len(series)):
                        train_start = i - train_window
                        train_end = i
                        
                        train_data = series.iloc[train_start:train_end]
                        
                        # 提取三周期信号
                        cycle_signals = {}
                        for period in cycle_periods:
                            # 高斯滤波
                            n = len(train_data)
                            fft_length = 4096
                            padded = np.zeros(fft_length)
                            padded[:n] = train_data.values
                            
                            fft_result = fft(padded)
                            freqs = fftfreq(fft_length)
                            target_freq = 1.0 / period
                            
                            alpha = 10.0
                            gaussian_filter = np.exp(-((np.abs(freqs) - target_freq) ** 2) / (alpha ** 2))
                            filtered_fft = fft_result * gaussian_filter
                            ifft_result = np.fft.ifft(filtered_fft)
                            cycle_signal = np.real(ifft_result[:n])
                            
                            cycle_signals[f"cycle_{period}"] = cycle_signal
                        
                        # 多元线性回归
                        X = pd.DataFrame(cycle_signals)
                        y = train_data.values
                        
                        model = LinearRegression()
                        model.fit(X, y)
                        
                        # 预测下一期
                        X_next = pd.DataFrame({
                            f"cycle_{p}": [cycle_signals[f"cycle_{p}"][-1]] 
                            for p in cycle_periods
                        })
                        pred = model.predict(X_next)[0]
                        
                        pred_list.append(pred)
                        dates.append(series.index[train_end])
                    
                    # 填充预测值
                    predictions.loc[dates, sector] = pred_list
                
                predictions = predictions.dropna()
                
                # 策略回测
                # 每月最后一个交易日，持有预测排名第一的板块
                rebalance_dates = predictions.index
                
                nav = pd.Series(1.0, index=[returns_monthly.index[0]])
                selected_sectors = []
                
                for i in range(len(rebalance_dates) - 1):
                    current_date = rebalance_dates[i]
                    next_date = rebalance_dates[i + 1]
                    
                    # 获取当前预测值
                    pred = predictions.loc[current_date]
                    
                    # 按预测值排序，选择top_n
                    selected = pred.sort_values(ascending=False).head(top_n).index.tolist()
                    selected_sectors.append({
                        "date": current_date,
                        "selected": selected,
                        "predictions": pred[selected].to_dict()
                    })
                    
                    # 计算持仓收益（等权）
                    period_return = returns_monthly.loc[next_date, selected].mean()
                    period_return = period_return * (1 - 2 * fee_rate)  # 扣除双边手续费
                    
                    last_nav = nav.iloc[-1]
                    new_nav = last_nav * (1 + period_return)
                    nav[next_date] = new_nav
                
                nav = nav.fillna(method='ffill')
                
                # 计算策略收益
                strategy_returns = nav.pct_change().dropna()
                
                # 计算业绩指标
                metrics = BacktestToolSet._calculate_metrics(strategy_returns)
                
                # 计算相对基准的表现
                benchmark = returns_monthly.mean(axis=1)  # 等权基准
                benchmark_nav = (1 + benchmark).cumprod()
                benchmark_nav = benchmark_nav.reindex(nav.index).fillna(method='ffill')
                
                excess_returns = strategy_returns - benchmark.reindex(strategy_returns.index).fillna(0)
                
                return {
                    "nav": nav,
                    "benchmark_nav": benchmark_nav,
                    "strategy_returns": strategy_returns,
                    "excess_returns": excess_returns,
                    "metrics": metrics,
                    "selected_sectors": selected_sectors,
                    "predictions": predictions,
                    "parameters": {
                        "cycle_periods": cycle_periods,
                        "train_window": train_window,
                        "fee_rate": fee_rate,
                        "top_n": top_n
                    }
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="cycle_based_sector_rotation_backtest",
            description="基于周期三因子定价模型的行业轮动策略回测（华泰金工研报方法）",
            category="backtest",
            parameters={
                "sector_returns": create_param_schema("object", "六大板块收益率DataFrame", True),
                "cycle_periods": create_param_schema("array", "三周期长度列表", False, [21, 42, 100]),
                "train_window": create_param_schema("integer", "训练窗口长度", False, 50),
                "rebalance_freq": create_param_schema("string", "调仓频率", False, "M", ["W", "M"]),
                "fee_rate": create_param_schema("number", "单边手续费率", False, 0.0015),
                "top_n": create_param_schema("integer", "持有板块数量", False, 1)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def three_cycle_backtest() -> Tool:
        """三周期投资时钟回测"""
        def func(sector_returns: pd.DataFrame,
                 cycle_states: pd.DataFrame,
                 rebalance_freq: str = "M",
                 fee_rate: float = 0.0015) -> Dict:
            """
            基于三周期投资时钟的行业轮动回测
            
            根据库兹涅茨、朱格拉、基钦周期的不同阶段配置相应板块
            
            Args:
                sector_returns: 六大板块收益率DataFrame
                cycle_states: 周期状态DataFrame，包含kuznets、juglar、kitchin三列
                rebalance_freq: 调仓频率
                fee_rate: 单边手续费率
            
            Returns:
                回测结果
            """
            try:
                # 对齐数据
                aligned_data = sector_returns.join(cycle_states, how='inner')
                
                # 投资时钟配置规则
                def get_sectors_by_clock(kuznets, juglar, kitchin):
                    """根据投资时钟获取推荐板块"""
                    sectors = []
                    
                    # 库兹涅茨周期配置
                    if kuznets == "上行":
                        sectors.extend(["周期上游", "周期中游", "大金融"])
                    else:
                        sectors.extend(["消费", "成长"])
                    
                    # 基钦周期配置
                    if kitchin in ["上升期一", "上升期二"]:
                        sectors.extend(["周期上游", "大金融"])
                    elif kitchin == "下降期":
                        sectors.extend(["消费"])
                    
                    # 去重并返回
                    return list(set(sectors))
                
                # 回测
                nav = pd.Series(1.0, index=[aligned_data.index[0]])
                selected_history = []
                
                # 按月调仓
                monthly_data = aligned_data.resample('M').last()
                
                for i in range(len(monthly_data) - 1):
                    current_date = monthly_data.index[i]
                    next_date = monthly_data.index[i + 1]
                    
                    row = monthly_data.loc[current_date]
                    
                    # 获取当前周期状态
                    kuznets = row.get('kuznets', '上行')
                    juglar = row.get('juglar', '下行')
                    kitchin = row.get('kitchin', '上升期一')
                    
                    # 根据投资时钟选择板块
                    selected_sectors = get_sectors_by_clock(kuznets, juglar, kitchin)
                    
                    # 计算下月收益
                    next_row = aligned_data.loc[next_date]
                    period_return = next_row[selected_sectors].mean()
                    period_return = period_return * (1 - 2 * fee_rate)
                    
                    last_nav = nav.iloc[-1]
                    new_nav = last_nav * (1 + period_return)
                    nav[next_date] = new_nav
                    
                    selected_history.append({
                        "date": current_date,
                        "kuznets": kuznets,
                        "juglar": juglar,
                        "kitchin": kitchin,
                        "selected_sectors": selected_sectors,
                        "return": period_return
                    })
                
                nav = nav.fillna(method='ffill')
                strategy_returns = nav.pct_change().dropna()
                metrics = BacktestToolSet._calculate_metrics(strategy_returns)
                
                return {
                    "nav": nav,
                    "strategy_returns": strategy_returns,
                    "metrics": metrics,
                    "selected_history": selected_history,
                    "parameters": {
                        "fee_rate": fee_rate
                    }
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="three_cycle_backtest",
            description="基于三周期投资时钟的行业轮动回测",
            category="backtest",
            parameters={
                "sector_returns": create_param_schema("object", "六大板块收益率DataFrame", True),
                "cycle_states": create_param_schema("object", "周期状态DataFrame", True),
                "rebalance_freq": create_param_schema("string", "调仓频率", False, "M", ["W", "M"]),
                "fee_rate": create_param_schema("number", "单边手续费率", False, 0.0015)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
