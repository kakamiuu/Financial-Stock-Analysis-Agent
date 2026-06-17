"""
周期分析工具模块

基于华泰金工研报《周期视角下的行业轮动实证分析》和《2018中国与全球市场的机会、风险》
实现三周期模型（基钦周期42个月、朱格拉周期100个月、库兹涅茨周期200个月）的分析工具
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt
from sklearn.linear_model import LinearRegression
import warnings

from .tool_registry import Tool, ToolMetadata, create_param_schema


class CycleAnalysisToolSet:
    """周期分析工具集 - 华泰金工三周期模型"""
    
    # 三周期长度定义（月份）
    KITCHIN_CYCLE = 21  # 短周期（基钦周期的一半）
    JUGLAR_CYCLE = 42   # 中短周期（基钦周期）
    KUZNETS_CYCLE = 100 # 中长周期（朱格拉周期）
    LONG_CYCLE = 200    # 长周期（库兹涅茨周期）
    
    # 六大板块定义
    SIX_SECTORS = {
        "周期上游": ["有色金属", "采掘"],
        "周期中游": ["交通运输", "化工", "公用事业", "钢铁"],
        "周期下游": ["汽车", "建筑装饰", "建筑材料", "机械设备"],
        "大金融": ["银行", "非银金融", "房地产"],
        "消费": ["休闲服务", "纺织服装", "家用电器", "农林牧渔", 
                "轻工制造", "商业贸易", "食品饮料", "医药生物"],
        "成长": ["传媒", "电子", "计算机", "通信", "电气设备"]
    }
    
    @staticmethod
    def register(registry):
        """注册所有周期分析工具"""
        registry.register(CycleAnalysisToolSet.log_yoy_transform())
        registry.register(CycleAnalysisToolSet.gaussian_filter())
        registry.register(CycleAnalysisToolSet.fourier_transform())
        registry.register(CycleAnalysisToolSet.three_cycle_regression())
        registry.register(CycleAnalysisToolSet.cycle_phase_analysis())
        registry.register(CycleAnalysisToolSet.sector_rotation_clock())
        registry.register(CycleAnalysisToolSet.z_domain_analysis())
        registry.register(CycleAnalysisToolSet.train_window_analysis())
        registry.register(CycleAnalysisToolSet.six_sector_clustering())
    
    @staticmethod
    def log_yoy_transform() -> Tool:
        """对数同比变换"""
        def func(data: pd.DataFrame, periods: int = 12) -> pd.DataFrame:
            """
            对数同比变换 - 消除趋势项，凸显周期波动
            
            Args:
                data: 输入价格数据DataFrame
                periods: 同比周期数，默认为12（月度数据）
            
            Returns:
                对数同比序列
            """
            try:
                # 对数变换
                log_data = np.log(data)
                # 同比差分
                yoy = log_data.diff(periods)
                return yoy
            except Exception as e:
                return pd.DataFrame({"error": [str(e)]})
        
        metadata = ToolMetadata(
            name="log_yoy_transform",
            description="对数同比变换，消除趋势项，凸显周期波动特征",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "输入价格数据DataFrame", True),
                "periods": create_param_schema("number", "同比周期数", False, 12)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def gaussian_filter() -> Tool:
        """高斯滤波器 - 提取特定周期成分"""
        def func(data: pd.Series, cycle_length: int, 
                 alpha: float = 10.0, fft_length: int = 4096) -> pd.Series:
            """
            高斯滤波提取特定周期信号
            
            参考华泰金工研报参数设置：
            - 高斯滤波器衰减系数 α = 10
            - 傅里叶变换长度 = 4096（补零提升频域分辨率）
            
            Args:
                data: 输入对数同比序列
                cycle_length: 目标周期长度（月份）
                alpha: 高斯滤波器衰减系数
                fft_length: 傅里叶变换长度（补零后）
            
            Returns:
                滤波后的周期信号
            """
            try:
                # 去除NaN
                series = data.dropna()
                n = len(series)
                
                # 补零至fft_length
                padded = np.zeros(fft_length)
                padded[:n] = series.values
                
                # 傅里叶变换
                fft_result = fft(padded)
                freqs = fftfreq(fft_length)
                
                # 计算目标频率
                target_freq = 1.0 / cycle_length
                
                # 高斯滤波器频域响应
                # H(f) = exp(-(f - fm)^2 / alpha^2)
                gaussian_filter = np.exp(-((np.abs(freqs) - target_freq) ** 2) / (alpha ** 2))
                
                # 应用滤波器
                filtered_fft = fft_result * gaussian_filter
                
                # 逆傅里叶变换
                ifft_result = np.fft.ifft(filtered_fft)
                
                # 取实部并截取有效部分
                filtered_signal = np.real(ifft_result[:n])
                
                return pd.Series(filtered_signal, index=series.index)
                
            except Exception as e:
                return pd.Series([str(e)])
        
        metadata = ToolMetadata(
            name="gaussian_filter",
            description="高斯滤波器提取特定周期信号，支持自定义衰减系数和变换长度",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "输入对数同比序列", True),
                "cycle_length": create_param_schema("number", "目标周期长度（月份）", True),
                "alpha": create_param_schema("number", "衰减系数", False, 10.0),
                "fft_length": create_param_schema("number", "傅里叶变换长度", False, 4096)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def fourier_transform() -> Tool:
        """傅里叶变换频谱分析"""
        def func(data: pd.Series, fft_length: int = 4096) -> Dict:
            """
            傅里叶变换频谱分析
            
            用于识别数据中的显著周期成分
            
            Args:
                data: 输入序列
                fft_length: 傅里叶变换长度（补零提升分辨率）
            
            Returns:
                频谱分析结果
            """
            try:
                series = data.dropna()
                n = len(series)
                
                # 补零
                padded = np.zeros(fft_length)
                padded[:n] = series.values
                
                # 傅里叶变换
                fft_result = fft(padded)
                
                # 计算频率和周期
                freqs = fftfreq(fft_length)
                periods = 1.0 / (np.abs(freqs) + 1e-10)  # 避免除以0
                
                # 计算功率谱
                power = np.abs(fft_result) ** 2
                
                # 只取正频率部分
                positive_freqs = freqs[:fft_length//2]
                positive_periods = periods[:fft_length//2]
                positive_power = power[:fft_length//2]
                
                # 找出主要周期（排除直流分量和极短周期）
                valid_idx = (positive_periods > 5) & (positive_periods < 500)
                valid_periods = positive_periods[valid_idx]
                valid_power = positive_power[valid_idx]
                
                # 找出前5个显著周期
                peak_indices = np.argsort(valid_power)[-5:][::-1]
                dominant_cycles = [
                    {
                        "period": float(valid_periods[i]),
                        "power": float(valid_power[i]),
                        "normalized_power": float(valid_power[i] / valid_power.sum())
                    }
                    for i in peak_indices
                ]
                
                return {
                    "periods": positive_periods.tolist(),
                    "power": positive_power.tolist(),
                    "dominant_cycles": dominant_cycles,
                    "fft_length": fft_length,
                    "sample_length": n
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="fourier_transform",
            description="傅里叶变换频谱分析，识别数据中的显著周期成分",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "输入序列", True),
                "fft_length": create_param_schema("number", "傅里叶变换长度", False, 4096)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def three_cycle_regression() -> Tool:
        """周期三因子回归定价模型"""
        def func(data: pd.DataFrame, target_col: str,
                 cycle_periods: List[int] = None,
                 train_window: int = 50,
                 alpha: float = 10.0) -> Dict:
            """
            周期三因子回归定价模型
            
            基于华泰金工研报方法：
            y = β0 + β1*x1 + β2*x2 + β3*x3 + ε
            其中x1, x2, x3分别为三个周期的高斯滤波结果
            
            Args:
                data: 输入数据（对数同比序列）
                target_col: 目标列名
                cycle_periods: 三周期长度列表，默认为[21, 42, 100]
                train_window: 训练窗口长度（月份），默认50
                alpha: 高斯滤波衰减系数
            
            Returns:
                回归分析结果
            """
            try:
                if cycle_periods is None:
                    cycle_periods = [21, 42, 100]  # 默认三周期
                
                series = data[target_col].dropna()
                
                # 提取三个周期信号
                cycle_signals = {}
                for period in cycle_periods:
                    cycle_signal = CycleAnalysisToolSet._gaussian_filter_impl(
                        series, period, alpha
                    )
                    cycle_signals[f"cycle_{period}"] = cycle_signal
                
                # 构建回归数据
                X_data = pd.DataFrame(cycle_signals)
                y_data = series.loc[X_data.index]
                
                # 使用训练窗口进行滚动回归
                results_list = []
                
                for i in range(train_window, len(X_data)):
                    train_start = i - train_window
                    train_end = i
                    
                    X_train = X_data.iloc[train_start:train_end]
                    y_train = y_data.iloc[train_start:train_end]
                    
                    # 线性回归
                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    
                    # 预测下一期
                    X_next = X_data.iloc[train_end:train_end+1]
                    if len(X_next) > 0:
                        y_pred = model.predict(X_next)[0]
                        
                        results_list.append({
                            "date": X_data.index[train_end],
                            "actual": y_data.iloc[train_end],
                            "predicted": y_pred,
                            "residual": y_data.iloc[train_end] - y_pred
                        })
                
                results_df = pd.DataFrame(results_list)
                
                # 计算拟合优度
                if len(results_df) > 0:
                    ss_res = (results_df["residual"] ** 2).sum()
                    ss_tot = ((results_df["actual"] - results_df["actual"].mean()) ** 2).sum()
                    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                else:
                    r_squared = 0
                
                return {
                    "cycle_periods": cycle_periods,
                    "train_window": train_window,
                    "r_squared": r_squared,
                    "results": results_df,
                    "cycle_signals": pd.DataFrame(cycle_signals),
                    "coefficients": {
                        f"cycle_{p}": model.coef_[i] 
                        for i, p in enumerate(cycle_periods)
                    } if 'model' in dir() else {}
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="three_cycle_regression",
            description="周期三因子回归定价模型，拟合和预测资产价格走势",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "输入数据", True),
                "target_col": create_param_schema("string", "目标列名", True),
                "cycle_periods": create_param_schema("array", "三周期长度列表", False, [21, 42, 100]),
                "train_window": create_param_schema("number", "训练窗口长度", False, 50),
                "alpha": create_param_schema("number", "衰减系数", False, 10.0)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def _gaussian_filter_impl(series: pd.Series, cycle_length: int, alpha: float) -> pd.Series:
        """高斯滤波实现（内部使用）"""
        n = len(series)
        fft_length = 4096
        
        # 补零
        padded = np.zeros(fft_length)
        padded[:n] = series.values
        
        # 傅里叶变换
        fft_result = fft(padded)
        freqs = fftfreq(fft_length)
        
        # 目标频率
        target_freq = 1.0 / cycle_length
        
        # 高斯滤波器
        gaussian_filter = np.exp(-((np.abs(freqs) - target_freq) ** 2) / (alpha ** 2))
        
        # 应用滤波器并逆变换
        filtered_fft = fft_result * gaussian_filter
        ifft_result = np.fft.ifft(filtered_fft)
        
        return pd.Series(np.real(ifft_result[:n]), index=series.index)
    
    @staticmethod
    def cycle_phase_analysis() -> Tool:
        """周期相位分析"""
        def func(data: pd.DataFrame, cycle_periods: List[int] = None,
                 train_window: int = 50) -> Dict:
            """
            分析各板块在不同周期上的相位关系
            
            用于识别板块间的领先滞后关系
            
            Args:
                data: 六大板块对数同比数据
                cycle_periods: 周期长度列表
                train_window: 训练窗口
            
            Returns:
                相位分析结果
            """
            try:
                if cycle_periods is None:
                    cycle_periods = [21, 42, 100]
                
                sectors = data.columns.tolist()
                phase_results = {}
                
                for period in cycle_periods:
                    phase_data = {}
                    
                    for sector in sectors:
                        series = data[sector].dropna()
                        if len(series) < train_window:
                            continue
                        
                        # 提取周期信号
                        cycle_signal = CycleAnalysisToolSet._gaussian_filter_impl(
                            series, period, 10.0
                        )
                        
                        # 计算当前相位（使用最近一个周期的位置）
                        recent_signal = cycle_signal.dropna().tail(period)
                        if len(recent_signal) > 0:
                            # 计算相位角度（0-360度）
                            phase_angle = (len(recent_signal) / period) * 360
                            phase_data[sector] = {
                                "phase_angle": phase_angle,
                                "amplitude": recent_signal.std(),
                                "current_value": cycle_signal.iloc[-1] if not pd.isna(cycle_signal.iloc[-1]) else 0
                            }
                    
                    phase_results[f"cycle_{period}"] = phase_data
                
                return {
                    "phase_analysis": phase_results,
                    "cycle_periods": cycle_periods,
                    "sectors": sectors
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="cycle_phase_analysis",
            description="分析各板块在不同周期上的相位关系，识别领先滞后关系",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "六大板块对数同比数据", True),
                "cycle_periods": create_param_schema("array", "周期长度列表", False, [21, 42, 100]),
                "train_window": create_param_schema("number", "训练窗口", False, 50)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def sector_rotation_clock() -> Tool:
        """投资时钟 - 三周期视角"""
        def func(current_date: str, kuznets_phase: str, juglar_phase: str, 
                kitchin_phase: str) -> Dict:
            """
            三周期投资时钟配置建议
            
            基于华泰金工研报的行业轮动规律：
            - 库兹涅茨周期：反映经济基本面长期趋势，决定投资风格
            - 朱格拉周期：反映市场估值水平
            - 基钦周期：反映市场牛熊趋势
            
            Args:
                current_date: 当前日期
                kuznets_phase: 库兹涅茨周期阶段（"上行"/"下行"）
                juglar_phase: 朱格拉周期阶段（"上行"/"下行"）
                kitchin_phase: 基钦周期阶段（"上升期一"/"回调期"/"上升期二"/"下降期"）
            
            Returns:
                配置建议
            """
            try:
                recommendations = {
                    "date": current_date,
                    "cycle_states": {
                        "kuznets_cycle": kuznets_phase,
                        "juglar_cycle": juglar_phase,
                        "kitchin_cycle": kitchin_phase
                    }
                }
                
                # 库兹涅茨周期配置建议
                if kuznets_phase == "上行":
                    kuznets_rec = {
                        "主导风格": "价值型周期股",
                        "推荐板块": ["周期上游", "周期中游", "大金融"],
                        "逻辑": "经济上行期，投资风格偏盈利驱动，业绩弹性大的周期股表现更好"
                    }
                else:
                    kuznets_rec = {
                        "主导风格": "消费与成长",
                        "推荐板块": ["消费", "成长"],
                        "逻辑": "经济下行期，投资风格偏估值驱动，防御性板块表现更好"
                    }
                
                # 朱格拉周期配置建议
                if juglar_phase == "上行":
                    juglar_rec = {
                        "市场特征": "杀估值阶段",
                        "推荐策略": "配置低估值板块，避免高估值成长股",
                        "逻辑": "利率上行，流动性收紧，估值承压"
                    }
                else:
                    juglar_rec = {
                        "市场特征": "提估值阶段",
                        "推荐策略": "高估值板块有估值修复机会",
                        "逻辑": "利率下行，流动性宽松，估值抬升"
                    }
                
                # 基钦周期配置建议
                kitchin_rec_map = {
                    "上升期一": {
                        "市场特征": "牛市第一阶段",
                        "推荐板块": ["大金融", "周期上游"],
                        "逻辑": "库兹涅茨长周期向上时配置业绩弹性大的周期股"
                    },
                    "回调期": {
                        "市场特征": "上涨中继",
                        "推荐板块": ["周期中游", "消费"],
                        "逻辑": "前期强势板块回调期也相对抗跌"
                    },
                    "上升期二": {
                        "市场特征": "牛市第二阶段，加速上涨",
                        "推荐板块": ["周期上游", "大金融", "消费"],
                        "逻辑": "指数往往在上升期一领涨板块带领下冲顶"
                    },
                    "下降期": {
                        "市场特征": "主跌行情",
                        "推荐板块": ["消费", "成长"],
                        "逻辑": "配置防御性板块，最好空仓观望"
                    }
                }
                kitchin_rec = kitchin_rec_map.get(kitchin_phase, kitchin_rec_map["上升期一"])
                
                recommendations.update({
                    "kuznets_recommendation": kuznets_rec,
                    "juglar_recommendation": juglar_rec,
                    "kitchin_recommendation": kitchin_rec,
                    "overall_recommendation": {
                        "优先配置": list(set(kuznets_rec["推荐板块"] + kitchin_rec["推荐板块"])),
                        "风险提示": "模型基于历史规律总结，有失效可能"
                    }
                })
                
                return recommendations
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="sector_rotation_clock",
            description="三周期投资时钟配置建议，基于库兹涅茨、朱格拉、基钦周期",
            category="cycle_analysis",
            parameters={
                "current_date": create_param_schema("string", "当前日期", True),
                "kuznets_phase": create_param_schema("string", "库兹涅茨周期阶段", True, None, ["上行", "下行"]),
                "juglar_phase": create_param_schema("string", "朱格拉周期阶段", True, None, ["上行", "下行"]),
                "kitchin_phase": create_param_schema("string", "基钦周期阶段", True, None, 
                                                      ["上升期一", "回调期", "上升期二", "下降期"])
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def z_domain_analysis() -> Tool:
        """Z域分析 - 幅度和相位可视化"""
        def func(data: pd.DataFrame, cycle_period: int = 42) -> Dict:
            """
            Z域分析 - 在复平面上展示各板块的相位和幅度
            
            用于可视化板块间的分化
            
            Args:
                data: 六大板块对数同比数据
                cycle_period: 分析周期
            
            Returns:
                Z域分析结果
            """
            try:
                sectors = data.columns.tolist()
                z_data = {}
                
                for sector in sectors:
                    series = data[sector].dropna()
                    if len(series) < cycle_period:
                        continue
                    
                    # 提取周期信号
                    cycle_signal = CycleAnalysisToolSet._gaussian_filter_impl(
                        series, cycle_period, 10.0
                    )
                    
                    # 获取最近一个周期的信号
                    recent = cycle_signal.tail(cycle_period).values
                    
                    # 计算幅度（标准差乘以π/2）
                    amplitude = np.std(recent) * np.pi / 2
                    
                    # 计算相位（当前在周期中的位置）
                    phase = (len(recent) / cycle_period) * 2 * np.pi
                    
                    # 转换为直角坐标
                    x = amplitude * np.cos(phase)
                    y = amplitude * np.sin(phase)
                    
                    z_data[sector] = {
                        "amplitude": float(amplitude),
                        "phase": float(phase),
                        "x": float(x),
                        "y": float(y)
                    }
                
                return {
                    "cycle_period": cycle_period,
                    "z_domain_data": z_data,
                    "sectors": list(z_data.keys())
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="z_domain_analysis",
            description="Z域分析，在复平面上展示各板块的幅度和相位分化",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "六大板块对数同比数据", True),
                "cycle_period": create_param_schema("number", "分析周期", False, 42)
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def train_window_analysis() -> Tool:
        """训练窗口长度敏感性分析"""
        def func(data: pd.Series, cycle_periods: List[int] = None,
                 window_lengths: List[int] = None) -> Dict:
            """
            分析不同训练窗口长度对模型表现的影响
            
            参考华泰金工研报：训练窗口50个月时模型表现最好
            
            Args:
                data: 对数同比序列
                cycle_periods: 周期长度列表
                window_lengths: 测试的窗口长度列表
            
            Returns:
                敏感性分析结果
            """
            try:
                if cycle_periods is None:
                    cycle_periods = [21, 42, 100]
                if window_lengths is None:
                    window_lengths = [20, 30, 40, 50, 60, 70, 80, 90, 100]
                
                series = data.dropna()
                results = {}
                
                for window in window_lengths:
                    if window >= len(series):
                        continue
                    
                    # 提取周期信号
                    cycle_signals = {}
                    for period in cycle_periods:
                        cycle_signal = CycleAnalysisToolSet._gaussian_filter_impl(
                            series, period, 10.0
                        )
                        cycle_signals[f"cycle_{period}"] = cycle_signal
                    
                    X = pd.DataFrame(cycle_signals)
                    y = series.loc[X.index]
                    
                    # 滚动回归计算拟合优度
                    predictions = []
                    actuals = []
                    
                    for i in range(window, len(X)):
                        X_train = X.iloc[i-window:i]
                        y_train = y.iloc[i-window:i]
                        X_test = X.iloc[i:i+1]
                        y_test = y.iloc[i:i+1]
                        
                        if len(X_test) > 0 and not X_test.isna().any().any():
                            model = LinearRegression()
                            model.fit(X_train, y_train)
                            pred = model.predict(X_test)[0]
                            predictions.append(pred)
                            actuals.append(y_test.values[0])
                    
                    # 计算R²
                    if len(predictions) > 0:
                        predictions = np.array(predictions)
                        actuals = np.array(actuals)
                        ss_res = ((actuals - predictions) ** 2).sum()
                        ss_tot = ((actuals - actuals.mean()) ** 2).sum()
                        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    else:
                        r_squared = 0
                    
                    results[window] = {
                        "r_squared": r_squared,
                        "n_predictions": len(predictions)
                    }
                
                # 找出最优窗口
                best_window = max(results.keys(), 
                                key=lambda k: results[k]["r_squared"])
                
                return {
                    "sensitivity_results": results,
                    "optimal_window": best_window,
                    "optimal_r_squared": results[best_window]["r_squared"],
                    "tested_windows": window_lengths
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="train_window_analysis",
            description="训练窗口长度敏感性分析，找出最优训练窗口",
            category="cycle_analysis",
            parameters={
                "data": create_param_schema("object", "对数同比序列", True),
                "cycle_periods": create_param_schema("array", "周期长度列表", False, [21, 42, 100]),
                "window_lengths": create_param_schema("array", "测试的窗口长度列表", False, 
                                                       [20, 30, 40, 50, 60, 70, 80, 90, 100])
            },
            return_type="object"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def six_sector_clustering() -> Tool:
        """六大板块聚类"""
        def func(industries: List[str]) -> Dict:
            """
            将行业聚类为六大板块
            
            六大板块定义：
            - 周期上游：有色金属、采掘
            - 周期中游：交通运输、化工、公用事业、钢铁
            - 周期下游：汽车、建筑装饰、建筑材料、机械设备
            - 大金融：银行、非银金融、房地产
            - 消费：休闲服务、纺织服装、家用电器、农林牧渔、轻工制造、商业贸易、食品饮料、医药生物
            - 成长：传媒、电子、计算机、通信、电气设备
            
            Args:
                industries: 行业名称列表
            
            Returns:
                聚类结果
            """
            try:
                result = {}
                unclassified = []
                
                for industry in industries:
                    found = False
                    for sector, sector_industries in CycleAnalysisToolSet.SIX_SECTORS.items():
                        if industry in sector_industries:
                            if sector not in result:
                                result[sector] = []
                            result[sector].append(industry)
                            found = True
                            break
                    if not found:
                        unclassified.append(industry)
                
                return {
                    "sector_mapping": result,
                    "unclassified": unclassified,
                    "sector_definitions": CycleAnalysisToolSet.SIX_SECTORS
                }
                
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="six_sector_clustering",
            description="将行业聚类为六大板块（周期上游/中游/下游、大金融、消费、成长）",
            category="cycle_analysis",
            parameters={
                "industries": create_param_schema("array", "行业名称列表", True)
            },
            return_type="object"
        )
        return Tool(func, metadata)
