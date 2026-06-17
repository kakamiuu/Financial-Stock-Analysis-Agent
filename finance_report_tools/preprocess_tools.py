"""
数据预处理工具模块

提供金融数据预处理相关的工具函数，包括去极值、标准化、中心化、
处理多重共线性等华泰金工研报中的数据处理方法。
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from scipy import stats
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from .tool_registry import Tool, ToolMetadata, create_param_schema


class PreprocessToolSet:
    """数据预处理工具集"""
    
    @staticmethod
    def register(registry):
        """注册所有预处理工具"""
        registry.register(PreprocessToolSet.winsorize())
        registry.register(PreprocessToolSet.standardize())
        registry.register(PreprocessToolSet.normalize())
        registry.register(PreprocessToolSet.fill_missing())
        registry.register(PreprocessToolSet.calculate_returns())
        registry.register(PreprocessToolSet.resample_frequency())
        registry.register(PreprocessToolSet.remove_outliers())
        registry.register(PreprocessToolSet.calculate_vif())
        registry.register(PreprocessToolSet.pca_transform())
    
    @staticmethod
    def winsorize() -> Tool:
        """去极值处理（中位数去极值法）"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 n: float = 3.0, method: str = "mad") -> Dict:
            """
            中位数去极值法（华泰金工研报中使用的方法）
            
            公式:
            x̃ = { x_M + n * D_MAD, if x_i > x_M + n * D_MAD
                { x_M - n * D_MAD, if x_i < x_M - n * D_MAD
                { x_i,            otherwise
            
            其中:
            x_M: 序列中位数
            D_MAD: 序列 |x_i - x_M| 的中位数
            
            Args:
                data: 输入数据DataFrame
                columns: 需要处理的列，None表示所有数值列
                n: 去极值倍数，默认3.0
                method: 去极值方法，"mad"-中位数绝对偏差法，"std"-标准差法
            
            Returns:
                处理后的数据
            """
            try:
                df = data.copy()
                
                # 确定要处理的列
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                result_df = df.copy()
                stats_info = {}
                
                for col in columns:
                    if col not in df.columns:
                        continue
                    
                    series = df[col].dropna()
                    
                    if method == "mad":
                        # 中位数去极值法（华泰金工方法）
                        median = series.median()
                        mad = (series - median).abs().median()
                        upper_bound = median + n * mad
                        lower_bound = median - n * mad
                    else:
                        # 标准差法
                        mean = series.mean()
                        std = series.std()
                        upper_bound = mean + n * std
                        lower_bound = mean - n * std
                    
                    # 截断处理
                    original_count = series.count()
                    result_df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                    clipped_count = (df[col] > upper_bound).sum() + (df[col] < lower_bound).sum()
                    
                    stats_info[col] = {
                        "median": float(median) if method == "mad" else float(mean),
                        "mad" if method == "mad" else "std": float(mad) if method == "mad" else float(std),
                        "upper_bound": float(upper_bound),
                        "lower_bound": float(lower_bound),
                        "clipped_ratio": float(clipped_count / original_count) if original_count > 0 else 0
                    }
                
                return {
                    "data": result_df,
                    "columns_processed": columns,
                    "method": method,
                    "n": n,
                    "stats": stats_info
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="winsorize",
            description="中位数去极值法，华泰金工研报中使用的数据预处理方法",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要处理的列名列表", False),
                "n": create_param_schema("number", "去极值倍数", False, 3.0),
                "method": create_param_schema("string", "去极值方法", False, "mad", ["mad", "std"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def standardize() -> Tool:
        """标准化处理（中心化和标准化）"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 method: str = "zscore") -> Dict:
            """
            数据标准化处理
            
            Z-Score标准化:
            x̃ = (x - μ) / σ
            
            Args:
                data: 输入数据
                columns: 需要处理的列
                method: 标准化方法，"zscore"-Z分数，"minmax"-Min-Max归一化
            
            Returns:
                标准化后的数据
            """
            try:
                df = data.copy()
                
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                result_df = df.copy()
                stats_info = {}
                
                for col in columns:
                    if col not in df.columns:
                        continue
                    
                    series = df[col].dropna()
                    
                    if method == "zscore":
                        mean = series.mean()
                        std = series.std()
                        if std != 0:
                            result_df[col] = (df[col] - mean) / std
                        else:
                            result_df[col] = 0
                        
                        stats_info[col] = {
                            "mean": float(mean),
                            "std": float(std),
                            "method": "zscore"
                        }
                    elif method == "minmax":
                        min_val = series.min()
                        max_val = series.max()
                        if max_val != min_val:
                            result_df[col] = (df[col] - min_val) / (max_val - min_val)
                        else:
                            result_df[col] = 0
                        
                        stats_info[col] = {
                            "min": float(min_val),
                            "max": float(max_val),
                            "method": "minmax"
                        }
                
                return {
                    "data": result_df,
                    "columns_processed": columns,
                    "method": method,
                    "stats": stats_info
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="standardize",
            description="数据标准化处理，包括Z-Score标准化和Min-Max归一化",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要处理的列名列表", False),
                "method": create_param_schema("string", "标准化方法", False, "zscore", ["zscore", "minmax"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def normalize() -> Tool:
        """中心化（去均值）"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict:
            """
            数据中心化处理
            
            x̃ = x - μ
            
            Args:
                data: 输入数据
                columns: 需要处理的列
            
            Returns:
                中心化后的数据
            """
            try:
                df = data.copy()
                
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                result_df = df.copy()
                stats_info = {}
                
                for col in columns:
                    if col not in df.columns:
                        continue
                    
                    mean = df[col].mean()
                    result_df[col] = df[col] - mean
                    
                    stats_info[col] = {
                        "original_mean": float(mean),
                        "new_mean": float(result_df[col].mean())
                    }
                
                return {
                    "data": result_df,
                    "columns_processed": columns,
                    "stats": stats_info
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="normalize",
            description="数据中心化处理（去均值）",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要处理的列名列表", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def fill_missing() -> Tool:
        """缺失值填充"""
        def func(data: pd.DataFrame, method: str = "forward",
                 fill_value: Optional[float] = None) -> Dict:
            """
            缺失值填充
            
            Args:
                data: 输入数据
                method: 填充方法，"forward"-前向填充，"backward"-后向填充，
                       "mean"-均值填充，"median"-中位数填充，"constant"-固定值填充
                fill_value: 固定填充值（method为constant时使用）
            
            Returns:
                填充后的数据
            """
            try:
                df = data.copy()
                missing_stats = df.isnull().sum().to_dict()
                
                if method == "forward":
                    df = df.fillna(method="ffill")
                elif method == "backward":
                    df = df.fillna(method="bfill")
                elif method == "mean":
                    df = df.fillna(df.mean())
                elif method == "median":
                    df = df.fillna(df.median())
                elif method == "constant":
                    df = df.fillna(fill_value)
                elif method == "interpolate":
                    df = df.interpolate(method="linear")
                
                remaining_missing = df.isnull().sum().sum()
                
                return {
                    "data": df,
                    "method": method,
                    "original_missing": missing_stats,
                    "remaining_missing": int(remaining_missing)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="fill_missing",
            description="缺失值填充处理",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "method": create_param_schema("string", "填充方法", False, "forward",
                                            ["forward", "backward", "mean", "median", "constant", "interpolate"]),
                "fill_value": create_param_schema("number", "固定填充值", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def calculate_returns() -> Tool:
        """计算收益率"""
        def func(data: pd.DataFrame, price_col: str = "close",
                 method: str = "log", periods: int = 1) -> Dict:
            """
            计算收益率序列
            
            Args:
                data: 输入数据，包含价格列
                price_col: 价格列名
                method: 计算方法，"log"-对数收益率，"simple"-简单收益率
                periods: 计算周期
            
            Returns:
                包含收益率的数据
            """
            try:
                df = data.copy()
                
                if method == "log":
                    # 对数收益率: ln(Pt / Pt-1)
                    df['return'] = np.log(df[price_col] / df[price_col].shift(periods))
                else:
                    # 简单收益率: (Pt - Pt-1) / Pt-1
                    df['return'] = df[price_col].pct_change(periods)
                
                return {
                    "data": df,
                    "returns": df['return'].dropna(),
                    "return_col": "return",
                    "method": method,
                    "periods": periods,
                    "stats": {
                        "mean": float(df['return'].mean()),
                        "std": float(df['return'].std()),
                        "min": float(df['return'].min()),
                        "max": float(df['return'].max()),
                        "annualized_return": float(df['return'].mean() * 252),
                        "annualized_volatility": float(df['return'].std() * np.sqrt(252))
                    }
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="calculate_returns",
            description="计算收益率序列，支持对数收益率和简单收益率",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "price_col": create_param_schema("string", "价格列名", False, "close"),
                "method": create_param_schema("string", "计算方法", False, "log", ["log", "simple"]),
                "periods": create_param_schema("integer", "计算周期", False, 1)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def resample_frequency() -> Tool:
        """重采样频率转换"""
        def func(data: pd.DataFrame, freq: str = "W",
                 price_cols: List[str] = ["open", "high", "low", "close"],
                 volume_col: str = "volume") -> Dict:
            """
            时间序列频率转换
            
            Args:
                data: 输入数据，索引为日期
                freq: 目标频率，"D"-日，"W"-周，"M"-月，"Q"-季度，"Y"-年
                price_cols: 价格列名列表
                volume_col: 成交量列名
            
            Returns:
                转换频率后的数据
            """
            try:
                df = data.copy()
                
                # 确保索引为datetime类型
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)
                
                # 定义聚合规则
                agg_dict = {}
                if "open" in price_cols and "open" in df.columns:
                    agg_dict["open"] = "first"
                if "high" in price_cols and "high" in df.columns:
                    agg_dict["high"] = "max"
                if "low" in price_cols and "low" in df.columns:
                    agg_dict["low"] = "min"
                if "close" in price_cols and "close" in df.columns:
                    agg_dict["close"] = "last"
                if volume_col in df.columns:
                    agg_dict[volume_col] = "sum"
                
                result_df = df.resample(freq).agg(agg_dict).dropna()
                
                return {
                    "data": result_df,
                    "original_freq": "D",
                    "target_freq": freq,
                    "original_count": len(df),
                    "new_count": len(result_df)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="resample_frequency",
            description="时间序列频率转换，如日频转周频、月频等",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "freq": create_param_schema("string", "目标频率", False, "W",
                                          ["D", "W", "M", "Q", "Y"]),
                "price_cols": create_param_schema("array", "价格列名列表", False, ["open", "high", "low", "close"]),
                "volume_col": create_param_schema("string", "成交量列名", False, "volume")
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def remove_outliers() -> Tool:
        """异常值检测与删除"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 method: str = "iqr", threshold: float = 1.5) -> Dict:
            """
            异常值检测与删除
            
            Args:
                data: 输入数据
                columns: 需要处理的列
                method: 检测方法，"iqr"-四分位距法，"zscore"-Z分数法
                threshold: 阈值
            
            Returns:
                处理后的数据
            """
            try:
                df = data.copy()
                
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                original_count = len(df)
                mask = pd.Series([True] * len(df), index=df.index)
                outlier_stats = {}
                
                for col in columns:
                    if col not in df.columns:
                        continue
                    
                    if method == "iqr":
                        Q1 = df[col].quantile(0.25)
                        Q3 = df[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower = Q1 - threshold * IQR
                        upper = Q3 + threshold * IQR
                        col_mask = (df[col] >= lower) & (df[col] <= upper)
                    else:  # zscore
                        z_scores = np.abs(stats.zscore(df[col].dropna()))
                        col_mask = z_scores < threshold
                        col_mask = col_mask.reindex(df.index, fill_value=False)
                    
                    outlier_count = (~col_mask).sum()
                    outlier_stats[col] = {
                        "outliers": int(outlier_count),
                        "outlier_ratio": float(outlier_count / len(df))
                    }
                    mask = mask & col_mask
                
                result_df = df[mask]
                
                return {
                    "data": result_df,
                    "original_count": original_count,
                    "removed_count": original_count - len(result_df),
                    "remaining_count": len(result_df),
                    "outlier_stats": outlier_stats
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="remove_outliers",
            description="异常值检测与删除",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要处理的列名列表", False),
                "method": create_param_schema("string", "检测方法", False, "iqr", ["iqr", "zscore"]),
                "threshold": create_param_schema("number", "阈值", False, 1.5)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def calculate_vif() -> Tool:
        """计算方差膨胀因子(VIF)"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict:
            """
            计算方差膨胀因子（华泰金工研报中用于检测多重共线性）
            
            VIF = 1 / (1 - R²)
            
            判断标准:
            - VIF < 10: 不存在多重共线性
            - 10 <= VIF < 100: 较强的多重共线性
            - VIF >= 100: 严重的多重共线性
            
            Args:
                data: 输入数据
                columns: 需要计算的列
            
            Returns:
                VIF分析结果
            """
            try:
                df = data.copy()
                
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                # 去除缺失值
                df_clean = df[columns].dropna()
                
                # 计算VIF
                vif_data = pd.DataFrame()
                vif_data["Variable"] = columns
                vif_data["VIF"] = [variance_inflation_factor(df_clean.values, i) 
                                  for i in range(len(columns))]
                
                # 判断共线性程度
                vif_data["Collinearity"] = vif_data["VIF"].apply(
                    lambda x: "严重" if x >= 100 else ("较强" if x >= 10 else "无")
                )
                
                return {
                    "vif_data": vif_data,
                    "max_vif": float(vif_data["VIF"].max()),
                    "mean_vif": float(vif_data["VIF"].mean()),
                    "high_collinearity_vars": vif_data[vif_data["VIF"] >= 10]["Variable"].tolist(),
                    "interpretation": "VIF<10无共线性，10<=VIF<100较强共线性，VIF>=100严重共线性"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="calculate_vif",
            description="计算方差膨胀因子(VIF)，用于检测多重共线性（华泰金工研报方法）",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要计算的列名列表", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def pca_transform() -> Tool:
        """主成分分析变换"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 n_components: Optional[int] = None,
                 variance_threshold: float = 0.95) -> Dict:
            """
            主成分分析（PCA）变换
            
            Args:
                data: 输入数据
                columns: 需要变换的列
                n_components: 保留的主成分个数，None则根据variance_threshold自动确定
                variance_threshold: 累计方差贡献率阈值
            
            Returns:
                PCA变换结果
            """
            try:
                from sklearn.decomposition import PCA
                
                df = data.copy()
                
                if isinstance(df, pd.Series):
                    df = df.to_frame()
                if columns is None:
                    columns = df.select_dtypes(include=[np.number]).columns.tolist()
                
                X = df[columns].dropna()
                
                # 标准化
                X_scaled = StandardScaler().fit_transform(X)
                
                # 先拟合全量PCA来确定组件数
                pca_full = PCA()
                pca_full.fit(X_scaled)
                
                # 确定主成分个数
                if n_components is None:
                    cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
                    n_components = np.argmax(cumsum_var >= variance_threshold) + 1
                
                # 使用确定的主成分个数重新拟合
                pca = PCA(n_components=n_components)
                X_pca = pca.fit_transform(X_scaled)
                
                # 构建结果DataFrame
                pca_columns = [f"PC{i+1}" for i in range(n_components)]
                pca_df = pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
                
                # 成分载荷矩阵
                loadings = pd.DataFrame(
                    pca.components_.T,
                    columns=pca_columns,
                    index=columns
                )
                
                return {
                    "data": pca_df,
                    "loadings": loadings,
                    "n_components": n_components,
                    "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                    "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_).tolist(),
                    "eigenvalues": pca.explained_variance_.tolist()
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="pca_transform",
            description="主成分分析(PCA)变换，用于降维和处理多重共线性",
            category="preprocess",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要变换的列名列表", False),
                "n_components": create_param_schema("integer", "主成分个数", False),
                "variance_threshold": create_param_schema("number", "累计方差贡献率阈值", False, 0.95)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
