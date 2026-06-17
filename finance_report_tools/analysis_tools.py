"""
统计分析工具模块

提供金融统计分析相关的工具函数，包括相关性分析、回归分析、
主成分回归、显著性检验等华泰金工研报中的统计分析方法。
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from .tool_registry import Tool, ToolMetadata, create_param_schema


class AnalysisToolSet:
    """统计分析工具集"""
    
    @staticmethod
    def register(registry):
        """注册所有分析工具"""
        registry.register(AnalysisToolSet.correlation_analysis())
        registry.register(AnalysisToolSet.regression_analysis())
        registry.register(AnalysisToolSet.stepwise_regression())
        registry.register(AnalysisToolSet.pca_regression())
        registry.register(AnalysisToolSet.significance_test())
        registry.register(AnalysisToolSet.descriptive_stats())
        registry.register(AnalysisToolSet.rolling_regression())
        registry.register(AnalysisToolSet.performance_attribution())
        registry.register(AnalysisToolSet.ct_statistic())
        registry.register(AnalysisToolSet.factor_analysis())
    
    @staticmethod
    def correlation_analysis() -> Tool:
        """相关性分析"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 method: str = "pearson") -> Dict:
            """
            计算变量间的相关性矩阵
            
            Args:
                data: 输入数据
                columns: 需要分析的列
                method: 相关类型，"pearson", "spearman", "kendall"
            
            Returns:
                相关性分析结果
            """
            try:
                if isinstance(data, pd.Series):
                    data = data.to_frame()
                if columns is None:
                    columns = data.select_dtypes(include=[np.number]).columns.tolist()
                
                df = data[columns].dropna()
                
                # 计算相关系数矩阵
                corr_matrix = df.corr(method=method)
                
                # 计算p值矩阵
                pvalue_matrix = pd.DataFrame(np.zeros((len(columns), len(columns))),
                                            columns=columns, index=columns)
                
                for i, col1 in enumerate(columns):
                    for j, col2 in enumerate(columns):
                        if i != j:
                            _, pval = stats.pearsonr(df[col1], df[col2])
                            pvalue_matrix.loc[col1, col2] = pval
                
                # 找出高度相关的变量对
                high_corr_pairs = []
                for i in range(len(columns)):
                    for j in range(i+1, len(columns)):
                        corr_val = corr_matrix.iloc[i, j]
                        if abs(corr_val) > 0.7:
                            high_corr_pairs.append({
                                "var1": columns[i],
                                "var2": columns[j],
                                "correlation": float(corr_val)
                            })
                
                return {
                    "correlation_matrix": corr_matrix,
                    "pvalue_matrix": pvalue_matrix,
                    "high_correlation_pairs": high_corr_pairs,
                    "method": method
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="correlation_analysis",
            description="计算变量间的相关性矩阵，支持Pearson、Spearman、Kendall相关",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要分析的列名列表", False),
                "method": create_param_schema("string", "相关类型", False, "pearson",
                                            ["pearson", "spearman", "kendall"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def regression_analysis() -> Tool:
        """回归分析"""
        def func(data: pd.DataFrame, y_col: str, x_cols: List[str],
                 add_constant: bool = True, robust: bool = False) -> Dict:
            """
            多元线性回归分析
            
            Args:
                data: 输入数据
                y_col: 因变量列名
                x_cols: 自变量列名列表
                add_constant: 是否添加常数项
                robust: 是否使用稳健标准误
            
            Returns:
                回归分析结果
            """
            try:
                df = data.copy()
                
                # 准备数据
                y = df[y_col].dropna()
                X = df[x_cols].loc[y.index]
                
                # 添加常数项
                if add_constant:
                    X = sm.add_constant(X)
                
                # 拟合模型
                if robust:
                    model = sm.RLM(y, X, M=sm.robust.norms.HuberT())
                else:
                    model = sm.OLS(y, X)
                
                results = model.fit()
                
                # 残差诊断
                residuals = results.resid
                
                # Durbin-Watson检验（自相关）
                dw_stat = durbin_watson(residuals)
                
                # 异方差检验（Breusch-Pagan）
                try:
                    bp_test = het_breuschpagan(residuals, X)
                    bp_pvalue = bp_test[1]
                except:
                    bp_pvalue = None
                
                # 整理回归系数
                coef_data = pd.DataFrame({
                    'coef': results.params,
                    'std_err': results.bse,
                    't_value': results.tvalues,
                    'p_value': results.pvalues,
                    'significant': results.pvalues < 0.05
                })
                
                # 添加显著性标记
                def significance_marker(p):
                    if p < 0.01:
                        return "***"
                    elif p < 0.05:
                        return "**"
                    elif p < 0.10:
                        return "*"
                    return ""
                
                coef_data['significance'] = coef_data['p_value'].apply(significance_marker)
                
                return {
                    "coefficients": coef_data,
                    "r_squared": results.rsquared,
                    "adj_r_squared": results.rsquared_adj,
                    "f_statistic": results.fvalue,
                    "f_pvalue": results.f_pvalue,
                    "aic": results.aic,
                    "bic": results.bic,
                    "durbin_watson": dw_stat,
                    "bp_pvalue": bp_pvalue,
                    "residuals": residuals,
                    "fitted_values": results.fittedvalues,
                    "model_summary": str(results.summary()),
                    "significant_vars": coef_data[coef_data['significant']].index.tolist()
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="regression_analysis",
            description="多元线性回归分析，包含显著性检验和残差诊断",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "y_col": create_param_schema("string", "因变量列名", True),
                "x_cols": create_param_schema("array", "自变量列名列表", True),
                "add_constant": create_param_schema("boolean", "是否添加常数项", False, True),
                "robust": create_param_schema("boolean", "是否使用稳健标准误", False, False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def stepwise_regression() -> Tool:
        """逐步回归分析"""
        def func(data: pd.DataFrame, y_col: str, x_cols: List[str],
                 method: str = "both", threshold_in: float = 0.05,
                 threshold_out: float = 0.10) -> Dict:
            """
            逐步回归分析（华泰金工研报中用于处理多重共线性）
            
            Args:
                data: 输入数据
                y_col: 因变量列名
                x_cols: 候选自变量列名列表
                method: 逐步方法，"forward"-向前，"backward"-向后，"both"-双向
                threshold_in: 变量进入阈值（p值）
                threshold_out: 变量剔除阈值（p值）
            
            Returns:
                逐步回归结果
            """
            try:
                df = data.copy()
                y = df[y_col]
                X = df[x_cols]
                
                selected_vars = []
                remaining_vars = x_cols.copy()
                
                if method in ["forward", "both"]:
                    # 向前选择
                    while remaining_vars:
                        best_pval = float('inf')
                        best_var = None
                        
                        for var in remaining_vars:
                            test_vars = selected_vars + [var]
                            X_test = sm.add_constant(X[test_vars])
                            model = sm.OLS(y, X_test).fit()
                            pval = model.pvalues[var]
                            
                            if pval < best_pval:
                                best_pval = pval
                                best_var = var
                        
                        if best_pval < threshold_in:
                            selected_vars.append(best_var)
                            remaining_vars.remove(best_var)
                        else:
                            break
                        
                        # 向后剔除
                        if method == "both" and len(selected_vars) > 1:
                            X_current = sm.add_constant(X[selected_vars])
                            model = sm.OLS(y, X_current).fit()
                            
                            max_pval = model.pvalues[1:].max()  # 排除常数项
                            if max_pval > threshold_out:
                                remove_var = model.pvalues[1:].idxmax()
                                selected_vars.remove(remove_var)
                                remaining_vars.append(remove_var)
                
                else:  # backward
                    selected_vars = x_cols.copy()
                    while len(selected_vars) > 0:
                        X_current = sm.add_constant(X[selected_vars])
                        model = sm.OLS(y, X_current).fit()
                        
                        max_pval = model.pvalues[1:].max()
                        if max_pval > threshold_out:
                            remove_var = model.pvalues[1:].idxmax()
                            selected_vars.remove(remove_var)
                        else:
                            break
                
                # 拟合最终模型
                X_final = sm.add_constant(X[selected_vars])
                final_model = sm.OLS(y, X_final).fit()
                
                return {
                    "selected_variables": selected_vars,
                    "excluded_variables": [v for v in x_cols if v not in selected_vars],
                    "coefficients": final_model.params.to_dict(),
                    "p_values": final_model.pvalues.to_dict(),
                    "r_squared": final_model.rsquared,
                    "adj_r_squared": final_model.rsquared_adj,
                    "aic": final_model.aic,
                    "model_summary": str(final_model.summary())
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="stepwise_regression",
            description="逐步回归分析，用于变量选择和多重共线性处理（华泰金工研报方法）",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "y_col": create_param_schema("string", "因变量列名", True),
                "x_cols": create_param_schema("array", "候选自变量列名列表", True),
                "method": create_param_schema("string", "逐步方法", False, "both",
                                            ["forward", "backward", "both"]),
                "threshold_in": create_param_schema("number", "变量进入阈值", False, 0.05),
                "threshold_out": create_param_schema("number", "变量剔除阈值", False, 0.10)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def pca_regression() -> Tool:
        """主成分回归分析"""
        def func(data: pd.DataFrame, y_col: str, x_cols: List[str],
                 n_components: Optional[int] = None,
                 variance_threshold: float = 0.95) -> Dict:
            """
            主成分回归分析（华泰金工研报中用于行业轮动策略）
            
            Args:
                data: 输入数据
                y_col: 因变量列名
                x_cols: 自变量列名列表
                n_components: 主成分个数，None则自动确定
                variance_threshold: 累计方差贡献率阈值
            
            Returns:
                主成分回归结果
            """
            try:
                df = data.copy()
                y = df[y_col].dropna()
                X = df[x_cols].loc[y.index]
                
                # 标准化
                X_scaled = (X - X.mean()) / X.std()
                
                # PCA
                pca = PCA()
                X_pca = pca.fit_transform(X_scaled)
                
                # 确定主成分个数
                cumsum_var = np.cumsum(pca.explained_variance_ratio_)
                if n_components is None:
                    n_components = np.argmax(cumsum_var >= variance_threshold) + 1
                
                # 使用前n个主成分进行回归
                X_pca_selected = X_pca[:, :n_components]
                X_pca_selected = sm.add_constant(X_pca_selected)
                
                model = sm.OLS(y, X_pca_selected).fit()
                
                # 成分载荷矩阵
                loadings = pd.DataFrame(
                    pca.components_[:n_components].T,
                    columns=[f"PC{i+1}" for i in range(n_components)],
                    index=x_cols
                )
                
                # 转换回归系数回原始变量空间
                coef_pca = model.params[1:]  # 排除常数项
                coef_original = pd.Series(
                    np.dot(pca.components_[:n_components].T, coef_pca) / X.std(),
                    index=x_cols
                )
                
                return {
                    "n_components": n_components,
                    "explained_variance_ratio": pca.explained_variance_ratio_[:n_components].tolist(),
                    "cumulative_variance_ratio": cumsum_var[:n_components].tolist(),
                    "loadings": loadings,
                    "pca_coefficients": model.params.tolist(),
                    "original_coefficients": coef_original.to_dict(),
                    "r_squared": model.rsquared,
                    "adj_r_squared": model.rsquared_adj,
                    "predicted_values": model.fittedvalues
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="pca_regression",
            description="主成分回归分析，华泰金工研报中用于行业轮动策略",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "y_col": create_param_schema("string", "因变量列名", True),
                "x_cols": create_param_schema("array", "自变量列名列表", True),
                "n_components": create_param_schema("integer", "主成分个数", False),
                "variance_threshold": create_param_schema("number", "累计方差贡献率阈值", False, 0.95)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def significance_test() -> Tool:
        """显著性检验"""
        def func(data: pd.DataFrame, group_col: str, value_col: str,
                 test_type: str = "ttest") -> Dict:
            """
            统计显著性检验
            
            Args:
                data: 输入数据
                group_col: 分组列名
                value_col: 数值列名
                test_type: 检验类型，"ttest"-t检验，"anova"-方差分析，"mannwhitney"-曼惠特尼U检验
            
            Returns:
                检验结果
            """
            try:
                df = data.copy()
                groups = df[group_col].unique()
                
                if test_type == "ttest" and len(groups) == 2:
                    group1 = df[df[group_col] == groups[0]][value_col].dropna()
                    group2 = df[df[group_col] == groups[1]][value_col].dropna()
                    
                    stat, pvalue = stats.ttest_ind(group1, group2)
                    
                    return {
                        "test_type": "Independent t-test",
                        "statistic": float(stat),
                        "p_value": float(pvalue),
                        "significant": pvalue < 0.05,
                        "significance_level": "***" if pvalue < 0.01 else ("**" if pvalue < 0.05 else ("*" if pvalue < 0.10 else "")),
                        "group1_mean": float(group1.mean()),
                        "group2_mean": float(group2.mean())
                    }
                
                elif test_type == "anova":
                    group_data = [df[df[group_col] == g][value_col].dropna() for g in groups]
                    stat, pvalue = stats.f_oneway(*group_data)
                    
                    return {
                        "test_type": "One-way ANOVA",
                        "statistic": float(stat),
                        "p_value": float(pvalue),
                        "significant": pvalue < 0.05,
                        "group_means": {g: float(df[df[group_col] == g][value_col].mean()) for g in groups}
                    }
                
                elif test_type == "mannwhitney" and len(groups) == 2:
                    group1 = df[df[group_col] == groups[0]][value_col].dropna()
                    group2 = df[df[group_col] == groups[1]][value_col].dropna()
                    
                    stat, pvalue = stats.mannwhitneyu(group1, group2, alternative='two-sided')
                    
                    return {
                        "test_type": "Mann-Whitney U test",
                        "statistic": float(stat),
                        "p_value": float(pvalue),
                        "significant": pvalue < 0.05
                    }
                
                else:
                    return {"error": "Invalid test type or number of groups"}
                    
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="significance_test",
            description="统计显著性检验，包括t检验、方差分析等",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "group_col": create_param_schema("string", "分组列名", True),
                "value_col": create_param_schema("string", "数值列名", True),
                "test_type": create_param_schema("string", "检验类型", False, "ttest",
                                              ["ttest", "anova", "mannwhitney"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def descriptive_stats() -> Tool:
        """描述性统计"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict:
            """
            计算描述性统计量
            
            Args:
                data: 输入数据
                columns: 需要统计的列
            
            Returns:
                描述性统计结果
            """
            try:
                if isinstance(data, pd.Series):
                    data = data.to_frame()
                if columns is None:
                    columns = data.select_dtypes(include=[np.number]).columns.tolist()
                
                df = data[columns]
                
                stats_dict = {}
                for col in columns:
                    series = df[col].dropna()
                    
                    stats_dict[col] = {
                        "count": int(series.count()),
                        "mean": float(series.mean()),
                        "std": float(series.std()),
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "median": float(series.median()),
                        "skewness": float(series.skew()),
                        "kurtosis": float(series.kurtosis()),
                        "q1": float(series.quantile(0.25)),
                        "q3": float(series.quantile(0.75)),
                        "annualized_mean": float(series.mean() * 252) if "return" in col.lower() else None,
                        "annualized_volatility": float(series.std() * np.sqrt(252)) if "return" in col.lower() else None
                    }
                
                return {
                    "statistics": stats_dict,
                    "summary": pd.DataFrame(stats_dict).T
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="descriptive_stats",
            description="计算描述性统计量，包括均值、标准差、偏度、峰度等",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "需要统计的列名列表", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def rolling_regression() -> Tool:
        """滚动回归分析"""
        def func(data: pd.DataFrame, y_col: str, x_cols: List[str],
                 window: int, min_periods: Optional[int] = None) -> Dict:
            """
            滚动窗口回归分析
            
            Args:
                data: 输入数据
                y_col: 因变量列名
                x_cols: 自变量列名列表
                window: 滚动窗口大小
                min_periods: 最小观测数
            
            Returns:
                滚动回归结果
            """
            try:
                df = data.copy()
                y = df[y_col]
                X = df[x_cols]
                
                if min_periods is None:
                    min_periods = window // 2
                
                # 存储结果
                dates = []
                r_squared = []
                coefficients = {col: [] for col in x_cols}
                
                # 滚动回归
                for i in range(window - 1, len(df)):
                    if i < min_periods - 1:
                        continue
                    
                    y_window = y.iloc[i-window+1:i+1]
                    X_window = X.iloc[i-window+1:i+1]
                    
                    if y_window.isna().sum() > 0 or X_window.isna().sum().sum() > 0:
                        continue
                    
                    X_const = sm.add_constant(X_window)
                    model = sm.OLS(y_window, X_const).fit()
                    
                    dates.append(df.index[i])
                    r_squared.append(model.rsquared)
                    
                    for j, col in enumerate(x_cols):
                        coefficients[col].append(model.params[j+1])  # 跳过常数项
                
                # 构建结果DataFrame
                result_df = pd.DataFrame({
                    'r_squared': r_squared,
                    **coefficients
                }, index=dates)
                
                return {
                    "rolling_results": result_df,
                    "window": window,
                    "mean_r_squared": np.mean(r_squared),
                    "coefficient_stability": {
                        col: {
                            "mean": np.mean(coefficients[col]),
                            "std": np.std(coefficients[col])
                        }
                        for col in x_cols
                    }
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="rolling_regression",
            description="滚动窗口回归分析，用于时变关系分析",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "y_col": create_param_schema("string", "因变量列名", True),
                "x_cols": create_param_schema("array", "自变量列名列表", True),
                "window": create_param_schema("integer", "滚动窗口大小", True),
                "min_periods": create_param_schema("integer", "最小观测数", False)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def performance_attribution() -> Tool:
        """业绩归因分析（五因子模型）"""
        def func(returns: pd.Series, factors: pd.DataFrame,
                 factor_names: List[str]) -> Dict:
            """
            多因子业绩归因分析（基于Fama-French五因子模型）
            
            Args:
                returns: 组合收益率序列
                factors: 因子收益率DataFrame
                factor_names: 因子名称列表
            
            Returns:
                业绩归因结果
            """
            try:
                # 对齐数据
                aligned_data = pd.concat([returns, factors[factor_names]], axis=1).dropna()
                y = aligned_data.iloc[:, 0]
                X = aligned_data.iloc[:, 1:]
                X = sm.add_constant(X)
                
                # 回归分析
                model = sm.OLS(y, X).fit()
                
                # 计算各因子贡献
                factor_contribution = {}
                for factor in factor_names:
                    factor_contribution[factor] = {
                        "beta": float(model.params[factor]),
                        "t_stat": float(model.tvalues[factor]),
                        "p_value": float(model.pvalues[factor]),
                        "contribution": float(model.params[factor] * X[factor].mean())
                    }
                
                # Alpha贡献
                alpha_contribution = model.params['const']
                
                return {
                    "alpha": float(alpha_contribution),
                    "alpha_annualized": float(alpha_contribution * 252),
                    "alpha_t_stat": float(model.tvalues['const']),
                    "alpha_p_value": float(model.pvalues['const']),
                    "factor_contributions": factor_contribution,
                    "r_squared": float(model.rsquared),
                    "adj_r_squared": float(model.rsquared_adj),
                    "model_summary": str(model.summary())
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="performance_attribution",
            description="多因子业绩归因分析（基于Fama-French五因子模型）",
            category="analysis",
            parameters={
                "returns": create_param_schema("object", "组合收益率序列", True),
                "factors": create_param_schema("object", "因子收益率DataFrame", True),
                "factor_names": create_param_schema("array", "因子名称列表", True)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def ct_statistic() -> Tool:
        """计算CT统计量"""
        def func(r_squared: float, sharpe_ratio: float) -> Dict:
            """
            计算CT统计量（Campbell and Thompson, 2008）
            
            CT统计量用于衡量回归方程的经济意义预测能力：
            CT = (R² / (1 - R²)) * (1 + S²)
            
            其中S是夏普比率
            
            Args:
                r_squared: 回归R²
                sharpe_ratio: 夏普比率
            
            Returns:
                CT统计量及相关解释
            """
            try:
                if r_squared >= 1:
                    return {"error": "R-squared must be less than 1"}
                
                ct = (r_squared / (1 - r_squared)) * (1 + sharpe_ratio ** 2)
                
                # 解释
                interpretation = ""
                if ct > 10:
                    interpretation = "解释能力极强，预期超额收益可大幅提升"
                elif ct > 5:
                    interpretation = "解释能力强，预期超额收益可显著提升"
                elif ct > 1:
                    interpretation = "解释能力中等，有一定预测价值"
                else:
                    interpretation = "解释能力较弱"
                
                return {
                    "ct_statistic": float(ct),
                    "r_squared": float(r_squared),
                    "sharpe_ratio": float(sharpe_ratio),
                    "interpretation": interpretation,
                    "formula": "CT = (R² / (1 - R²)) * (1 + S²)"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="ct_statistic",
            description="计算CT统计量（Campbell and Thompson, 2008），衡量回归方程的经济意义预测能力",
            category="analysis",
            parameters={
                "r_squared": create_param_schema("number", "回归R²", True),
                "sharpe_ratio": create_param_schema("number", "夏普比率", True)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def factor_analysis() -> Tool:
        """因子分析"""
        def func(data: pd.DataFrame, columns: Optional[List[str]] = None,
                 n_factors: int = 3) -> Dict:
            """
            因子分析（Exploratory Factor Analysis）
            
            Args:
                data: 输入数据
                columns: 分析的列
                n_factors: 因子个数
            
            Returns:
                因子分析结果
            """
            try:
                from sklearn.decomposition import FactorAnalysis
                
                if columns is None:
                    columns = data.select_dtypes(include=[np.number]).columns.tolist()
                
                df = data[columns].dropna()
                
                # 标准化
                X_scaled = StandardScaler().fit_transform(df)
                
                # 因子分析
                fa = FactorAnalysis(n_components=n_factors, random_state=42)
                X_fa = fa.fit_transform(X_scaled)
                
                # 因子载荷矩阵
                loadings = pd.DataFrame(
                    fa.components_.T,
                    columns=[f"Factor{i+1}" for i in range(n_factors)],
                    index=columns
                )
                
                return {
                    "loadings": loadings,
                    "n_factors": n_factors,
                    "noise_variance": fa.noise_variance_.tolist()
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="factor_analysis",
            description="探索性因子分析(EFA)",
            category="analysis",
            parameters={
                "data": create_param_schema("object", "输入数据DataFrame", True),
                "columns": create_param_schema("array", "分析的列名列表", False),
                "n_factors": create_param_schema("integer", "因子个数", False, 3)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
