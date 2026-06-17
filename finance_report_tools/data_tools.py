"""
数据获取工具模块

提供金融数据获取相关的工具函数，支持股票、行业、指数等多维度数据获取。
数据源：主数据源 tushare，备用数据源 akshare(东方财富) / 腾讯财经。
"""

import os
import ssl
import json
import time
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from datetime import datetime, timedelta
import akshare as ak
from .tool_registry import Tool, ToolMetadata, create_param_schema

# 为 akshare/requests 配置代理（如果环境变量中设置了）
_proxy_url = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("AKSHARE_PROXY")
if _proxy_url:
    try:
        import requests
        os.environ.setdefault("HTTP_PROXY", _proxy_url)
        os.environ.setdefault("HTTPS_PROXY", _proxy_url)
    except ImportError:
        pass

def _retry_http_call(fn, *args, max_retries=3, **kwargs):
    """带重试的 HTTP 数据调用，应对东方财富/新浪/tushare 等数据源连接不稳定"""
    # 延迟导入，避免打包环境缺少 urllib3
    _retryable_types = ()
    try:
        from urllib3.exceptions import HTTPError as _U3HTTPError, ProtocolError as _U3ProtoError
        _retryable_types = (_U3HTTPError, _U3ProtoError)
    except ImportError:
        pass
    try:
        from requests.exceptions import RequestException as _ReqExc
        _retryable_types = _retryable_types + (_ReqExc,)
    except ImportError:
        pass
    # ConnectionError / TimeoutError 是内置异常
    _retryable_types = _retryable_types + (ConnectionError, TimeoutError)

    last_err = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            msg = str(e)
            is_retryable = (
                isinstance(e, _retryable_types)
                or any(kw in msg for kw in ('Connection', 'RemoteDisconnected', 'Remote end closed',
                                              'Timeout', 'timed out', 'ProtocolError', 'ProxyError'))
            )
            if is_retryable:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"  [RETRY] akshare 连接错误，{wait}s后重试({attempt+2}/{max_retries}): {msg[:80]}")
                    time.sleep(wait)
                    continue
            raise
    raise last_err


# tushare 懒加载
_tushare_pro = None

def _get_tushare_pro():
    """获取 tushare pro 实例（懒加载）"""
    global _tushare_pro
    if _tushare_pro is None:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            return None
        try:
            import tushare as ts
            ts.set_token(token)
            _tushare_pro = ts.pro_api()
        except ImportError:
            return None
        except Exception as e:
            print(f"  [WARN] tushare 初始化失败: {e}")
            return None
    return _tushare_pro

def _normalize_symbol(symbol) -> str:
    """将 symbol 安全转为纯字符串。处理 LLM 可能返回 dict/list 的情况。"""
    if isinstance(symbol, str):
        return symbol.strip()
    if isinstance(symbol, dict):
        for key in ("code", "symbol", "stock_code", "ts_code"):
            v = symbol.get(key, "")
            if isinstance(v, str) and v.strip():
                return v.strip()
        # 所有 dict value 中取第一个像6位数字的字符串
        for v in symbol.values():
            if isinstance(v, str) and v.strip().isdigit() and len(v.strip()) == 6:
                return v.strip()
        return ""
    if isinstance(symbol, (list, tuple)) and len(symbol) > 0:
        return _normalize_symbol(symbol[0])
    return str(symbol).strip() if symbol else ""


# ---- 指数/板块 tushare 数据获取 ----

# SW行业名称 → 申万指数代码映射（常见行业）
_SW_SECTOR_MAP = {
    "银行": "801780", "医药生物": "801150", "食品饮料": "801120",
    "电子": "801080", "计算机": "801750", "非银金融": "801790",
    "房地产": "801180", "汽车": "801880", "家用电器": "801110",
    "化工": "801030", "钢铁": "801040", "有色金属": "801050",
    "煤炭": "801020", "电力设备": "801730", "机械设备": "801890",
    "国防军工": "801740", "建筑装饰": "801720", "建筑材料": "801710",
    "农林牧渔": "801010", "纺织服饰": "801130", "轻工制造": "801140",
    "公用事业": "801160", "交通运输": "801170", "商贸零售": "801200",
    "社会服务": "801210", "传媒": "801760", "通信": "801770",
    "环保": "801970", "石油石化": "801960", "美容护理": "801980",
    "综合": "801230",
}


def _fetch_index_from_tushare(index_code: str, start_date: str, end_date: str) -> Dict:
    """从 tushare 获取指数日线数据（优先使用，akshare 不可用时的主数据源）"""
    pro = _get_tushare_pro()
    if pro is None:
        return {"error": "tushare 未配置（缺少 TUSHARE_TOKEN）"}

    code = index_code.strip()
    ts_code = _symbol_to_tushare(code) if code.isdigit() else code

    try:
        # 尝试 index_daily（需要2000+积分）
        df = _retry_http_call(
            pro.index_daily, ts_code=ts_code,
            start_date=start_date, end_date=end_date,
            fields='trade_date,open,high,low,close,vol,amount'
        )
        if df is not None and not df.empty:
            df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
            df = df.rename(columns={'trade_date': 'date', 'vol': 'volume'})
            df = df.set_index('date').sort_index()
            df['volume'] = df['volume'] * 100  # 手转股
            return {
                "data": df, "index_code": index_code, "shape": df.shape,
                "source": "tushare", "method": "index_daily"
            }
    except Exception as e:
        msg = str(e)
        if '权限' in msg or 'permission' in msg.lower() or '积分' in msg:
            print(f"  [INFO] tushare index_daily 权限不足，尝试 index_dailybasic...")
        else:
            print(f"  [WARN] tushare index_daily 失败: {msg[:80]}")

    # 回退：index_dailybasic（免费，但只有基本指标不含OHLCV）
    try:
        df = _retry_http_call(
            pro.index_dailybasic, ts_code=ts_code,
            start_date=start_date, end_date=end_date,
            fields='trade_date,total_mv,float_mv,pe,pb,vol_ratio,turnover_rate'
        )
        if df is not None and not df.empty:
            df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
            df = df.rename(columns={'trade_date': 'date'})
            df = df.set_index('date').sort_index()
            return {
                "data": df, "index_code": index_code, "shape": df.shape,
                "source": "tushare", "method": "index_dailybasic",
                "note": "仅含估值/市值数据，不含OHLCV（升级tushare积分可获取完整K线）"
            }
    except Exception as e:
        print(f"  [WARN] tushare index_dailybasic 也失败: {str(e)[:80]}")

    return {"error": "tushare 无法获取该指数数据（可能权限不足或代码错误）"}


def _fetch_sector_from_tushare(sector_name: str, start_date: str, end_date: str) -> Dict:
    """从 tushare 获取申万行业指数数据"""
    pro = _get_tushare_pro()
    if pro is None:
        return {"error": "tushare 未配置"}

    # 尝试匹配申万行业代码
    sw_code = None
    for name, code in _SW_SECTOR_MAP.items():
        if name in sector_name or sector_name in name:
            sw_code = code
            break

    if not sw_code:
        return {"error": f"tushare 未找到匹配的申万行业: {sector_name}"}

    ts_code = f"{sw_code}.SI"  # 申万指数后缀

    try:
        df = _retry_http_call(
            pro.index_daily, ts_code=ts_code,
            start_date=start_date, end_date=end_date,
            fields='trade_date,open,high,low,close,vol,amount'
        )
        if df is not None and not df.empty:
            df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
            df = df.rename(columns={'trade_date': 'date', 'vol': 'volume'})
            df = df.set_index('date').sort_index()
            df['volume'] = df['volume'] * 100
            return {
                "data": df, "sector_name": sector_name, "shape": df.shape,
                "source": "tushare", "method": "index_daily"
            }
    except Exception as e:
        msg = str(e)
        if '权限' in msg or 'permission' in msg.lower():
            return {"error": f"tushare 无指数K线权限（需要≥2000积分），当前积分不足"}
        return {"error": f"tushare 获取失败: {msg[:100]}"}

    return {"error": f"tushare 未返回 {sector_name} 的行业指数数据"}


def _symbol_to_tushare(symbol: str) -> str:
    """将6位代码转为tushare格式: 000001 -> 000001.SZ, 600519 -> 600519.SH"""
    code = _normalize_symbol(symbol).zfill(6)
    if code.startswith(('6', '9')):
        return f"{code}.SH"
    elif code.startswith(('0', '3', '2')):
        return f"{code}.SZ"
    return f"{code}.SH"

def _fetch_stock_from_tushare(symbol: str, start_date: str, end_date: str,
                               fields: Optional[List[str]] = None,
                               adjust: str = "qfq") -> Dict:
    """从 tushare 获取A股历史K线数据（主数据源）"""
    pro = _get_tushare_pro()
    if pro is None:
        return {"error": "tushare 未配置（缺少 TUSHARE_TOKEN）"}

    ts_code = _symbol_to_tushare(symbol)
    try:
        df = _retry_http_call(
            pro.daily, ts_code=ts_code, start_date=start_date, end_date=end_date,
            fields='trade_date,open,high,low,close,vol,amount')

        if df is None or df.empty:
            return {"error": f"tushare 未返回 {symbol} 的K线数据"}

        df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
        df = df.rename(columns={
            'trade_date': 'date', 'vol': 'volume', 'amount': 'amount'
        })
        df = df.set_index('date').sort_index()
        df['volume'] = df['volume'] * 100  # 手转股

        if fields:
            available = [f for f in fields if f in df.columns]
            df = df[available] if available else df

        return {
            "data": df, "symbol": symbol, "shape": df.shape,
            "date_range": (df.index.min().strftime('%Y-%m-%d'), df.index.max().strftime('%Y-%m-%d')),
            "source": "tushare"
        }
    except Exception as e:
        msg = str(e)
        if '权限' in msg or 'permission' in msg.lower():
            return {"error": f"tushare 无K线权限（接口权限不足），请检查积分"}
        return {"error": f"tushare 获取失败: {msg[:100]}"}

# tushare 股票信息缓存
_stock_info_cache = {}

def _get_stock_info_from_tushare(symbol: str) -> Dict:
    """从 tushare stock_basic 获取股票元数据（免费接口）"""
    global _stock_info_cache
    code = _normalize_symbol(symbol).zfill(6)
    if code in _stock_info_cache:
        return _stock_info_cache[code]

    pro = _get_tushare_pro()
    if pro is None:
        return {}

    try:
        ts_code = _symbol_to_tushare(symbol)
        df = _retry_http_call(
            pro.stock_basic, ts_code=ts_code, fields='ts_code,name,industry,area,list_date')
        if df is not None and not df.empty:
            info = {
                "ts_code": df.iloc[0].get('ts_code', ''),
                "name": df.iloc[0].get('name', ''),
                "industry": df.iloc[0].get('industry', ''),
                "area": df.iloc[0].get('area', ''),
                "list_date": str(df.iloc[0].get('list_date', '')),
            }
            _stock_info_cache[code] = info
            return info
    except Exception:
        pass
    _stock_info_cache[code] = {}
    return {}

# 腾讯财经数据源（备用，无需代理即可访问）
def _fetch_stock_from_tencent(symbol: str, start_date: str, end_date: str,
                               fields: Optional[List[str]] = None,
                               adjust: str = "qfq") -> Dict:
    """从腾讯财经API获取A股历史K线数据（备用数据源）"""
    import urllib3
    # 确定市场前缀
    code = _normalize_symbol(symbol).zfill(6)
    if code.startswith(('6', '9')):
        full_code = f"sh{code}"
    elif code.startswith(('0', '3', '2')):
        full_code = f"sz{code}"
    else:
        full_code = f"sh{code}"

    # 复权类型映射
    fq_map = {"qfq": "qfq", "hfq": "hfq", "None": ""}
    fq = fq_map.get(adjust, "qfq")

    try:
        http = urllib3.PoolManager(
            cert_reqs=ssl.CERT_NONE,
            timeout=urllib3.Timeout(connect=10, read=10)
        )
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={full_code},day,,,400,{fq}"
        r = http.request('GET', url, headers={'User-Agent': 'Mozilla/5.0'})
        data = json.loads(r.data.decode('utf-8'))
        stock_data = data.get('data', {}).get(full_code, {})
        raw_rows = stock_data.get(f'{fq}day', []) or stock_data.get('day', [])

        if not raw_rows:
            return {"error": f"腾讯API未返回 {symbol} 的数据"}

        # 腾讯格式: ['日期', '开盘', '收盘', '最高', '最低', '成交量(手)']
        rows = []
        for row in raw_rows:
            rows.append({
                'date': pd.to_datetime(row[0]),
                'open': float(row[1]),
                'close': float(row[2]),
                'high': float(row[3]),
                'low': float(row[4]),
                'volume': float(row[5]) * 100,  # 手转股
            })

        df = pd.DataFrame(rows)
        df = df.set_index('date')
        df = df.sort_index()

        # 按日期范围过滤
        start_dt = pd.to_datetime(start_date, format='%Y%m%d')
        end_dt = pd.to_datetime(end_date, format='%Y%m%d')
        df = df[(df.index >= start_dt) & (df.index <= end_dt)]

        if df.empty:
            return {"error": f"腾讯API: {symbol} 在指定日期范围内无数据"}

        if fields:
            available = [f for f in fields if f in df.columns]
            if available:
                df = df[available]

        return {
            "data": df,
            "symbol": symbol,
            "shape": df.shape,
            "date_range": (df.index.min().strftime('%Y-%m-%d'),
                          df.index.max().strftime('%Y-%m-%d')),
            "source": "tencent"
        }
    except Exception as e:
        return {"error": f"腾讯API获取失败: {str(e)}"}


class DataToolSet:
    """数据工具集"""
    
    @staticmethod
    def register(registry):
        """注册所有数据工具"""
        registry.register(DataToolSet.get_stock_data())
        registry.register(DataToolSet.get_sector_data())
        registry.register(DataToolSet.get_index_data())
        registry.register(DataToolSet.get_sector_mapping())
        registry.register(DataToolSet.get_fundamental_data())
        registry.register(DataToolSet.get_macro_data())
        registry.register(DataToolSet.get_stock_list())
        registry.register(DataToolSet.get_sector_list())
    
    @staticmethod
    def get_stock_data() -> Tool:
        """获取个股历史数据"""
        def func(symbol: str, start_date: str, end_date: str,
                 fields: Optional[List[str]] = None,
                 adjust: str = "qfq") -> Dict:
            """
            获取个股历史行情数据
            
            Args:
                symbol: 股票代码，如 "000001"
                start_date: 开始日期，格式 "YYYYMMDD"
                end_date: 结束日期，格式 "YYYYMMDD"
                fields: 需要的字段列表，默认全部 ['open', 'high', 'low', 'close', 'volume', 'amount']
                adjust: 复权类型，"qfq"-前复权，"hfq"-后复权，"None"-不复权
            
            Returns:
                DataFrame格式的行情数据
            """
            # 主数据源: tushare（优先）
            result = _fetch_stock_from_tushare(
                symbol=symbol, start_date=start_date, end_date=end_date,
                fields=fields, adjust=adjust
            )
            if "error" not in result:
                return result
            print(f"  [WARN] tushare获取失败 ({result.get('error')})，尝试 akshare...")

            try:
                # 备用数据源1: akshare
                df = _retry_http_call(
                    ak.stock_zh_a_hist,
                    symbol=symbol,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust
                )

                if df is None or df.empty:
                    raise ValueError("akshare returned empty data")

                # 字段映射
                column_mapping = {
                    '日期': 'date',
                    '开盘': 'open',
                    '收盘': 'close',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'volume',
                    '成交额': 'amount',
                    '振幅': 'amplitude',
                    '涨跌幅': 'pct_change',
                    '涨跌额': 'change',
                    '换手率': 'turnover'
                }
                df = df.rename(columns=column_mapping)
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)

                # 筛选字段
                if fields:
                    available_fields = [f for f in fields if f in df.columns]
                    df = df[available_fields]

                return {
                    "data": df,
                    "symbol": symbol,
                    "shape": df.shape,
                    "date_range": (df.index.min().strftime('%Y-%m-%d'),
                                  df.index.max().strftime('%Y-%m-%d')),
                    "source": "akshare"
                }
            except Exception as e:
                print(f"  [WARN] akshare获取失败 ({e})，切换到腾讯财经API...")
                # 备用数据源2: 腾讯财经
                return _fetch_stock_from_tencent(
                    symbol=symbol, start_date=start_date, end_date=end_date,
                    fields=fields, adjust=adjust
                )
        
        metadata = ToolMetadata(
            name="get_stock_data",
            description="获取A股个股历史行情数据，支持前复权、后复权",
            category="data",
            parameters={
                "symbol": create_param_schema("string", "股票代码，如 '000001'", True),
                "start_date": create_param_schema("string", "开始日期，格式 'YYYYMMDD'", True),
                "end_date": create_param_schema("string", "结束日期，格式 'YYYYMMDD'", True),
                "fields": create_param_schema("array", "字段列表，如 ['open','close','volume']", False, 
                                            ['open', 'high', 'low', 'close', 'volume', 'amount']),
                "adjust": create_param_schema("string", "复权类型", False, "qfq", 
                                            ["qfq", "hfq", "None"])
            },
            return_type="dict",
            examples=[
                '{"symbol": "000001", "start_date": "20230101", "end_date": "20231231", "fields": ["close", "volume"]}'
            ]
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_sector_data() -> Tool:
        """获取行业/板块数据"""
        def func(sector_name: str, start_date: str, end_date: str,
                 sector_type: str = "sw") -> Dict:
            """
            获取行业或板块指数数据
            
            Args:
                sector_name: 行业名称，如 "银行", "医药生物"
                start_date: 开始日期，格式 "YYYYMMDD"
                end_date: 结束日期，格式 "YYYYMMDD"
                sector_type: 行业分类标准，"sw"-申万，"zjh"-证监会，"zz"-中证
            
            Returns:
                行业指数行情数据
            """
            try:
                # 优先尝试 tushare（更稳定，不走东方财富）
                tushare_result = _fetch_sector_from_tushare(sector_name, start_date, end_date)
                if "data" in tushare_result:
                    df = tushare_result["data"]
                    return {
                        "data": df,
                        "sector_name": sector_name,
                        "shape": df.shape,
                        "source": "tushare"
                    }
                # akshare 回退
                print(f"  [INFO] tushare 行业数据不可用({tushare_result.get('error','')[:60]})，回退到 akshare")
                if sector_type == "sw":
                    df = _retry_http_call(
                        ak.index_zh_a_hist,
                        symbol=sector_name,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date
                    )
                else:
                    # 使用板块指数
                    df = ak.stock_board_industry_name_ths()
                    # 查找对应行业
                    matching = df[df['name'].str.contains(sector_name, na=False)]
                    if matching.empty:
                        return {"error": f"Sector {sector_name} not found"}

                if df is None or df.empty:
                    return {"error": f"No data found for {sector_name}"}

                # 标准化列名
                column_mapping = {
                    '日期': 'date',
                    '开盘': 'open',
                    '收盘': 'close',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'volume',
                    '成交额': 'amount'
                }
                df = df.rename(columns=column_mapping)
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)

                return {
                    "data": df,
                    "sector_name": sector_name,
                    "shape": df.shape,
                    "source": "akshare"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_sector_data",
            description="获取行业/板块指数历史行情数据",
            category="data",
            parameters={
                "sector_name": create_param_schema("string", "行业名称，如 '银行'", True),
                "start_date": create_param_schema("string", "开始日期，格式 'YYYYMMDD'", True),
                "end_date": create_param_schema("string", "结束日期，格式 'YYYYMMDD'", True),
                "sector_type": create_param_schema("string", "行业分类标准", False, "sw", 
                                                  ["sw", "zjh", "zz"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_index_data() -> Tool:
        """获取指数数据"""
        def func(index_code: str, start_date: str, end_date: str,
                 fields: Optional[List[str]] = None) -> Dict:
            """
            获取大盘指数数据，如沪深300、上证指数等
            
            Args:
                index_code: 指数代码，如 "000300"(沪深300), "000001"(上证指数)
                start_date: 开始日期，格式 "YYYYMMDD"
                end_date: 结束日期，格式 "YYYYMMDD"
                fields: 需要的字段列表
            
            Returns:
                指数行情数据
            """
            try:
                # 优先尝试 tushare（更稳定，不走东方财富）
                tushare_result = _fetch_index_from_tushare(index_code, start_date, end_date)
                if "data" in tushare_result:
                    df = tushare_result["data"]
                    if fields:
                        available_fields = [f for f in fields if f in df.columns]
                        df = df[available_fields] if available_fields else df
                    return {
                        "data": df,
                        "index_code": index_code,
                        "shape": df.shape,
                        "source": f"tushare({tushare_result.get('method','')})"
                    }
                # akshare 回退
                print(f"  [INFO] tushare 指数数据不可用({tushare_result.get('error','')[:60]})，回退到 akshare")
                df = _retry_http_call(
                    ak.index_zh_a_hist,
                    symbol=index_code,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date
                )

                if df is None or df.empty:
                    return {"error": f"No data found for index {index_code}"}

                # 标准化列名
                column_mapping = {
                    '日期': 'date',
                    '开盘': 'open',
                    '收盘': 'close',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'volume',
                    '成交额': 'amount',
                    '振幅': 'amplitude',
                    '涨跌幅': 'pct_change',
                    '涨跌额': 'change'
                }
                df = df.rename(columns=column_mapping)
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)

                if fields:
                    available_fields = [f for f in fields if f in df.columns]
                    df = df[available_fields]

                return {
                    "data": df,
                    "index_code": index_code,
                    "shape": df.shape,
                    "source": "akshare"
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_index_data",
            description="获取大盘指数历史行情数据，如沪深300、上证指数等",
            category="data",
            parameters={
                "index_code": create_param_schema("string", "指数代码，如 '000300'(沪深300)", True),
                "start_date": create_param_schema("string", "开始日期", True),
                "end_date": create_param_schema("string", "结束日期", True),
                "fields": create_param_schema("array", "字段列表", False, None)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_sector_mapping() -> Tool:
        """获取行业板块映射关系"""
        def func(level: str = "1") -> Dict:
            """
            获取申万行业分类的层级映射关系
            
            Args:
                level: 行业层级，"1"-一级行业，"2"-二级行业，"3"-三级行业
            
            Returns:
                行业分类映射表
            """
            try:
                # 申万一级行业列表
                sectors_1 = [
                    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "汽车",
                    "家用电器", "食品饮料", "纺织服装", "轻工制造", "医药生物",
                    "公用事业", "交通运输", "房地产", "商贸零售", "社会服务",
                    "银行", "非银金融", "综合", "建筑材料", "建筑装饰", "电力设备",
                    "机械设备", "国防军工", "计算机", "传媒", "通信", "煤炭",
                    "石油石化", "环保", "美容护理"
                ]
                
                # 六大板块分类（华泰金工研报中的分类）
                sector_blocks = {
                    "周期上游": ["石油石化", "煤炭", "有色金属"],
                    "周期中游": ["电力及公用事业", "钢铁", "基础化工", "交通运输"],
                    "周期下游": ["建筑", "建材", "汽车", "机械"],
                    "大金融": ["银行", "非银金融", "房地产"],
                    "消费": ["轻工制造", "商贸零售", "社会服务", "家用电器", 
                           "纺织服饰", "医药生物", "食品饮料", "农林牧渔"],
                    "成长": ["计算机", "传媒", "通信", "电力设备", "电子"]
                }
                
                return {
                    "sectors_level1": sectors_1,
                    "sector_blocks": sector_blocks,
                    "mapping": sector_blocks
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_sector_mapping",
            description="获取行业板块分类映射关系，包括六大板块划分",
            category="data",
            parameters={
                "level": create_param_schema("string", "行业层级", False, "1", ["1", "2", "3"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_fundamental_data() -> Tool:
        """获取基本面数据"""
        def func(symbol: str, metric: str, 
                 period: str = "annual") -> Dict:
            """
            获取股票基本面财务数据
            
            Args:
                symbol: 股票代码
                metric: 指标类型，如 "pe", "pb", "roe", "revenue", "profit"
                period: 报告期类型，"annual"-年报，"quarter"-季报
            
            Returns:
                基本面数据
            """
            try:
                if metric in ["pe", "pb", "ps"]:
                    # 估值指标
                    if metric == "pe":
                        df = ak.stock_a_pe()
                    elif metric == "pb":
                        df = ak.stock_a_pb()
                    else:
                        df = ak.stock_a_ps()
                elif metric == "roe":
                    # ROE数据
                    df = ak.stock_yjbb_em(date="20231231")  # 年报数据
                else:
                    return {"error": f"Metric {metric} not supported"}
                
                return {
                    "data": df,
                    "symbol": symbol,
                    "metric": metric
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_fundamental_data",
            description="获取股票基本面财务数据，如PE、PB、ROE等",
            category="data",
            parameters={
                "symbol": create_param_schema("string", "股票代码", True),
                "metric": create_param_schema("string", "指标类型", True, None,
                                            ["pe", "pb", "ps", "roe", "revenue", "profit"]),
                "period": create_param_schema("string", "报告期类型", False, "annual",
                                             ["annual", "quarter"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_macro_data() -> Tool:
        """获取宏观经济数据"""
        def func(indicator: str, start_date: str, end_date: str) -> Dict:
            """
            获取宏观经济指标数据
            
            Args:
                indicator: 指标名称，如 "gdp", "cpi", "ppi", "m2", "pmi"
                start_date: 开始日期
                end_date: 结束日期
            
            Returns:
                宏观经济数据
            """
            try:
                if indicator == "cpi":
                    df = ak.macro_china_cpi()
                elif indicator == "ppi":
                    df = ak.macro_china_ppi()
                elif indicator == "pmi":
                    df = ak.macro_china_pmi()
                elif indicator == "gdp":
                    df = ak.macro_china_gdp()
                else:
                    return {"error": f"Indicator {indicator} not supported"}
                
                return {
                    "data": df,
                    "indicator": indicator
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_macro_data",
            description="获取宏观经济指标数据，如CPI、PPI、PMI、GDP等",
            category="data",
            parameters={
                "indicator": create_param_schema("string", "指标名称", True, None,
                                              ["gdp", "cpi", "ppi", "m2", "pmi"]),
                "start_date": create_param_schema("string", "开始日期", True),
                "end_date": create_param_schema("string", "结束日期", True)
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_stock_list() -> Tool:
        """获取股票列表"""
        def func(market: str = "all") -> Dict:
            """
            获取A股股票列表
            
            Args:
                market: 市场类型，"sh"-上海，"sz"-深圳，"all"-全部
            
            Returns:
                股票列表
            """
            try:
                if market == "sh":
                    df = ak.stock_sh_a_spot_em()
                elif market == "sz":
                    df = ak.stock_sz_a_spot_em()
                else:
                    df = ak.stock_zh_a_spot_em()
                
                return {
                    "data": df,
                    "count": len(df),
                    "market": market
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_stock_list",
            description="获取A股股票列表",
            category="data",
            parameters={
                "market": create_param_schema("string", "市场类型", False, "all",
                                           ["sh", "sz", "all"])
            },
            return_type="dict"
        )
        return Tool(func, metadata)
    
    @staticmethod
    def get_sector_list() -> Tool:
        """获取行业列表"""
        def func() -> Dict:
            """获取行业板块列表"""
            try:
                df = ak.stock_board_industry_name_ths()
                return {
                    "data": df,
                    "count": len(df)
                }
            except Exception as e:
                return {"error": str(e)}
        
        metadata = ToolMetadata(
            name="get_sector_list",
            description="获取行业板块列表",
            category="data",
            parameters={},
            return_type="dict"
        )
        return Tool(func, metadata)
