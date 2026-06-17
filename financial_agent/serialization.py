"""
序列化工具 — 处理 DataFrame/ndarray 等不可序列化类型的 JSON 安全转换
"""
import json
import numpy as np
import pandas as pd
from datetime import datetime


def safe_json_serialize(obj, max_len=200):
    """安全地将对象转为 JSON 字符串，处理 DataFrame/ndarray/Timestamp 等不可序列化类型"""

    def _convert(o):
        if isinstance(o, pd.DataFrame):
            return (
                o.to_dict(orient="records")
                if not o.empty
                else {}
            )
        if isinstance(o, pd.Series):
            return o.to_dict()
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, dict):
            return {k: _convert(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_convert(i) for i in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if hasattr(o, "__dict__"):
            return {
                k: _convert(v)
                for k, v in o.__dict__.items()
                if not k.startswith("_")
            }
        return o

    try:
        converted = _convert(obj)
        s = json.dumps(converted, ensure_ascii=False, default=str)
        return s[:max_len] if len(s) > max_len else s
    except Exception:
        return str(obj)[:max_len]
