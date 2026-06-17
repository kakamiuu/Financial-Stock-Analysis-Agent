"""
结构化日志工具
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Dict, Optional


@dataclass
class LogEvent:
    """结构化日志事件"""
    event: str
    message: str
    level: str = "INFO"
    timestamp: str = ""
    metadata: Optional[Dict[str, Any]] = None

    def to_json(self) -> str:
        payload = asdict(self)
        if not payload.get("timestamp"):
            payload["timestamp"] = datetime.utcnow().isoformat()
        return json.dumps(payload, ensure_ascii=False)


def setup_logger(name: str = "financial_agent", level: int = logging.INFO) -> logging.Logger:
    """初始化结构化日志器"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    message: str,
    level: int = logging.INFO,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """输出结构化日志"""
    log = LogEvent(event=event, message=message, level=logging.getLevelName(level), metadata=metadata)
    logger.log(level, log.to_json())
