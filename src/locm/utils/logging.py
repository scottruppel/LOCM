"""Centralized logging facade for LOCM. Log level from config or env."""

import logging
import os
from typing import Optional

_LOGGER: Optional[logging.Logger] = None
_DEFAULT_LEVEL = os.environ.get("LOCM_LOG_LEVEL", "INFO").upper()


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a logger for module `name`. Level can be overridden per call or via LOCM_LOG_LEVEL."""
    global _LOGGER
    log = logging.getLogger(name)
    if level is not None:
        log.setLevel(getattr(logging, level.upper(), logging.INFO))
    else:
        log.setLevel(getattr(logging, _DEFAULT_LEVEL, logging.INFO))
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        log.addHandler(h)
    return log
