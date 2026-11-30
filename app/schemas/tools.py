"""Compatibility shim redirecting to relocated FastPrint tool schemas.

Deprecated import path. New callers should import from app.agents.fastprint_erp.schemas.
"""
import sys

from app.agents.fastprint_erp import schemas as _impl

sys.modules[__name__] = _impl
