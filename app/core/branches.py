"""Compatibility shim redirecting to relocated FastPrint branch registry."""
import sys

from app.agents.fastprint_erp import branches as _impl

sys.modules[__name__] = _impl
