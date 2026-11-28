"""Compatibility shim redirecting to relocated FastPrint entity link builder."""
import sys

from app.agents.fastprint_erp import entity_links as _impl

sys.modules[__name__] = _impl
