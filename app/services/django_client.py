"""Compatibility shim redirecting to relocated FastPrint Django HTTP client."""
import sys

from app.agents.fastprint_erp import django_client as _impl

sys.modules[__name__] = _impl
