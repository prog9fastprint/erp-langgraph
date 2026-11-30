"""Compatibility shim redirecting to relocated FastPrint Django HTTP client.

Deprecated import path. New callers should import from app.agents.fastprint_erp.django_client.
"""
import sys

from app.agents.fastprint_erp import django_client as _impl

sys.modules[__name__] = _impl
