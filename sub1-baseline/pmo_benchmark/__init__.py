"""Contract-compliant PMO benchmark harness."""

from .metrics import auc_top_k, top_k_curve

__all__ = ["auc_top_k", "top_k_curve"]
