"""Exception classes raised by fewlabels."""

from __future__ import annotations

__all__ = ["FewLabelsError", "ValidationError"]


class FewLabelsError(Exception):
    """Base class for all errors raised by fewlabels."""


class ValidationError(FewLabelsError, ValueError):
    """Raised when an argument or an input array is invalid."""
