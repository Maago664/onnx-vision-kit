"""Built-in task adapters.

Importing this package registers every built-in adapter. Custom projects can
register their own adapters without touching these files.
"""

from . import classification, depth, detection, raw, segmentation  # noqa: F401
from .heuristics import guess_task

__all__ = ["guess_task"]
