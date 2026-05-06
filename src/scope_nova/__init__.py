"""NOVA text-to-video pipeline plugin for Daydream Scope."""

from .plugin import NovaPlugin

__scope_kind__ = "pipeline"

plugin = NovaPlugin()

__all__ = ["plugin", "NovaPlugin", "__scope_kind__"]
