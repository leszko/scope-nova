"""Plugin class wiring NovaPipeline into Scope's pipeline registry."""

import logging

from scope.core.plugins import hookimpl

from .pipeline import NovaPipeline

logger = logging.getLogger(__name__)


class NovaPlugin:
    """Registers the NOVA text-to-video pipeline."""

    @hookimpl
    def register_pipelines(self, register):
        register(NovaPipeline)
        logger.info("Registered NOVA pipeline")
