"""One logging configuration for every entry point.

Library modules only call `logging.getLogger(__name__)`; whoever *starts* the
process (the bot, the CLI, an ETL script) calls `setup_logging()` once.
Importing a module no longer reconfigures the root logger as a side effect.
"""

import logging

from prozorro.config import LOG_LEVEL

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def setup_logging(level: int | str | None = None) -> None:
    """`level` defaults to the LOG_LEVEL environment variable (INFO)."""
    logging.basicConfig(level=level if level is not None else LOG_LEVEL, format=LOG_FORMAT)
