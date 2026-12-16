"""Keep robosuite's console diagnostics without its shared /tmp file handler."""

import robosuite.macros as _macros

_macros.FILE_LOGGING_LEVEL = None
