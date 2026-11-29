"""Log every file a Python process opens for reading (loaded by tracked runs only).

``parse.capture.run_tracked`` puts this directory first on ``PYTHONPATH`` and names a log
file in ``PARSE_READ_LOG``; Python imports ``sitecustomize`` at startup, and the audit
hook below appends one absolute path per read-only ``open``. Reads made inside C
libraries (HDF5, for one) raise no audit event; the command-line scan covers those.
"""

import os
import sys

_LOG = os.environ.get("PARSE_READ_LOG")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

if _LOG:
    _fd = os.open(_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)

    def _parse_read_hook(event, args):
        if event != "open" or len(args) < 3:
            return
        path, mode, flags = args[0], args[1], args[2]
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            return
        if isinstance(flags, int) and flags & _WRITE_FLAGS:
            return
        if isinstance(path, int):
            return
        try:
            line = os.path.abspath(os.fsdecode(path)) + "\n"
            os.write(_fd, line.encode())
        except Exception:
            pass

    sys.addaudithook(_parse_read_hook)
