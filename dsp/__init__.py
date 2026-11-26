"""dsp -- zero-dependency digital signal processing toolkit.

Every module here uses the Python standard library only.  numpy / scipy appear
exclusively under tools/verify_*.py as external cross-checks.
"""

__version__ = "0.1.0"

from . import fft  # noqa: F401