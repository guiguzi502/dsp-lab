"""check_deps.py -- prove the library imports nothing outside the stdlib.

    python tools/check_deps.py        exit 0 = clean, 1 = found something

Scans `dsp/`, `viz/` and `app.py` (the shipped runtime) and reports any
imported top-level module that is neither in `sys.stdlib_module_names` nor
one of this project's own packages.  numpy/scipy are allowed only inside
tools/ and tests/.

This is the same check the CI runs, so a green tick there means the
zero-dependency claim still holds.
"""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# what actually ships and must stay stdlib-only
RUNTIME_DIRS = ("dsp", "viz")
RUNTIME_FILES = ("app.py",)
OWN_PACKAGES = {"dsp", "viz"}


def iter_runtime_files():
    for d in RUNTIME_DIRS:
        base = os.path.join(ROOT, d)
        for name in sorted(os.listdir(base)):
            if name.endswith(".py"):
                yield os.path.join(base, name)
    for name in RUNTIME_FILES:
        path = os.path.join(ROOT, name)
        if os.path.isfile(path):
            yield path


def imports_of(path):
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:          # relative import, ours
                continue
            if node.module:
                found.add(node.module.split(".")[0])
    return found


FALLBACK_STDLIB = frozenset("""
argparse array ast asyncio base64 binascii bisect builtins bz2 calendar cmath
codecs collections colorsys contextlib copy csv ctypes datetime decimal difflib
dis email enum errno faulthandler fcntl filecmp fileinput fnmatch fractions
functools gc getopt getpass gettext glob gzip hashlib heapq hmac html http
imaplib importlib inspect io ipaddress itertools json keyword linecache locale
logging lzma math mimetypes mmap multiprocessing numbers operator os pathlib
pickle pkgutil platform plistlib pprint profile pty queue quopri random re
readline reprlib runpy sched secrets select selectors shelve shlex shutil
signal site smtplib socket socketserver sqlite3 ssl stat statistics string
stringprep struct subprocess sys sysconfig tabnanny tarfile tempfile textwrap
threading time timeit token tokenize trace traceback tracemalloc types typing
unicodedata unittest urllib uuid venv warnings wave weakref webbrowser
xml xmlrpc zipapp zipfile zipimport zlib
""".split())


def stdlib_names():
    """sys.stdlib_module_names exists from 3.10; older pythons get the list above."""
    names = getattr(sys, "stdlib_module_names", None)
    if names is not None:
        return set(names)
    return set(FALLBACK_STDLIB) | set(sys.builtin_module_names)


def main():
    stdlib = stdlib_names()
    if not hasattr(sys, "stdlib_module_names"):
        print("python %s: sys.stdlib_module_names unavailable, "
              "using the bundled list" % ".".join(
                  str(v) for v in sys.version_info[:3]))

    external = {}
    checked = 0
    for path in iter_runtime_files():
        checked += 1
        for mod in imports_of(path):
            if mod in OWN_PACKAGES or mod in stdlib:
                continue
            external.setdefault(mod, []).append(os.path.relpath(path, ROOT))

    print("checked %d runtime files" % checked)
    if not external:
        print("external imports: NONE")
        print("OK -- runtime is stdlib-only")
        return 0

    print("external imports found:")
    for mod in sorted(external):
        print("  %-14s <- %s" % (mod, ", ".join(external[mod])))
    return 1


if __name__ == "__main__":
    sys.exit(main())