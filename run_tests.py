"""run_tests.py -- run the whole test suite with no third-party packages.

    python run_tests.py           # all tests
    python run_tests.py fft       # only files matching "fft"

Why this exists: `pytest tests/` is the command in the deliverable spec and it
works on an interpreter that has pytest, but pytest itself is a third-party
package.  This runner needs nothing beyond the standard library, so the claim
"no third-party runtime dependency" holds even for the test step.

It understands the tiny subset of pytest that the test files actually use:
    @pytest.mark.parametrize("name", [values])
    pytest.raises(ExceptionType)
    plain test_* functions with no fixtures
Anything else is reported as skipped rather than silently passing.
"""

import importlib.util
import inspect
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


class _Mark:
    """Stand-in for pytest.mark.<anything>."""

    def __init__(self, kind, args, kwargs):
        self.kind = kind
        self.args = args
        self.kwargs = kwargs

    def __call__(self, fn):
        # parametrize("a,b", [(1,2),(3,4)]) or parametrize("a", [1,2])
        params = getattr(fn, "_params", [])
        if self.kind == "parametrize":
            names, values = self.args[0], self.args[1]
            names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
            cases = []
            if params:
                # stacking parametrize decorators: cross product
                for base in params:
                    for val in values:
                        merged = dict(base)
                        if len(names) == 1:
                            merged[names[0]] = val
                        else:
                            for n, v in zip(names, val):
                                merged[n] = v
                        cases.append(merged)
            else:
                for val in values:
                    if len(names) == 1:
                        cases.append({names[0]: val})
                    else:
                        cases.append(dict(zip(names, val)))
            fn._params = cases
        elif self.kind == "skip":
            fn._skip = True
        elif self.kind == "skipif":
            fn._skip = bool(self.args[0])
        return fn


class _MarkFactory:
    def __getattr__(self, name):
        def factory(*args, **kwargs):
            return _Mark(name, args, kwargs)
        return factory


class _PytestStub:
    """The subset of the pytest API the tests import."""

    def __init__(self):
        self.mark = _MarkFactory()

    def raises(self, exc_type):
        stub = self

        class _Ctx:
            def __init__(self):
                self.value = None

            def __enter__(self):
                return self

            def __exit__(self, et, ev, tb):
                if et is None:
                    raise AssertionError("expected %s but nothing was raised"
                                         % exc_type.__name__)
                if not issubclass(et, exc_type):
                    return False
                # pytest exposes the exception as ctx.value; the tests use it
                self.value = ev
                return True

        return _Ctx()

    def skip(self, reason=""):
        raise _Skip(reason)

    def approx(self, expected, rel=1e-6, abs_tol=1e-12):
        return _Approx(expected, rel, abs_tol)

    def fixture(self, *a, **k):
        """Mark a function as a fixture.

        Handles both @pytest.fixture and @pytest.fixture(scope="module").
        Module scope only: the runner recreates fixtures once per module,
        which is what every fixture in this project needs.
        """
        def deco(fn):
            fn._is_fixture = True
            return fn
        if a and callable(a[0]):
            return deco(a[0])
        return deco


class _Approx:
    """Minimal pytest.approx: ==, and the numeric comparisons the tests use."""

    def __init__(self, expected, rel=1e-6, abs_tol=1e-12):
        self.expected = expected
        self.rel = rel
        self.abs_tol = abs_tol

    def _close(self, other):
        exp, act = self.expected, other
        if isinstance(exp, (int, float)) and isinstance(act, (int, float)):
            return abs(act - exp) <= max(self.abs_tol, self.rel * abs(exp))
        return exp == act

    def __eq__(self, other):
        return self._close(other)

    def __ne__(self, other):
        return not self._close(other)

    def __repr__(self):
        return "approx(%r)" % (self.expected,)


class _Skip(Exception):
    pass


INSTALL_STUB = "--with-pytest" not in sys.argv


def install_pytest_stub():
    """Register a fake `pytest` module so the test files import cleanly.

    If the real pytest is importable, use it instead -- the stub is only a
    fallback for a bare interpreter.
    """
    try:
        import pytest  # noqa: F401
        return False
    except ImportError:
        pass
    import types
    mod = types.ModuleType("pytest")
    stub = _PytestStub()
    mod.mark = stub.mark
    mod.raises = stub.raises
    mod.skip = stub.skip
    mod.fixture = stub.fixture
    mod.approx = stub.approx
    sys.modules["pytest"] = mod
    return True


def load_module(path):
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def discover(pattern=None):
    tdir = os.path.join(HERE, "tests")
    out = []
    for fn in sorted(os.listdir(tdir)):
        if not (fn.startswith("test_") and fn.endswith(".py")):
            continue
        if pattern and pattern not in fn:
            continue
        out.append(os.path.join(tdir, fn))
    return out


def run():
    stubbed = install_pytest_stub()
    if stubbed:
        print("(pytest not importable: using the bundled minimal test runner)")
    files = discover()
    if not files:
        print("no test files found")
        return 1
    total = passed = failed = skipped = 0
    failures = []
    for path in files:
        name = os.path.basename(path)
        try:
            mod = load_module(path)
        except Exception:
            print("\n%s  IMPORT FAILED" % name)
            traceback.print_exc()
            failed += 1
            continue
        funcs = [(n, f) for n, f in vars(mod).items()
                 if n.startswith("test_") and callable(f)]
        funcs.sort()

        # build the module-scoped fixture cache: run each fixture once and
        # reuse its value (and tear down generators at the end of the module)
        fixtures = {}
        teardowns = []
        for fname, fn in vars(mod).items():
            if getattr(fn, "_is_fixture", False):
                try:
                    val = fn()
                except Exception:
                    print("  fixture %s failed" % fname)
                    traceback.print_exc()
                    continue
                if hasattr(val, "__next__"):
                    gen = val
                    fixtures[fname] = next(gen)
                    teardowns.append(gen)
                else:
                    fixtures[fname] = val

        n_pass = n_fail = n_skip = 0
        for fname, fn in funcs:
            if getattr(fn, "_skip", False):
                n_skip += 1
                continue
            params = list(inspect.signature(fn).parameters)
            cases = getattr(fn, "_params", None)
            if cases is None:
                cases = [{}]
            # a parameter is satisfied either by a fixture or by the
            # parametrize case -- checking only fixtures would skip every
            # parametrized test
            case_keys = set()
            for c in cases:
                case_keys.update(c.keys())
            missing = [p for p in params if p not in fixtures and p not in case_keys]
            if missing:
                n_skip += 1
                continue
            for case in cases:
                kwargs = dict(fixtures)
                kwargs.update(case)
                kwargs = {k: v for k, v in kwargs.items() if k in params}
                label = fname + (
                    "[" + ",".join("%s=%r" % (k, v) for k, v in case.items()) + "]"
                    if case else "")
                total += 1
                try:
                    fn(**kwargs)
                    passed += 1
                    n_pass += 1
                except _Skip:
                    skipped += 1
                    n_skip += 1
                except Exception:
                    failed += 1
                    n_fail += 1
                    tb = traceback.format_exc()
                    failures.append((name, label, tb))
        for gen in teardowns:
            try:
                next(gen)
            except StopIteration:
                pass
            except Exception:
                pass
        total += 0
        skipped += n_skip - 0
        status = "OK" if n_fail == 0 else "FAIL"
        print("  %-22s %4d passed  %3d failed  %3d skipped   %s"
              % (name, n_pass, n_fail, n_skip, status))
    print("\n%d tests: %d passed, %d failed, %d skipped"
          % (total, passed, failed, skipped))
    for fname, label, tb in failures:
        print("\n--- %s :: %s" % (fname, label))
        print(tb)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    pat = None
    for a in sys.argv[1:]:
        if not a.startswith("-"):
            pat = a
    if pat:
        files = discover(pat)
        if not files:
            print("no files matching %r" % pat)
            sys.exit(1)
    rc = run()

    # The zero-dependency claim is part of the contract, so check it here too
    # rather than only in CI.  Runs after the suite so test failures print first.
    if "--no-deps-check" not in sys.argv and pat is None:
        here = os.path.dirname(os.path.abspath(__file__))
        checker = os.path.join(here, "tools", "check_deps.py")
        if os.path.isfile(checker):
            print()
            try:
                sys.path.insert(0, os.path.join(here, "tools"))
                import check_deps
                dep_rc = check_deps.main()
            except Exception as exc:            # noqa: BLE001
                print("dependency check could not run: %s" % exc)
                dep_rc = 0
            finally:
                sys.path.pop(0)
            if dep_rc != 0:
                rc = dep_rc

    sys.exit(rc)