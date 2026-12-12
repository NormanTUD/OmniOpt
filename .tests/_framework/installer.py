"""Auto-install dependencies inside a project-local venv.

Mirrors the logic in .shellscript_functions:
  VENV_DIR_NAME=".omniax_venvs/$(python3 --version | sed -e 's# #_#g')/$(uname -m)/"
  ROOT_VENV_DIR=$HOME  (overridable via $root_venv_dir)
  If VIRTUAL_ENV is already set, use that.
  Create venv if missing, then `pip install -r requirements.txt`
  and (when install_tests=1) -r test_requirements.txt.
  Hash-cache the two requirements files inside the venv to skip re-install
  when nothing has changed.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

try:
    import fcntl  # POSIX file locking (Linux/macOS) -- guards the venv against
                  # concurrent recreate/delete races when smoke_tests fans out
                  # 4+ workers in parallel.
except ImportError:  # pragma: no cover - Windows
    fcntl = None


REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# HPC / environment-modules (lmod) handling.
#
# On HPC login nodes the *system* python that launched this process is often
# old (e.g. Python 3.9.25) and NOT the intended compute environment.  We must
# load the newest available Python via `ml` (lmod) and build the venv *on top
# of that* interpreter -- otherwise the venv path is wrong ("Python_3.9.25")
# and pip is missing, which crashes every run.
# ---------------------------------------------------------------------------

_MODULES_LOADED_VAR = "OMNIOPT_HPC_MODULES_LOADED"
_BASE_PY_CACHE: list = []  # single slot: resolved base python path
# Module strings whose env we've already injected into os.environ (in order).
# Used by debug output so we can see which module-load "wins" when both
# toolchain and Python/x.y.z were tried.
_MODULE_ENV_LOADED_MODULES: list = []


# The bash script body run inside `bash -lc` to (a) load the lmod module(s)
# in-place, (b) find the python the module just substituted, (c) PROBE that
# python WITH the module's LD_LIBRARY_PATH active (so _ssl/_ctypes imports
# don't SIGILL), (d) dump the full module environment as base64-JSON on
# stdout so the Python parent can inject it into os.environ.
#
# IMPORTANT: ``ml`` on alpha / ROME is a bash function that eval's module
# commands into the CURRENT shell.  We must therefore run it directly
# (not in ``$(...)``) so the PATH / LD_LIBRARY_PATH changes persist for
# subsequent commands in the same bash -lc process.
_BASH_ML_PYTHON_SCRIPT_TEMPLATE = r"""
# Pick ml vs module (alpha profile defines ml, LMOD_CMD fallback defines module)
_om_cmd="ml"
if ! command -v ml >/dev/null 2>&1; then
    if command -v module >/dev/null 2>&1; then
        _om_cmd="module"
    fi
fi

# Snapshot the state BEFORE the module load
_om_old_path="$PATH"
_om_old_py="$(command -v python3 2>/dev/null || true)"
_om_old_py_all="$(which -a python3 2>/dev/null || true)"
_om_old_ld="$LD_LIBRARY_PATH"

# Run the module load DIRECTLY (NOT in a subshell) so eval's PATH/LD changes
# persist in this bash -lc process.  Stderr -> temp file, stdout -> /dev/null
# (the eval'd exports are silent anyway).  No --quiet: old Lmod rejects it
# and tries to load a module literally named '--quiet'.
_om_err_file="$(mktemp 2>/dev/null || echo /tmp/.om_ml_$$)"
"$_om_cmd" {MODS} >/dev/null 2>"$_om_err_file"
_om_rc=$?
_om_err="$(cat "$_om_err_file" 2>/dev/null)"
rm -f "$_om_err_file" 2>/dev/null

_om_simple_py="$(command -v python3 2>/dev/null || true)"
_om_new_py=""

# Strategy 1: the classic "command -v python3" changed after the load
if [ -n "$_om_simple_py" ] && [ "$_om_simple_py" != "$_om_old_py" ]; then
    _om_new_py="$_om_simple_py"
    _om_strategy="S1-command-v"
fi

# Strategy 2: module loaded but /usr/bin/python3 still shadows it -- find
# a python whose bin dir was NOT in the old PATH.  NB: bash's case-pattern
# parser eats the `)` inside `$(dirname "$_c")`, so we MUST precompute
# the dirname into a variable instead of nesting $() inside the pattern.
if [ -z "$_om_new_py" ]; then
    for _om_c in $(which -a python3 2>/dev/null); do
        [ -x "$_om_c" ] || continue
        _om_dn="$(dirname "$_om_c")"
        _om_in_old=0
        case ":$_om_old_path:" in
            *":$_om_dn:"*) _om_in_old=1 ;;
        esac
        if [ "$_om_in_old" -eq 0 ] && [ "$_om_c" != "$_om_old_py" ]; then
            _om_new_py="$_om_c"
            _om_strategy="S2-which-a(new-PATH-entry)"
            break
        fi
    done
fi

# Strategy 3: some modules only expose a versioned binary (python3.X)
if [ -z "$_om_new_py" ]; then
    for _om_v in 3.13 3.12 3.11 3.10 3.9 3.8; do
        _om_c="$(command -v "python$_om_v" 2>/dev/null || true)"
        if [ -n "$_om_c" ] && [ -x "$_om_c" ] && [ "$_om_c" != "$_om_old_py" ]; then
            _om_new_py="$_om_c"
            _om_strategy="S3-python3.X"
            break
        fi
    done
fi

# CRITICAL guard: a module "load" can exit 0 yet substitute nothing
# (alpha: ml Python/3.13.5 succeeds but only sets PYTHONHOME; PATH's
# python3 stays /usr/bin/python3).  We must NOT then claim the system
# python is a "module python" -- the whole point is to STOP building on
# the stale system python.  Require _om_new_py != _om_old_py (a real
# substitution) AND it must actually differ.
if [ -n "$_om_new_py" ] && [ "$_om_new_py" = "$_om_old_py" ]; then
    _om_new_py=""
fi

# Probe INSIDE this shell where the module's LD_LIBRARY_PATH is active.
# Compiled extensions (_ssl, _ctypes, _decimal) live in the module tree
# and SIGILL/Symbol-not-found when the env is missing -- exactly the
# "broken / SIGILL / different ISA" we used to misreport.
_om_probe=""
if [ -x "$_om_new_py" ]; then
    _om_probe_out="$("$_om_new_py" -c "import sys, ssl, hashlib, ctypes, struct, json, decimal, _ssl, _ctypes, _decimal; print('OK')" 2>/dev/null)"
    if [ "$_om_probe_out" = "OK" ]; then
        _om_probe="passed"
    else
        _om_probe="failed(probe-out: ${_om_probe_out:0:120})"
    fi
fi

# Diagnostics: what changed?
_om_added=""
_om_added_ld=""
IFS=':'
for _om_e in $PATH; do
    [ -z "$_om_e" ] && continue
    _om_in_old=0
    case ":$_om_old_path:" in
        *":$_om_e:"*) _om_in_old=1 ;;
    esac
    [ "$_om_in_old" -eq 0 ] && _om_added="$_om_added$_om_e"$'\n'
done
IFS=':'
for _om_e in $LD_LIBRARY_PATH; do
    [ -z "$_om_e" ] && continue
    _om_in_old=0
    case ":$_om_old_ld:" in
        *":$_om_e:"*) _om_in_old=1 ;;
    esac
    [ "$_om_in_old" -eq 0 ] && _om_added_ld="$_om_added_ld$_om_e"$'\n'
done
IFS=' '

# Detect the exact alpha failure mode: module loaded (rc=0), PATH grew,
# but no python3 substitution at all (the module only provides, say,
# python3.13 / sets PYTHONHOME without touching PATH).
_om_module_loaded_no_py=""
if [ "$_om_rc" -eq 0 ] && [ -n "$_om_added" ] && [ -z "$_om_new_py" ]; then
    _om_module_loaded_no_py="YES (module loaded fine but did NOT put any python3 in PATH)"
fi

printf 'lmod-cmd=%s rc=%d strategy=%s\nbefore-py=%s after-py=%s\ncandidate=%s probe=%s\nmodule-loaded-but-no-python3=%s\nbefore-LD=%s\nnew-PATH-entries:\n%s\nnew-LD-entries:\n%s\nml-stderr(first-30-lines):\n' \
    "$_om_cmd" "$_om_rc" "${_om_strategy:-(none)}" \
    "${_om_old_py:-(none)}" "${_om_simple_py:-(none)}" \
    "${_om_new_py:-(none)}" "${_om_probe:-(none)}" \
    "${_om_module_loaded_no_py:-no}" \
    "${_om_old_ld:-(none)}" "${_om_added:-(none)}" "${_om_added_ld:-(none)}" >&2
if [ -n "$_om_err" ]; then
    printf '%s\n' "$_om_err" | head -n 30 >&2
fi

# Final answer on stdout: marker + python path + marker + base64(JSON env).
# Only emit if we actually have a NEW python AND it probed OK.
if [ -n "$_om_new_py" ] && [ "$_om_probe" = "passed" ]; then
    printf '===PYTHON===\n%s\n===ENV_B64===\n' "$_om_new_py"
    "$_om_new_py" -c "import os, sys, json, base64; sys.stdout.write(base64.b64encode(json.dumps(dict(os.environ)).encode()).decode())" 2>/dev/null
    printf '\n'
fi
"""

# ---------------------------------------------------------------------------
# Debug logging.
#
# Set ``OMNIOPT_INSTALL_DEBUG=1`` in the environment to make the installer
# print a detailed, ordered, timestamped trace of every decision it makes:
# which Python interpreters it probed, which lmod modules it tried, what
# the bash subprocess returned, what the venv hash was, which pip strategy
# it fell back to, etc.  All output goes to stderr so it does not pollute
# the Rich progress bar (the bar lives on stdout).
#
# Turn this on, run the installer, then copy the resulting stderr so we
# can compare what happens locally vs on the HPC cluster and explain
# every difference (e.g. why a toolchain load silently failed).
# ---------------------------------------------------------------------------

_INSTALL_DEBUG_VAR = "OMNIOPT_INSTALL_DEBUG"


def _install_debug_enabled() -> bool:
    """True iff the user asked for detailed installer debug logging."""
    _v = os.environ.get(_INSTALL_DEBUG_VAR, "").strip().lower()
    return _v in ("1", "true", "yes", "on")


def _install_debug(msg: str, *, tag: str = "installer") -> None:
    """Emit one timestamped debug line on stderr iff debug logging is on.

    ``tag`` is shown in brackets so multi-component traces (e.g. a child
    Rich-installer) are easy to filter.  Format mirrors what the omniopt
    main script uses for its own [omniopt] lines so the combined stderr
    is easy to read.
    """
    if not _install_debug_enabled():
        return
    try:
        import time as _t
        _ts = _t.strftime("%H:%M:%S")
    except Exception:
        _ts = "--:--:--"
    try:
        sys.stderr.write(f"[{_ts}] [{tag}] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def _arch() -> str:
    return platform.machine()


def _hpc_modules() -> str:
    """Return the space-joined lmod module names to load on an HPC login
    node, chosen by cluster + architecture -- the exact list the old bash
    ``.shellscript_functions`` used (kept in lock-step with the omniopt
    main script's ``_omniopt_hpc_modules`` so the test framework and the
    script it spawns always load the same modules).

    Returns ``""`` when module loading is disabled via ``LOAD_MODULES=0``.
    """
    load = os.environ.get("LOAD_MODULES")
    if load is not None and load != "1":
        _install_debug(
            f"_hpc_modules: LOAD_MODULES={load!r} != 1 -> disabled, returning ''"
        )
        return ""

    cluster = os.environ.get("CLUSTERHOST", "")
    arch = _arch()

    if cluster and "capella" in cluster:
        # TU Dresden HPC "capella" partition (Lmod lives under /usr/share).
        mods = ["release/24.04", "GCCcore/12.3.0", "Python/3.11.3",
                "Tkinter/3.11.3", "PostgreSQL/16.1"]
    else:
        # All other clusters.
        mods = ["release/23.04", "GCCcore/12.2.0", "Python/3.10.8",
                "GCCcore/11.3.0", "Tkinter/3.10.4", "PostgreSQL/14.4"]
        if arch == "ppc64le":
            # ML-Power9 partition needs the power-patched BLAS/compiler.
            mods += ["zlib/1.2.12", "GCC/12.2.0", "OpenBLAS/0.3.21"]

    _install_debug(
        f"_hpc_modules: CLUSTERHOST={cluster!r} arch={arch!r} -> {mods!r}"
    )
    return " ".join(mods)


def _has_lmod() -> bool:
    """Whether an lmod-style environment-module system (``ml``/``module``)
    is available on this machine (typical for HPC login nodes)."""
    _install_debug("_has_lmod: probing for an lmod-style module system...")
    for _c in ("ml", "module", "modulecmd"):
        _w = shutil.which(_c)
        _install_debug(f"  - PATH probe '{_c}': {('FOUND at ' + _w) if _w else 'not in PATH'}")
        if _w:
            return True
    _lmod_cmd = os.environ.get("LMOD_CMD")
    _modules_home = os.environ.get("MODULESHOME")
    _install_debug(
        f"  - env probe LMOD_CMD={_lmod_cmd!r}, "
        f"MODULESHOME={_modules_home!r}"
    )
    if _lmod_cmd or _modules_home:
        return True
    for _init in (
        "/usr/share/lmod/lmod/init/bash",
        "/opt/lmod/lmod/init/bash",
        "/etc/profile.d/modules.sh",
        "/etc/profile.d/lmod.sh",
    ):
        _exists = os.path.exists(_init)
        _install_debug(f"  - init-file probe '{_init}': {'exists' if _exists else 'missing'}")
        if _exists:
            return True
    _install_debug("_has_lmod: no lmod-style module system detected.")
    return False


def _probe_python(py: str) -> bool:
    """Return whether ``py`` actually runs on THIS node.  Rejects
    interpreters that die with a signal (e.g. SIGILL / -4) because they were
    built for a different CPU/ISA than the current node."""
    try:
        r = subprocess.run(
            [py, "-c",
             "import sys, ssl, hashlib, ctypes, struct, json, decimal, "
             "_ssl, _ctypes, _decimal; print('OK')"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and "OK" in (r.stdout or "")


def _lmod_script(cmd: str) -> str:
    """Build a bash -lc body that makes `ml` (lmod) available even in a
    NON-interactive shell, then runs `cmd`.

    On HPC login nodes `ml` is usually defined only in `.bashrc` (interactive
    login), so a `bash -lc` does NOT see it and LMOD_CMD may not be exported.
    We therefore explicitly source the common lmod init files -- this is the
    step that makes the whole "load newest Python module" path actually work
    here -- before running `cmd`.
    """
    return (
        'if ! command -v ml >/dev/null 2>&1 && [ -n "${LMOD_CMD:-}" ]; then '
        'eval "$(${LMOD_CMD} bash)"; fi; '
        'if ! command -v ml >/dev/null 2>&1 && ! command -v module >/dev/null 2>&1; then '
        'for _lmi in /usr/share/lmod/lmod/init/bash /opt/lmod/lmod/init/bash '
        '/etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do '
        '[ -f "$_lmi" ] && . "$_lmi" 2>/dev/null; done; fi; unset _lmi; '
        + cmd
    )


def _newest_python_module() -> str:
    """Ask ``ml spider Python`` and return the newest ``Python/x.y.z`` module
    name (empty string if none found). ``sort -V`` picks the highest version;
    spurious ``Python/x.y.z-bare`` builds are excluded by the grep regex."""
    if not _has_lmod():
        _install_debug("_newest_python_module: skipped (no lmod)")
        return ""
    script = _lmod_script(
        "{ ml spider Python 2>/dev/null; } | "
        r"grep -oE 'Python/[0-9]+(\.[0-9]+)*' | sort -V | tail -n 1"
    )
    _install_debug(
        "_newest_python_module: running 'ml spider Python' via bash -lc "
        "(stderr discarded)"
    )
    _install_debug(f"  script:\n{script}")
    try:
        r = subprocess.run(
            ["bash", "-lc", script], capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as _e:
        _install_debug(f"_newest_python_module: subprocess failed: {_e!r}")
        return ""
    _install_debug(
        f"_newest_python_module: bash exit={r.returncode} "
        f"stdout-len={len(r.stdout or '')} stderr-len={len(r.stderr or '')}"
    )
    if r.stderr:
        for _ln in (r.stderr or "").splitlines():
            if _ln.strip():
                _install_debug(f"  stderr> {_ln}")
    _out = (r.stdout or "").strip()
    _install_debug(f"_newest_python_module: result = {_out!r}")
    return _out


def _ml_python(modules: str) -> str | None:
    """Load ``modules`` via lmod and return the resolved ``python3`` path, or
    None if the load produced nothing usable.  The returned interpreter is
    probe-validated (rejects SIGILL/broken builds).

    A module load that silently fails must return None (NOT the unchanged
    system python): we compare the resolved python before vs after the load
    and only trust a path the module actually substituted.  Otherwise a
    failed toolchain/Python load would make us build on the stale login-node
    system python (e.g. Python 3.9.25) -- the exact bug we're fixing.

    CRITICAL -- alpha / ROME-cluster semantics
    ------------------------------------------
    ``ml`` on these systems is NOT a binary, it's a BASH FUNCTION defined
    as::

        ml () { eval "$($LMOD_DIR/ml_cmd "$@")"; }

    The ``eval`` modifies the *current shell's* environment (PATH,
    LD_LIBRARY_PATH, MANPATH, ...).  Two consequences matter here:

    1. Running ``ml`` inside ``$(...)`` loses the PATH change (subshells
       don't propagate env back).  We therefore run ``ml`` DIRECTLY in
       the bash -lc subprocess and capture stderr to a temp file.

    2. The module python needs the module's LD_LIBRARY_PATH / PYTHONHOME
       etc. to even import ``_ssl`` / ``_ctypes`` (the compiled C
       extensions live in the module's tree).  Probing the python from
       Python WITHOUT that env reports a bogus "SIGILL / broken
       interpreter" and we wrongly fall back to ``/usr/bin/python3``.
       The fix: probe the python INSIDE the module-loaded bash, where
       ``eval`` has already set the right LD_LIBRARY_PATH.  And as a
       bonus we capture the full module env and inject it into
       ``os.environ`` here, so every later subprocess (venv creation,
       pip install, the Rich progress-bar child) inherits it -- exactly
       like the old bash flow where everything ran in the one shell that
       had ``ml`` loaded.

    Also: do NOT pass ``--quiet`` to ``ml``.  Old Lmod versions (alpha /
    ROME pre-8.x) don't understand it and try to load a module literally
    named ``--quiet``, fail silently, and leave python3 unchanged.

    Multi-strategy python resolution (the bash side):
      S1. ``command -v python3`` changed after the load (classic).
      S2. ``which -a python3`` -- pick the first whose bin dir was NOT
          in the old PATH (handles /usr/bin shadowing).
      S3. ``command -v python3.13 / 3.12 / 3.11 / ...`` -- module layouts
          that only expose a versioned binary.
    """
    if not _has_lmod() or not modules:
        _install_debug(
            f"_ml_python({modules!r}): skipped "
            f"(has_lmod={_has_lmod()}, modules={modules!r})"
        )
        return None

    # No --quiet! See CRITICAL above.  ``modules`` may contain spaces
    # (e.g. "release/23.04 GCCcore/12.2.0 Python/3.10.8 ...") which
    # is exactly what unquoted bash word-splitting wants for ``ml``.
    script = _lmod_script(
        _BASH_ML_PYTHON_SCRIPT_TEMPLATE.replace("{MODS}", modules)
    )
    _install_debug(f"_ml_python({modules!r}): launching bash -lc ...")
    _install_debug(f"  script:\n{script}")
    try:
        r = subprocess.run(
            ["bash", "-lc", script], capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as _e:
        _install_debug(f"_ml_python({modules!r}): subprocess failed: {_e!r}")
        return None
    _install_debug(
        f"_ml_python({modules!r}): bash exit={r.returncode} "
        f"stdout-len={len(r.stdout or '')} stderr-len={len(r.stderr or '')}"
    )
    if r.stderr:
        for _ln in (r.stderr or "").splitlines():
            if _ln.strip():
                _install_debug(f"  bash-diag> {_ln}")

    stdout = (r.stdout or "")
    if "===PYTHON===" not in stdout or "===ENV_B64===" not in stdout:
        _install_debug(
            f"_ml_python({modules!r}): NO usable python found -- neither "
            f"===PYTHON=== nor ===ENV_B64=== marker on stdout. The bash-diag "
            f"lines above show what ml / module reported."
        )
        return None

    try:
        _py_section, _env_section = stdout.split("===ENV_B64===", 1)
        _env_b64 = _env_section.strip()
        _py_path = _py_section.split("===PYTHON===", 1)[1].strip().splitlines()
        _py_path = [ln for ln in _py_path if ln.strip()][-1].strip()
    except Exception as _e:
        _install_debug(
            f"_ml_python({modules!r}): failed to parse stdout markers: {_e!r}"
        )
        return None

    _install_debug(f"_ml_python({modules!r}): candidate python = {_py_path!r}")
    if not _py_path or not os.path.exists(_py_path):
        _install_debug(
            f"_ml_python({modules!r}): candidate path does not exist on disk"
        )
        return None

    # Inject the FULL module environment into THIS process so every
    # later subprocess (venv creation, pip, ...) inherits LD_LIBRARY_PATH
    # and friends -- this is what made the old bash "work".  We do this
    # BEFORE re-probing in Python because os.environ leaks into the
    # subprocess.run that _probe_python uses.
    try:
        import base64 as _b64, json as _json
        _env_dict = _json.loads(_b64.b64decode(_env_b64).decode("utf-8", "replace"))
        if isinstance(_env_dict, dict):
            # Preserve PYTHONPATH/USER/... etc. but the module env wins on
            # collision (matches "we are now inside the module shell").
            _before_keys = set(os.environ)
            os.environ.update(_env_dict)
            _install_debug(
                f"_ml_python({modules!r}): injected module env into "
                f"os.environ ({len(_env_dict)} keys, "
                f"{len(set(_env_dict) - _before_keys)} new, "
                f"{len(_before_keys - set(_env_dict))} removed, "
                f"{len(_before_keys & set(_env_dict))} overwritten)"
            )
            _MODULE_ENV_LOADED_MODULES.append(modules)
    except Exception as _e:
        _install_debug(
            f"_ml_python({modules!r}): WARNING -- could not decode/apply "
            f"module env ({_e!r}); probes/venv may fail without LD_LIBRARY_PATH"
        )

    if not _probe_python(_py_path):
        _install_debug(
            f"_ml_python({modules!r}): candidate python failed the Python-"
            f"side self-probe (broken / SIGILL / different ISA) even WITH "
            f"module env injected"
        )
        return None
    _install_debug(f"_ml_python({modules!r}): OK -> {_py_path}")
    return _py_path
    _install_debug(f"_ml_python({modules!r}): OK -> {cand}")
    return cand


def _resolve_base_python() -> str:
    """Return the interpreter to build the venv from.

    Preference on HPC (lmod present): the per-cluster module list from the
    old bash ``.shellscript_functions`` (via ``_hpc_modules``) first, then
    the newest available ``Python/x.y.z`` from ``ml spider``.  Fallback:
    whatever launched us.  The result is probe-validated and cached.

    Mirrors the omniopt main script's ``_omniopt_hpc_module_list`` so the
    test framework and the script it spawns always agree on which Python
    the venv should be built from (same ``.omniax_venvs/Python_X.Y.Z``
    directory, same interpreter binary).
    """
    _install_debug("================ _resolve_base_python: START ================")
    if _BASE_PY_CACHE:
        _install_debug(f"_resolve_base_python: cache hit -> {_BASE_PY_CACHE[0]}")
        return _BASE_PY_CACHE[0]

    base: str | None = None
    if _has_lmod():
        _install_debug("_resolve_base_python: lmod detected, picking HPC python...")
        # Try the per-cluster module list first (the same toolchain the old
        # bash .shellscript_functions loaded, kept in sync with omniopt's
        # _omniopt_hpc_modules).  When LOAD_MODULES=0 or none match, the
        # list is empty and we skip straight to the newest-Python fallback.
        tc = _hpc_modules()
        if tc:
            _install_debug(f"_resolve_base_python: step 1/3 -> cluster modules {tc!r}")
            base = _ml_python(tc)
            if not base:
                _install_debug(
                    "_resolve_base_python: cluster modules did NOT yield a "
                    "working python, falling back to newest 'ml spider Python'"
                )
                newest = _newest_python_module()
                if newest:
                    _install_debug(
                        f"_resolve_base_python: step 2/3 -> newest Python "
                        f"module {newest!r}"
                    )
                    base = _ml_python(newest)
                    if not base:
                        _install_debug(
                            f"_resolve_base_python: WARNING -- cluster modules "
                            f"{tc!r} and newest Python {newest!r} BOTH failed; "
                            f"falling back to {sys.executable}"
                        )
                        print(
                            f"[installer] lmod present but no usable Python "
                            f"module found (tried {tc!r}, newest "
                            f"{newest!r}); falling back to {sys.executable}.",
                            file=sys.stderr,
                        )
                else:
                    _install_debug(
                        f"_resolve_base_python: WARNING -- cluster modules "
                        f"{tc!r} did not load and 'ml spider Python' returned "
                        f"no usable Python module; falling back to {sys.executable}"
                    )
                    print(
                        f"[installer] lmod present but cluster modules {tc!r} "
                        f"did not load and 'ml spider Python' returned no "
                        f"usable Python module; falling back to "
                        f"{sys.executable}.",
                        file=sys.stderr,
                    )
        else:
            # LOAD_MODULES=0 or no cluster-matched modules: respect it and
            # try the newest available Python module (if any); otherwise the
            # interpreter that launched us is used below.
            _install_debug(
                "_resolve_base_python: no cluster-matched modules "
                "(LOAD_MODULES=0 or no match) -> trying newest Python module"
            )
            newest = _newest_python_module()
            if newest:
                _install_debug(
                    f"_resolve_base_python: step 2/3 -> newest Python module "
                    f"{newest!r}"
                )
                base = _ml_python(newest)
                if not base:
                    _install_debug(
                        f"_resolve_base_python: newest Python {newest!r} "
                        f"did not yield a working python"
                    )
    else:
        # No HPC module system at all -- a normal workstation / laptop
        # is the most common case here.  Silent on purpose: we don't
        # want to spam the user with "lmod not available" on every
        # single run.  Activate OMNIOPT_INSTALL_DEBUG=1 to see why we
        # chose the path we did.
        _install_debug(
            f"_resolve_base_python: no lmod -> silently using "
            f"{sys.executable}"
        )

    if not base or not _probe_python(base):
        if base:
            _install_debug(
                f"_resolve_base_python: chosen python {base} failed the "
                f"self-probe, falling back to {sys.executable}"
            )
        base = sys.executable

    _install_debug(
        f"_resolve_base_python: FINAL base python = {base} "
        f"(arch={_arch()})"
    )
    _install_debug("================ _resolve_base_python: END ================")
    _BASE_PY_CACHE.append(base)
    return base


def _venv_dir_name(base_python: str | None = None) -> str:
    """Version-keyed venv dir, derived from the *base python* used to create
    the venv (NOT the launching process -- that can be a stale login-node
    system python).  Mirrors the old ``Python_X.Y.Z/$(uname -m)/`` layout."""
    base = base_python or _resolve_base_python()
    py_version = ""
    try:
        r = subprocess.run(
            [base, "-c",
             "import sys; print(f'{sys.version_info.major}."
             "{sys.version_info.minor}.{sys.version_info.micro}')"],
            capture_output=True, text=True, timeout=30,
        )
        py_version = (r.stdout or "").strip()
        _install_debug(
            f"_venv_dir_name: probed {base} -> Python {py_version!r}"
        )
    except (OSError, subprocess.TimeoutExpired) as _e:
        _install_debug(f"_venv_dir_name: probe of {base} failed: {_e!r}")
        py_version = ""
    if not py_version:
        py_version = "unknown_python"
        _install_debug(
            "_venv_dir_name: WARNING -- could not read Python version, "
            "using placeholder 'unknown_python'"
        )
    return f".omniax_venvs/Python_{py_version}/{_arch()}/"


def _resolve_venv_dir() -> Path:
    """Match .shellscript_functions: $VIRTUAL_ENV wins, then $root_venv_dir,
    then $HOME.  The version part reflects the *resolved base python*, so the
    venv dir matches the interpreter the venv is actually built from."""
    existing = os.environ.get("VIRTUAL_ENV")
    if existing:
        _install_debug(
            f"_resolve_venv_dir: using existing VIRTUAL_ENV = {existing}"
        )
        return Path(existing)
    root = os.environ.get("root_venv_dir")
    if root and Path(root).is_dir():
        _install_debug(
            f"_resolve_venv_dir: using root_venv_dir = {root}"
        )
        return Path(root) / _venv_dir_name()
    _home = Path.home()
    _install_debug(
        f"_resolve_venv_dir: using HOME = {_home} (no VIRTUAL_ENV, "
        f"no root_venv_dir)"
    )
    return _home / _venv_dir_name()


def _read_requirements(path: Path) -> List[str]:
    if not path.exists():
        return []
    pkgs: List[str] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pkgs.append(line)
    return pkgs


def _hash_file(path: Path) -> str:
    if not path.exists():
        return ""
    return hashlib.md5(path.read_bytes()).hexdigest()


_GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"


def _venv_pip_works(venv_dir: Path) -> bool:
    """Return True iff the venv python can import and run pip."""
    py = venv_dir / "bin" / "python"
    if not py.exists():
        return False
    try:
        result = subprocess.run(
            [str(py), "-m", "pip", "--version"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _venv_can_import(venv_dir: Path, module: str) -> bool:
    """Return True iff the venv python can import *module*."""
    py = venv_dir / "bin" / "python"
    if not py.exists():
        return False
    try:
        result = subprocess.run(
            [str(py), "-c", f"import {module}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _bootstrap_pip_with_system_pip(venv_dir: Path) -> bool:
    """Install pip into *venv_dir* using a pip from the parent environment.

    Debian/Ubuntu split ``ensurepip`` into the ``python3-venv`` package, so a
    perfectly usable system pip may exist even when ``python -m ensurepip``
    does not.  pip >= 22.3 can target another interpreter with ``--python``.
    """
    py = venv_dir / "bin" / "python"
    candidates = [(sys.executable, "-m pip")]
    for name in ("pip3", "pip"):
        exe = shutil.which(name)
        if exe:
            candidates.append((exe, name))
    seen: set = set()
    for exe, label in candidates:
        if not exe or exe in seen:
            continue
        seen.add(exe)
        if exe == sys.executable:
            cmd = [sys.executable, "-m", "pip"]
        else:
            cmd = [exe]
        cmd += [
            "--python", str(py), "install",
            "--disable-pip-version-check", "--upgrade", "pip",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600,
                env=_pip_env(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            _install_debug(
                f"_bootstrap_pip_with_system_pip: {label} raised {exc!r}"
            )
            continue
        _install_debug(
            f"_bootstrap_pip_with_system_pip: {label} -> exit={result.returncode}"
        )
        if result.returncode == 0 and _venv_pip_works(venv_dir):
            return True
        if result.stderr:
            _install_debug(
                "_bootstrap_pip_with_system_pip: stderr tail: "
                + result.stderr.strip()[-500:]
            )
    return False


def _bootstrap_pip_with_get_pip(venv_dir: Path) -> bool:
    """Download the official get-pip.py and run it with the venv python."""
    py = venv_dir / "bin" / "python"
    url = (
        os.environ.get("OMNIOPT_GET_PIP_URL", "").strip()
        or _GET_PIP_URL
    )
    try:
        import tempfile
        import urllib.request
    except ImportError:  # pragma: no cover - stdlib always available
        return False
    fd, path = tempfile.mkstemp(prefix="omniopt-get-pip-", suffix=".py")
    os.close(fd)
    try:
        _install_debug(f"_bootstrap_pip_with_get_pip: downloading {url}")
        request = urllib.request.Request(
            url, headers={"User-Agent": "omniopt-pip-bootstrap/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with open(path, "wb") as out:
                shutil.copyfileobj(response, out)
        env = _pip_env()
        env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        env.setdefault("PIP_NO_WARN_SCRIPT_LOCATION", "1")
        result = subprocess.run(
            [str(py), path], capture_output=True, text=True,
            timeout=600, env=env,
        )
        _install_debug(
            f"_bootstrap_pip_with_get_pip: get-pip.py -> exit={result.returncode}"
        )
        if result.returncode == 0 and _venv_pip_works(venv_dir):
            return True
        if result.stderr:
            _install_debug(
                "_bootstrap_pip_with_get_pip: stderr tail: "
                + result.stderr.strip()[-500:]
            )
    except Exception as exc:  # noqa: BLE001 - network/SSL/OS all possible
        _install_debug(
            f"_bootstrap_pip_with_get_pip: failed: {exc!r}"
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return False


def _ensure_pip_in_venv(venv_dir: Path) -> Path | None:
    """Make sure the venv has a working ``pip``.  Some python distributions
    (and old/broken venvs) create a venv without pip.  Returns the venv's
    python path (used as ``<python> -m pip``) or None if we could not obtain
    a working pip.

    Bootstrap order:
      1. ``python -m ensurepip`` (normal CPython/venv path)
      2. a parent/system ``pip --python <venv>`` (Debian often has pip even
         when ``ensurepip`` is missing)
      3. the official get-pip.py fetched over HTTPS
    """
    py = venv_dir / "bin" / "python"
    if not py.exists():
        return None
    # Check ``python -m pip`` instead of the ``bin/pip`` console script:
    # ensurepip on some Pythons only creates ``pip3``/``pipX.Y`` (and a venv
    # bootstrapped via system pip may have no ``bin/pip`` either), yet pip is
    # perfectly usable through ``python -m pip``.
    if _venv_pip_works(venv_dir):
        return py
    _install_debug(f"_ensure_pip_in_venv: bootstrapping pip in {venv_dir}")
    try:
        result = subprocess.run(
            [str(py), "-m", "ensurepip", "--upgrade"],
            capture_output=True, text=True, timeout=300,
        )
        _install_debug(
            f"_ensure_pip_in_venv: ensurepip -> exit={result.returncode}"
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _install_debug(f"_ensure_pip_in_venv: ensurepip raised {exc!r}")
    if _venv_pip_works(venv_dir):
        return py
    _install_debug(
        "_ensure_pip_in_venv: ensurepip unavailable; trying system pip"
    )
    if _bootstrap_pip_with_system_pip(venv_dir):
        return py
    _install_debug(
        "_ensure_pip_in_venv: system pip unavailable; trying get-pip.py"
    )
    if _bootstrap_pip_with_get_pip(venv_dir):
        return py
    _install_debug("_ensure_pip_in_venv: all pip bootstrap strategies failed")
    return None


_PIP_VERSION_CACHE: list = []


def _pip_supports_progress_bar_off() -> bool:
    """Return True if the venv pip supports ``--progress-bar off``
    (added in pip 24.2).  Older pip rejects the flag with
    "no such option: --progress-bar off"."""
    if _PIP_VERSION_CACHE:
        return _PIP_VERSION_CACHE[0]
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True, text=True, timeout=30,
        )
        ver_str = (r.stdout or "").strip()
        # "pip 24.2 from ..." or "pip 23.3.1 from ..."
        import re as _re
        m = _re.search(r"pip\s+(\d+)\.(\d+)", ver_str)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            ok = (major, minor) >= (24, 2)
            _PIP_VERSION_CACHE.append(ok)
            return ok
    except Exception:
        pass
    _PIP_VERSION_CACHE.append(False)
    return False


# ===========================================================================
# ABSOLUTELY VITAL -- DO NOT REMOVE, DO NOT "SIMPLIFY", DO NOT REPLACE WITH
# A SINGLE `pip install -r requirements.txt` CALL.
# ===========================================================================
# The ONLY supported install strategy in this codebase is:
#
#   1. pip is invoked with `--progress-bar off` (+ `--quiet`) so pip's own
#      raw `━━━` progress bars / Collecting / Downloading noise NEVER
#      reaches the terminal or the HPC log.
#   2. Packages are installed ONE AT A TIME.
#   3. A custom Rich progress bar (TTY) or one clean line per package
#      (non-TTY, e.g. sbatch log / --follow tail) shows, IN ENGLISH, what
#      is currently being installed:
#          "installing <name>  (3/50) -- 47 remaining"
#   4. Raw pip output is surfaced ONLY when a package actually fails
#      (de-ANSI'd tail), never while the install is healthy.
#
# This per-package UI is the whole reason the installer exists.  If you
# replace it with a bare `pip install -r ...`, users on HPC see 100+ lines
# of pip spew, the Rich bar vanishes, and `.tests/main` output becomes
# unreadable.  The module-level `_PROGRESS_BAR_OFF` list below is the flag
# bundle every pip invocation in THIS file (parent AND child process) must
# go through.  The child code further down defines its own copy because it
# runs in a separate interpreter -- keep BOTH in sync.
# ===========================================================================
_PROGRESS_BAR_OFF: list = (
    ["--progress-bar", "off"] if _pip_supports_progress_bar_off() else []
)
_PIP_INSTALL_SAFETY: list = ["--no-compile", "--prefer-binary"]


def _pip_env() -> dict:
    env = os.environ.copy()
    env.setdefault("PIP_MAX_WORKERS", "1")
    env.setdefault("PIP_NO_INPUT", "1")
    return env


def _venv_pip_supports_progress_bar_off(venv_dir: Path) -> bool:
    """Return True iff the pip INSIDE ``venv_dir`` (NOT the parent's pip!)
    supports ``--progress-bar off`` (added in pip 24.2).

    On HPC the parent's ``sys.executable`` is the stale login-node
    Python (e.g. 3.9.25) whose pip is too old, but the venv was built
    from a much newer HPC module Python (e.g. 3.11.3 / 3.13.5) whose
    pip is modern.  Checking the parent here would wrongly disable
    `--progress-bar off` for the venv's pip.  Cache per-venv.
    """
    cache_key = str(venv_dir)
    if not hasattr(_venv_pip_supports_progress_bar_off, "_cache"):
        _venv_pip_supports_progress_bar_off._cache = {}  # type: ignore[attr-defined]
    cache = _venv_pip_supports_progress_bar_off._cache  # type: ignore[attr-defined]
    if cache_key in cache:
        return cache[cache_key]
    venv_py = venv_dir / "bin" / "python"
    try:
        r = subprocess.run(
            [str(venv_py), "-m", "pip", "--version"],
            capture_output=True, text=True, timeout=30,
        )
        import re as _re
        m = _re.search(r"pip\s+(\d+)\.(\d+)", r.stdout or "")
        if m:
            ok = (int(m.group(1)), int(m.group(2))) >= (24, 2)
            cache[cache_key] = ok
            return ok
    except Exception:
        pass
    cache[cache_key] = False
    return False


def _with_progress_bar_off(args, *, supported: bool):
    """Insert ``--progress-bar off`` AFTER the pip subcommand.

    ``--progress-bar`` is an option of the ``install`` (and similar)
    subcommands, NOT a global pip option.  Invoking
    ``pip --progress-bar off install ...`` makes pip exit with
    ``no such option: --progress-bar`` -- even on modern pip versions.
    """
    args = list(args)
    if not supported or not args or "--progress-bar" in args:
        return args
    subcommand = args[0]
    if subcommand.startswith("-"):
        return args
    return [subcommand, "--progress-bar", "off", *args[1:]]


def _pip(venv_dir: Path, *args: str, quiet: bool = True) -> int:
    venv_py = _ensure_pip_in_venv(venv_dir)
    if venv_py is None:
        print(
            f"❌ No working pip in {venv_dir} -- the venv is unusable. "
            "Delete it and re-run.",
            file=sys.stderr,
        )
        return 20
    # ABSOLUTELY VITAL -- pip's raw Collecting/Downloading/`━━━` output
    # MUST NEVER reach the terminal or the HPC log.  Every single pip
    # invocation in this codebase goes through here (or through
    # `_quiet_install` / the Rich child, which also use these flags).
    # The flags are added UNCONDITIONALLY so they apply regardless of
    # whether the Rich child, `install_packages`, or any future caller
    # is on the stack.
    #
    # `--quiet` (-q):  silences Collecting / Downloading / Installing lines.
    # `--progress-bar off`: silences pip's own `━━━━━━` progress bar
    #                    (supported by pip >= 24.2; older pip rejects it
    #                    with "no such option" -- we swallow that by
    #                    probing the VENV pip, not the parent's pip).
    _processed = _with_progress_bar_off(
        args, supported=_venv_pip_supports_progress_bar_off(venv_dir)
    )
    if _processed and _processed[0] == "install":
        _processed = [_processed[0], *_PIP_INSTALL_SAFETY, *_processed[1:]]
    cmd = [str(venv_py), "-m", "pip", "--disable-pip-version-check", "-q", *_processed]
    _install_debug(f"_pip: running pip command in venv {venv_dir}")
    _install_debug(f"  full cmd: {' '.join(cmd)}")
    _pip._cancelled = False  # type: ignore[attr-defined]
    try:
        _rc = subprocess.run(cmd, env=_pip_env()).returncode
        _install_debug(f"_pip: returned exit code {_rc}")
        return _rc
    except KeyboardInterrupt:
        _pip._cancelled = True  # type: ignore[attr-defined]
        print("pip cancelled by user", file=sys.stderr)
        _install_debug("_pip: cancelled by user (KeyboardInterrupt)")
        return 130


# ---------------------------------------------------------------------------
# Rich progress-bar install.
#
# The `.tests/main` bootstrap runs *before* Rich is installed (Rich itself is
# a requirement), so pip was previously invoked raw -- which dumped pip's own
# `━━━` progress bars into the terminal / HPC log.  To make sure the user
# ALWAYS sees a clean, single, transient Rich progress bar while the install
# is working (and raw pip output ONLY when something actually fails), we run
# the install in a dedicated child Python that:
#
#   guardrail A) ensures Rich is importable (installs it quietly if missing),
#   guardrail B) always passes `--progress-bar off` to pip inside the child,
#   guardrail C) on a TTY renders ONE transient Rich progress bar (with
#                elapsed/ETA) that disappears on success,
#   guardrail D) on a non-TTY (HPC log / `--follow`) prints a single clean
#                result line instead of `\r`-redraw soup,
#   guardrail E) shows raw pip output ONLY on failure (de-ANSI'd tail).
# ---------------------------------------------------------------------------


def _install_requirements_rich(
    venv_dir: Path, req_file: Path, label: str = "requirements"
) -> bool:
    """Install ``req_file`` inside ``venv_dir`` using a transient Rich progress
    bar in a child process (so the parent bootstrap stays stdlib-only).

    Raw pip output is never shown while the install is healthy -- it is only
    surfaced (as a tail) when the install actually fails.
    """
    py = venv_dir / "bin" / "python"
    _install_debug(
        f"================ _install_requirements_rich: START ================"
    )
    _install_debug(
        f"_install_requirements_rich: venv_dir={venv_dir} label={label!r} "
        f"req_file={req_file}"
    )

    # Guardrail A: Rich must be present inside the venv, otherwise the child
    # can't render a bar.  Because Rich might itself be one of the packages
    # being installed, install it first (quietly, bars off, no raw output).
    try:
        _has_rich = (
            subprocess.run(
                [str(py), "-c", "import rich" ],
                capture_output=True, timeout=60,
            ).returncode
            == 0
        )
        _install_debug(
            f"_install_requirements_rich: guardrail A 'import rich' -> "
            f"{'present' if _has_rich else 'MISSING (will install)'}"
        )
    except (OSError, subprocess.TimeoutExpired) as _e:
        _has_rich = False
        _install_debug(
            f"_install_requirements_rich: 'import rich' probe failed: {_e!r}"
        )
    if not _has_rich:
        _install_debug(
            "_install_requirements_rich: pre-installing rich quietly so the "
            "child has something to render with"
        )
        _try_quiet_pip(venv_dir, "install", "-q", "rich")

    child = r'''
import subprocess, sys, time, re, signal, os

_label = sys.argv[1]
_reqfile = sys.argv[2]
_TTY = bool(sys.stdout.isatty())


def _deansi(s):
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _tail(err, n=6):
    lines = [_deansi(l) for l in err.splitlines() if l.strip()]
    return lines[-n:] if lines else ["(no output captured)"]


def _pip_supports_progress_bar_off():
    """Return True if the running pip supports --progress-bar off (pip >= 24.2).
    Older pip rejects the flag with 'no such option: --progress-bar off'."""
    try:
        _r = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True, text=True, timeout=30,
        )
        _m = re.search(r"pip\s+(\d+)\.(\d+)", _r.stdout or "")
        if _m:
            return (int(_m.group(1)), int(_m.group(2))) >= (24, 2)
    except Exception:
        pass
    return False


# ABSOLUTELY VITAL (child copy): this runs inside the separate child
# interpreter that renders the per-package Rich progress bar.  Every pip
# call below goes through `_PROGRESS_BAR_OFF` so pip's own raw progress
# bars / Collecting noise NEVER reach the terminal.  Packages are installed
# ONE AT A TIME so the bar can show "installing <name> (i/total) -- N
# remaining" in English.  Raw pip output is shown ONLY on failure.  Do not
# collapse this back into a single `pip install -r requirements.txt`.
_PROGRESS_BAR_OFF = ["--progress-bar", "off"] if _pip_supports_progress_bar_off() else []
_PIP_INSTALL_SAFETY = ["--no-compile", "--prefer-binary"]


def _normalize_name(name):
    """PEP 503 normalization: lowercase, collapse -_. to -."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed_versions():
    """Return {normalized_name: version_string} for installed distributions."""
    versions = {}
    try:
        import importlib.metadata as _im
        for _d in _im.distributions():
            _n = _d.metadata.get("Name", "") if _d.metadata else ""
            if _n:
                versions[_normalize_name(_n)] = _d.version or ""
    except Exception:
        pass
    return versions


def _spec_name(spec):
    """Extract the package name from a requirement spec like 'rich>=12.0'."""
    for sep in ["==", ">=", "<=", "~=", "!=", ">", "<", ";", " @ "]:
        if sep in spec:
            spec = spec.split(sep)[0]
            break
    if "[" in spec:
        spec = spec.split("[")[0]
    return spec.strip()


def _spec_constraint(spec):
    """Extract (operator, version) from a spec like 'numpy<2.0'.
    Returns None if no version constraint."""
    for op in ("==", ">=", "<=", "~=", "!=", ">", "<"):
        if op in spec:
            rest = spec.split(op, 1)[1].strip()
            rest = rest.split("#")[0].strip().split(";")[0].strip().split(",")[0].strip()
            return (op, rest)
    return None


def _version_tuple(v):
    """Parse a version string like '2.2.4' into (2, 2, 4).
    Non-numeric suffixes are ignored for comparison."""
    out = []
    for part in v.split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            out.append(int(digits))
        else:
            break
    return tuple(out) if out else (0,)


def _version_satisfies(installed, op, required):
    """Check if installed version satisfies the constraint."""
    iv = _version_tuple(installed)
    rv = _version_tuple(required)
    if op == "==":
        return iv == rv
    if op == ">=":
        return iv >= rv
    if op == "<=":
        return iv <= rv
    if op == ">":
        return iv > rv
    if op == "<":
        return iv < rv
    if op == "!=":
        return iv != rv
    if op == "~=":
        if len(rv) < 2:
            return iv >= rv
        upper = rv[:-1] + (rv[-1] + 1,)
        return rv <= iv < upper
    return True


def _flatten_reqs(path, _seen=None):
    """Flatten a requirements file into a list of installable specs."""
    _seen = _seen if _seen is not None else set()
    _real = os.path.realpath(path)
    if _real in _seen:
        return []
    _seen.add(_real)
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if (ln.startswith("-r") or ln.startswith("--requirement")):
                    rest = ln.split(maxsplit=1)
                    if len(rest) > 1:
                        out += _flatten_reqs(
                            os.path.join(os.path.dirname(path) or ".", rest[1]),
                            _seen,
                        )
                    continue
                if ln.startswith("-") or ln.startswith("--"):
                    continue
                out.append(ln)
    except OSError:
        pass
    return out


def _missing_specs(specs):
    """Filter specs to only those not yet installed or with wrong version."""
    installed = _installed_versions()
    if not installed:
        return list(specs)
    missing = []
    for spec in specs:
        name = _normalize_name(_spec_name(spec))
        constraint = _spec_constraint(spec)
        if name not in installed:
            missing.append(spec)
            continue
        if constraint is not None:
            op, req_ver = constraint
            if not _version_satisfies(installed[name], op, req_ver):
                missing.append(spec)
    return missing


def _pip_install_cmd(_spec, extra=()):
    return [
        sys.executable, "-u", "-m", "pip", "install",
        "--default-timeout=300", "--disable-pip-version-check",
        *_PROGRESS_BAR_OFF, *_PIP_INSTALL_SAFETY, *extra, _spec,
    ]


def _quiet(_path):
    # Guardrail D: non-interactive fallback (HPC log / sbatch --follow
    # tail).  ABSOLUTELY VITAL -- install packages ONE AT A TIME so the
    # user sees, in English, exactly which package is being installed
    # and how many remain ("installing <name>  (3/50) -- 47 remaining"),
    # never a wall of pip Collecting/Downloading noise.  pip's own
    # progress bars are silenced via `--quiet` + `--progress-bar off`.
    # On a failure we show pip's de-ANSI'd tail.  DO NOT "simplify"
    # this back into a single `pip install -r ...`: the per-package UI
    # is the whole reason this function exists.
    _all_specs = _flatten_reqs(_path)
    _missing = _missing_specs(_all_specs)

    if not _missing:
        return 0

    _t0 = time.time()
    _total = len(_missing)
    for _i, _spec in enumerate(_missing, start=1):
        _name = _spec.split()[0]
        _remaining = _total - _i
        sys.stdout.write(
            f"[omniopt] installing {_name}  ({_i}/{_total}) -- "
            f"{_remaining} remaining\n"
        )
        sys.stdout.flush()
        try:
            _p = subprocess.run(
                _pip_install_cmd(_spec, ["--quiet"]),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
            if _p.returncode in (-9, 137):
                sys.stdout.write(
                    f"[omniopt] pip install {_name} was killed "
                    "(likely out of memory); retrying once without cache" + "\n"
                )
                sys.stdout.flush()
                _p = subprocess.run(
                    _pip_install_cmd(_spec, ["--quiet", "--no-cache-dir"]),
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                )
        except Exception as _e:
            sys.stdout.write(f"[omniopt] pip install {_name} failed: {_e}\n")
            sys.stdout.flush()
            return 1
        if _p.returncode != 0:
            sys.stdout.write(
                f"[omniopt] pip install {_name} failed (exit {_p.returncode})\n"
            )
            if _p.returncode in (-9, 137):
                sys.stdout.write(
                    "  hint: pip was killed (likely OOM). Free memory, "
                    "add swap, or install CPU-only torch first." + "\n"
                )
            for _l in _tail(_p.stderr or ""):
                sys.stdout.write("  " + _l + "\n")
            sys.stdout.flush()
            return 1
    _el = time.time() - _t0
    sys.stdout.write(f"[omniopt] installed {_label} ({_total} packages, {_el:.1f}s)\n")
    sys.stdout.flush()
    return 0


if not _TTY:
    sys.stdout.write(f"[omniopt] non-tty install ({_label})\n")
    sys.stdout.flush()
    sys.exit(_quiet(_reqfile))

try:
    from rich.console import Console
    from rich.progress import (
        Progress, SpinnerColumn, TextColumn, BarColumn,
        TaskProgressColumn, TimeRemainingColumn, TimeElapsedColumn,
    )
except ImportError:
    # Guardrail A (defensive): even if the probe above raced, degrade to a
    # clean one-line install rather than dumping raw pip output.
    sys.exit(_quiet(_reqfile))

console = Console(force_terminal=True, soft_wrap=False)
_interrupted = {"v": False}


def _on_sigint(signum, frame):
    _interrupted["v"] = True


signal.signal(signal.SIGINT, _on_sigint)


def _count_reqs(path):
    n = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("-"):
                    if (ln.startswith("-r") or ln.startswith("--requirement")):
                        rest = ln.split(maxsplit=1)
                        if len(rest) > 1:
                            try:
                                n += _count_reqs(os.path.join(
                                    os.path.dirname(path) or ".", rest[1]))
                            except Exception:
                                pass
                    continue
                if ln.startswith("--"):
                    continue
                n += 1
    except OSError:
        pass
    return n


try:
    with Progress(
        SpinnerColumn("dots"),
        TextColumn("{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        TextColumn("elapsed"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
        refresh_per_second=10,
    ) as progress:
        task = progress.add_task(
            f"[cyan]preparing {_label} ...".ljust(80),
            total=100, completed=0,
        )

        _specs = _flatten_reqs(_reqfile)
        if not _specs:
            _specs = [_reqfile]

        # Skip already-installed packages: filter specs against what's
        # currently installed (and satisfies version constraints).  If
        # everything is already installed, skip pip entirely -- silently.
        _missing = _missing_specs(_specs)
        if not _missing:
            sys.exit(0)

        _specs = _missing
        _total = len(_specs)
        _rc = 0
        captured = []

        # Guardrail: heartbeat keeps the spinner alive during slow/dep
        # resolution; without it the bar freezes for seconds at a time.
        import threading
        _stop = {"v": False}

        def _hb():
            while not _stop["v"]:
                try:
                    progress.refresh()
                except Exception:
                    pass
                time.sleep(0.1)
        _t = threading.Thread(target=_hb, daemon=True)
        _t.start()

        _t0 = time.time()
        try:
            for _i, _spec in enumerate(_specs, start=1):
                if _interrupted["v"]:
                    _rc = 130
                    break
                _name = _spec.split()[0]
                _remaining = _total - _i
                progress.update(
                    task,
                    total=_total,
                    completed=_i - 1,
                    description=(
                        f"[cyan]installing[/cyan] [bold]{_name}[/bold]  "
                        f"[dim]({_i}/{_total}) -- {_remaining} remaining[/dim]".ljust(80)
                    ),
                )
                _attempt = 0
                while True:
                    try:
                        _p = subprocess.Popen(
                            _pip_install_cmd(
                                _spec,
                                [] if _attempt == 0 else ["--no-cache-dir"],
                            ),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=0,
                        )
                    except Exception as e:
                        captured.append(str(e))
                        _rc = 1
                        break
                    for _l in _p.stdout:
                        if _interrupted["v"]:
                            break
                        _l = _l.rstrip()
                        if _l:
                            captured.append(_l)
                    _p.wait()
                    if _interrupted["v"]:
                        _rc = 130
                        break
                    if _p.returncode == 0:
                        break
                    if _p.returncode in (-9, 137) and _attempt == 0:
                        captured += [
                            "pip was killed (likely out of memory); "
                            "retrying once without cache"
                        ]
                        _attempt = 1
                        continue
                    _rc = _p.returncode or 1
                    break
                if _rc != 0:
                    break
                progress.update(task, completed=_i, total=_total)
        finally:
            _stop["v"] = True
except KeyboardInterrupt:
    _rc = 130

_el = time.time() - _t0
if _rc == 0:
    # transient bar already cleared itself; emit one final clean line.
    sys.stdout.write(f"done installing {_label} ({_el:.1f}s)\n")
    sys.stdout.flush()
    sys.exit(0)

# Guardrail E: only on failure do we show pip's raw output (tail, de-ANSI'd).
sys.stdout.write(f"pip install {_label} failed (exit {_rc}, {_el:.1f}s)\n")
if _rc in (-9, 137):
    sys.stdout.write(
        "  hint: pip was killed (likely OOM). Free memory, add swap, "
        "or install CPU-only torch first." + "\n"
    )
for _l in _tail("\n".join(captured)):
    sys.stdout.write("  " + _l + "\n")
sys.stdout.flush()
sys.exit(1 if _rc != 130 else 130)
'''
    try:
        r = subprocess.run(
            [str(py), "-u", "-c", child, label, str(req_file)],
            env=_pip_env(),
        )
    except KeyboardInterrupt:
        _install_debug(
            "_install_requirements_rich: KeyboardInterrupt -> returning False"
        )
        return False
    _install_debug(
        f"_install_requirements_rich: child pip returned exit={r.returncode}"
    )
    _install_debug(
        f"================ _install_requirements_rich: END ================"
    )
    return r.returncode == 0


def _try_quiet_pip(venv_dir: Path, *args: str) -> int:
    """Run a pip command quietly (bars off, stderr piped) without ever
    printing raw pip output on success; returns the exit code."""
    venv_py = _ensure_pip_in_venv(venv_dir)
    if venv_py is None:
        return 20
    _processed = _with_progress_bar_off(
        args,
        supported=_venv_pip_supports_progress_bar_off(venv_dir),
    )
    if _processed and _processed[0] == "install":
        _processed = [_processed[0], *_PIP_INSTALL_SAFETY, *_processed[1:]]
    cmd = [str(venv_py), "-m", "pip", "--disable-pip-version-check", *_processed]
    try:
        return subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=_pip_env(),
        ).returncode
    except KeyboardInterrupt:
        return 130


def _create_venv(venv_dir: Path) -> bool:
    return _create_venv_from(venv_dir, None)


class _VenvLock:
    """Process-local flock around venv create/install operations.

    The smoke_tests runner fires 4+ test scripts in parallel via
    ``ThreadPoolExecutor`` and each of them calls ``ensure_dependencies``
    at startup.  Without a lock two of them can race on a broken venv,
    each decide it needs to be recreated, and end up deleting the venv
    out from under the other (which then exits 20 because the venv
    python is suddenly missing).  ``fcntl.flock`` on a sidecar file
    inside the venv directory serialises the destructive section so
    only one process recreates at a time.
    """

    def __init__(self, venv_dir: Path) -> None:
        self._venv_dir = venv_dir
        self._lock_path = venv_dir.parent / f".{venv_dir.name}.lock"
        self._fd: int | None = None

    def __enter__(self) -> "_VenvLock":
        if fcntl is None:
            return self
        self._venv_dir.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            os.close(fd)
            return self
        self._fd = fd
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


def venv_site_packages(venv_dir: Path) -> Path | None:
    """Locate the site-packages directory of a venv.

    The venv may be built from a *module* Python whose version differs from
    the launching process, so we probe the real ``lib/*/site-packages`` that
    actually exists instead of guessing from ``sys.version_info``.
    """
    lib = next(
        (d for d in (venv_dir / "lib").glob("python*/site-packages") if d.is_dir()),
        None,
    )
    if lib is None:
        candidates = [
            venv_dir / "lib" / "site-packages",
            venv_dir / "lib" / "python3" / "site-packages",
        ]
        return next((p for p in candidates if p.is_dir()), None)
    return lib


def _create_venv_from(venv_dir: Path, base_python: str | None = None) -> bool:
    base = base_python or _resolve_base_python()
    _install_debug(
        f"================ _create_venv_from: START =================="
    )
    _install_debug(
        f"_create_venv_from: venv_dir={venv_dir} base_python={base}"
    )
    if not _probe_python(base):
        _install_debug(
            f"_create_venv_from: base python {base} FAILED the self-probe "
            f"-- refusing to build a venv on a broken interpreter"
        )
        print(
            f"❌ Base python {base} cannot run on this node; "
            "refusing to build a venv on a broken interpreter.",
            file=sys.stderr,
        )
        return False

    py = venv_dir / "bin" / "python"

    # Take the cross-process venv lock for the destructive part (validate /
    # delete / recreate).  Without it, two smoke-test workers running
    # concurrently can each decide the venv is broken and stomp on each
    # other's recreation, which surfaces in CI as a flurry of "beartype
    # not found" / "lizard not found" / "exit 20" failures because the
    # venv python or its packages are momentarily missing.
    with _VenvLock(venv_dir):
        if venv_dir.exists():
            _install_debug(
                f"_create_venv_from: venv {venv_dir} already exists, validating..."
            )
            # Validate an *existing* venv instead of blindly trusting it.  A
            # stale/broken venv (e.g. an old "Python_3.9.25" with no pip) must be
            # rebuilt on the correct base python, or every later pip call crashes.
            _py_ok = py.exists() and _probe_python(str(py))
            # Check `python -m pip`, not the `bin/pip` console script: some
            # Pythons' ensurepip only creates `pip3`/`pipX.Y` (or the venv was
            # bootstrapped via system pip), so `bin/pip` may legitimately be
            # absent even though pip is fully usable.
            _pip_ok = _py_ok and _venv_pip_works(venv_dir)
            _install_debug(
                f"_create_venv_from: existing venv checks -> "
                f"python={_py_ok}, pip={_pip_ok}"
            )
            if _py_ok and _pip_ok:
                _install_debug(
                    "_create_venv_from: existing venv is healthy, REUSING it"
                )
                return True
            _install_debug(
                "_create_venv_from: existing venv is BROKEN, will rm -rf and rebuild"
            )
            print(
                f"⚠️ Existing environment {venv_dir} is broken or incomplete; "
                "recreating it...",
                file=sys.stderr,
            )
            shutil.rmtree(str(venv_dir), ignore_errors=True)

    print(f"➤ Environment {venv_dir} was not found. Creating it...")
    _vdir = str(venv_dir)
    # Build from the resolved base python (usually the newest HPC module
    # python), NOT from sys.executable of the launching (possibly stale)
    # process.
    _install_debug(
        f"_create_venv_from: running '{base} -m venv --without-pip {_vdir}' "
        "(timeout=180s)"
    )
    try:
        # Always create without pip, then bootstrap pip ourselves.  Debian and
        # Ubuntu split ensurepip into the python3-venv package; without that
        # package `python -m venv` fails after creating a partial environment.
        # `--without-pip` keeps venv creation successful and lets
        # _ensure_pip_in_venv try ensurepip/system-pip/get-pip.
        _vr = subprocess.run(
            [base, "-m", "venv", "--without-pip", _vdir],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=180,
        )
        _install_debug(
            f"_create_venv_from: 'python -m venv --without-pip' returned "
            f"exit={_vr.returncode}"
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _install_debug(f"_create_venv_from: 'python -m venv' raised {exc!r}")
        print(f"❌ Failed to create venv in {venv_dir}: {exc}")
        return False
    if not py.exists() or not _probe_python(str(py)):
        _install_debug(
            f"_create_venv_from: post-create sanity check FAILED at {py}"
        )
        print(
            f"❌ venv python missing/broken at {py}; delete {venv_dir} and re-run.",
            file=sys.stderr,
        )
        return False
    if not _ensure_pip_in_venv(venv_dir):
        _install_debug(
            f"_create_venv_from: _ensure_pip_in_venv FAILED for {venv_dir}"
        )
        print(
            f"❌ Could not obtain pip in {venv_dir}; "
            f"delete {venv_dir} and re-run.",
            file=sys.stderr,
        )
        print(
            "   Install the venv bootstrap package first, e.g. "
            "`sudo apt-get install python3-venv` (or the matching "
            "`python3.X-venv`), or allow access to "
            f"{_GET_PIP_URL} so get-pip.py can be downloaded.",
            file=sys.stderr,
        )
        return False
    _install_debug(
        f"_create_venv_from: SUCCESS -- venv {venv_dir} created from {base}"
    )
    _install_debug(
        f"================ _create_venv_from: END ================"
    )
    print(f"✅ Virtual Environment {venv_dir} created (python {base}).")
    return True


def add_venv_to_path(venv_dir: Path) -> None:
    """Make a venv's site-packages importable from the current process."""
    site_pkg = venv_site_packages(venv_dir)
    if site_pkg and str(site_pkg) not in sys.path:
        sys.path.insert(0, str(site_pkg))
        os.environ["VIRTUAL_ENV"] = str(venv_dir)
        os.environ["PYTHONPATH"] = (
            str(site_pkg) + os.pathsep + os.environ.get("PYTHONPATH", "")
        )


def _venv_packages(venv_dir: Path) -> Dict[str, str]:
    """Return ``{normalized_name: version_str}`` for every installed
    package in the framework venv.  Used to skip reinstalling packages
    that are already present (saves ~3 s of pip-startup per script)."""
    site_pkg = venv_site_packages(venv_dir)
    if not site_pkg or not site_pkg.is_dir():
        return {}
    out: Dict[str, str] = {}
    for dist_info in site_pkg.glob("*.dist-info"):
        metadata = dist_info / "METADATA"
        if not metadata.is_file():
            continue
        try:
            text = metadata.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        name = ""
        version = ""
        for line in text.splitlines():
            low = line.lower()
            if not name and low.startswith("name:"):
                name = line.split(":", 1)[1].strip().lower()
            elif low.startswith("version:"):
                version = line.split(":", 1)[1].strip()
        if name:
            out[name] = version
    return out


def install_packages(packages: List[str], *, quiet: bool = True) -> Path | None:
    """Install the given packages into the framework venv (creating it if
    needed) and return the venv directory, or None on failure."""
    if os.environ.get("DONT_INSTALL_MODULES"):
        _install_debug("install_packages: DONT_INSTALL_MODULES is set, skip")
        return None
    venv_dir = _resolve_venv_dir()
    _install_debug(
        f"install_packages: packages={list(packages)} venv_dir={venv_dir}"
    )
    if not _create_venv(venv_dir):
        return None
    try:
        rc = _pip(venv_dir, "install", *packages, quiet=quiet)
    except KeyboardInterrupt:
        print("install_packages cancelled by user", file=sys.stderr)
        return None
    if rc != 0:
        return None
    return venv_dir


def _run_in_venv(venv_dir: Path, args: List[str]) -> int:
    """Re-exec the current script inside the venv python if we're not
    already running there. Returns the new exit code (or 0 if no re-exec
    happened)."""
    py = venv_dir / "bin" / "python"
    if not py.exists():
        print(f"❌ venv python not found at {py}")
        return 20
    if Path(sys.executable).resolve() == py.resolve():
        return 0  # already inside the venv
    print(f"➡️  Re-executing inside venv: {py}")
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(venv_dir)
    proc = subprocess.run([str(py), *args], env=env)
    return proc.returncode


def ensure_venv() -> Path:
    """Make sure the venv exists and we are running inside it.

    Returns the venv directory. If we are not yet inside, the script
    re-execs itself in the venv and the *new* process exits; the caller
    in the *old* process will see the re-execed exit code via
    ``run_in_venv_or_exit``.
    """
    venv_dir = _resolve_venv_dir()
    if not _create_venv(venv_dir):
        print(f"❌ Failed to create venv at {venv_dir}")
        sys.exit(20)
    return venv_dir


def ensure_dependencies(*, include_tests: bool = True,
                         venv_dir: Path | None = None) -> Path:
    """Create venv if needed, install requirements, and ensure the venv's
    site-packages is on sys.path.

    The venv on this machine has its `python` binary as a symlink to the
    system python (`/usr/bin/python3.13`), so a naive ``sys.executable``
    comparison always reports "already inside". Instead we detect by
    checking whether the venv's ``site-packages`` is already importable
    for a sentinel package, and if not we prepend it to ``sys.path``.
    """
    _install_debug(
        f"================ ensure_dependencies: START ================"
    )
    if os.environ.get("DONT_INSTALL_MODULES"):
        _install_debug("ensure_dependencies: DONT_INSTALL_MODULES is set, skip")
        return Path(sys.prefix)

    venv_dir = venv_dir or _resolve_venv_dir()
    _install_debug(
        f"ensure_dependencies: venv_dir={venv_dir} include_tests={include_tests}"
    )
    if not _create_venv(venv_dir):
        sys.exit(20)

    # Make the venv's site-packages importable.
    add_venv_to_path(venv_dir)

    # Decide if we need to install.
    req_main = REPO_ROOT / "requirements.txt"
    req_test = REPO_ROOT / "test_requirements.txt"

    want_test = include_tests or os.environ.get("install_tests")
    hash_main = _hash_file(req_main)
    hash_test = _hash_file(req_test) if want_test else ""

    hash_file_main = venv_dir / "hash_main"
    hash_file_test = venv_dir / "hash_test"

    need_main = hash_file_main.exists() and hash_file_main.read_text().strip() != hash_main
    need_test = want_test and (
        hash_file_test.exists() and hash_file_test.read_text().strip() != hash_test
    )
    no_main_hash = not hash_file_main.exists() and req_main.exists()
    no_test_hash = want_test and not hash_file_test.exists() and req_test.exists()
    yaml_ok = not req_main.exists() or _venv_can_import(venv_dir, "yaml")

    _install_debug(
        f"ensure_dependencies: hashes main={hash_main[:8]} test={hash_test[:8]} "
        f"need_main={need_main} need_test={need_test} "
        f"no_main_hash={no_main_hash} no_test_hash={no_test_hash} "
        f"yaml={yaml_ok}"
    )
    if need_main or need_test or no_main_hash or no_test_hash or not yaml_ok:
        print("Installing dependencies (this may take a while)...")
        # Lock so concurrent smoke-test workers don't both try to pip-install
        # into the same venv at the same time (which corrupts the site-packages
        # and makes every subsequent import fail).
        with _VenvLock(venv_dir):
            if req_main.exists():
                # Guardrail: ALWAYS route through the Rich progress-bar child so
                # pip's raw `━━━` output is never shown while things are healthy.
                if not _install_requirements_rich(venv_dir, req_main, "requirements"):
                    print("❌ Failed to install main requirements.", file=sys.stderr)
                    sys.exit(20)
            if want_test and req_test.exists():
                if not _install_requirements_rich(venv_dir, req_test, "test requirements"):
                    print("❌ Failed to install test requirements.", file=sys.stderr)
                    sys.exit(20)

            if req_main.exists():
                hash_file_main.write_text(hash_main)
            if want_test and req_test.exists():
                hash_file_test.write_text(hash_test)
        print("✅ Dependencies installed.")
    else:
        _install_debug(
            "ensure_dependencies: hashes match -> SKIP install "
            "(this is the fast path on a warm venv)"
        )
    _install_debug(
        f"================ ensure_dependencies: END (venv={venv_dir}) "
        f"==============="
    )
    return venv_dir


if __name__ == "__main__":
    ensure_dependencies()
