"""Work around pystk dlopen()-ing the unversioned "libEGL.so".

Most distros only ship libEGL.so.1 unless the -dev package is installed
(apt: libegl-dev). Without it pystk segfaults inside pystk.init(). glibc reads
LD_LIBRARY_PATH once at startup, so we point it at a symlink and re-exec.
"""
import ctypes
import ctypes.util
import os
import sys
from pathlib import Path

_REEXEC_FLAG = "TUXKART_WM_EGL_REEXEC"


def ensure_libegl():
    """Call before importing pystk. May re-exec the current process."""
    try:
        ctypes.CDLL("libEGL.so")
        return
    except OSError:
        pass
    if os.environ.get(_REEXEC_FLAG):
        raise RuntimeError("libEGL.so still not loadable after re-exec; install libegl-dev")

    shim_dir = Path(sys.prefix) / "egl"
    shim = shim_dir / "libEGL.so"
    if not shim.exists():
        shim_dir.mkdir(exist_ok=True)
        shim.symlink_to(_loaded_path(ctypes.util.find_library("EGL")))

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(shim_dir), env.get("LD_LIBRARY_PATH")]))
    env[_REEXEC_FLAG] = "1"
    os.execve(sys.executable, sys.orig_argv, env)


def _loaded_path(soname):
    """Absolute path the dynamic linker picks for a soname like libEGL.so.1."""
    if soname is None:
        raise RuntimeError("no EGL library found; install an EGL driver (e.g. libegl1)")
    ctypes.CDLL(soname)
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        name = Path(path).name
        if name == soname or name.startswith(soname + "."):  # maps lists the resolved file, e.g. libEGL.so.1.1.0
            return path
    raise RuntimeError(f"loaded {soname} but could not find it in /proc/self/maps")
