/* LD_PRELOAD shim: report DESMUME_CORES online CPUs to the process. DeSmuME sizes its
 * software rasterizer's thread pool from sysconf(_SC_NPROCESSORS_ONLN), which is every
 * CPU of the machine; with one emulator per worker that is hundreds of threads fighting
 * over the cores. See emulator.limit_threads. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>

long sysconf(int name) {
    static long (*real)(int);
    if (!real) real = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    if (name == _SC_NPROCESSORS_ONLN || name == _SC_NPROCESSORS_CONF) {
        const char *n = getenv("DESMUME_CORES");
        if (n && atol(n) > 0) return atol(n);
    }
    return real(name);
}
