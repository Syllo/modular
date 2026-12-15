// LD_PRELOAD shim: opens of /proc/cpuinfo read $FAKE_CPUINFO instead.
//
// MAX compiles CPU kernels for the host CPU that LLVM detects from the
// "CPU part" line of /proc/cpuinfo. LLVM doesn't know part 0x002 (the
// Snapdragon X2 Elite board we tested), so MAX falls back to CPU `generic`
// and loses dot product, I8MM and SVE. Pointing FAKE_CPUINFO at a copy of
// /proc/cpuinfo with part 0x001 makes LLVM pick `oryon-1` instead (I8MM and
// dot product, no SVE). See FINDINGS.md, finding 11.
//
//   sed 's/^CPU part\t: 0x002/CPU part\t: 0x001/' /proc/cpuinfo > cpuinfo_oryon1
//   LD_PRELOAD=build/cpuinfo_shim.so FAKE_CPUINFO=$PWD/cpuinfo_oryon1 \
//     MODULAR_CACHE_DIR=/tmp/max_cache_oryon1 python ...
//
// Only for experiments: everything in the process, and its children, sees
// the fake file.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

static const char *redirect(const char *path) {
  const char *fake = getenv("FAKE_CPUINFO");
  if (fake && path && strcmp(path, "/proc/cpuinfo") == 0)
    return fake;
  return path;
}

#define MODE_ARG                                                               \
  mode_t mode = 0;                                                             \
  if (flags & (O_CREAT | O_TMPFILE)) {                                         \
    va_list ap;                                                                \
    va_start(ap, flags);                                                       \
    mode = va_arg(ap, int);                                                    \
    va_end(ap);                                                                \
  }

int open(const char *path, int flags, ...) {
  MODE_ARG
  int (*real)(const char *, int, ...) = dlsym(RTLD_NEXT, "open");
  return real(redirect(path), flags, mode);
}
int open64(const char *path, int flags, ...) {
  MODE_ARG
  int (*real)(const char *, int, ...) = dlsym(RTLD_NEXT, "open64");
  return real(redirect(path), flags, mode);
}
int openat(int dirfd, const char *path, int flags, ...) {
  MODE_ARG
  int (*real)(int, const char *, int, ...) = dlsym(RTLD_NEXT, "openat");
  return real(dirfd, redirect(path), flags, mode);
}
int openat64(int dirfd, const char *path, int flags, ...) {
  MODE_ARG
  int (*real)(int, const char *, int, ...) = dlsym(RTLD_NEXT, "openat64");
  return real(dirfd, redirect(path), flags, mode);
}
FILE *fopen(const char *path, const char *m) {
  FILE *(*real)(const char *, const char *) = dlsym(RTLD_NEXT, "fopen");
  return real(redirect(path), m);
}
FILE *fopen64(const char *path, const char *m) {
  FILE *(*real)(const char *, const char *) = dlsym(RTLD_NEXT, "fopen64");
  return real(redirect(path), m);
}
