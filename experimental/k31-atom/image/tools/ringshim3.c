// ringshim3.c -- (dp16ep16 kit; ringshim2.c + mode "lib") LD_PRELOAD: move mori's ionic CQ/SQ/RQ ring allocations from VRAM to hipHostMalloc memory (kernel can pin it).
// RINGSHIM_MODE = callsite (default): only calls made from IonicDeviceContext::pd_alloc_device_uncached (ionic.cpp:534) are redirected
//                 size     : every hipDeviceMallocUncached request <= RINGSHIM_MAX (old ringshim.c behaviour, default 64 MiB)
//                 sizes    : only requests whose size is in RINGSHIM_SIZES (comma list)
//                 lib      : requests <= RINGSHIM_MAX whose immediate caller lives in a shared object whose path contains
//                            RINGSHIM_LIB (default "mori"): mori's rings, per-QP atomic buffer and small symmetric blocks, but
//                            not RCCL's / aiter's uncached flag buffers (redirecting those breaks RCCL: "HIP failure: invalid argument")
//                 off      : redirect nothing (log only)
// Logs the first 16 distinct (caller symbol, size, redirected) tuples per process to stderr as "[ringshim3] ...".
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef int hipError_t;
static hipError_t (*real_ext)(void**, size_t, unsigned), (*real_free)(void*), (*host_malloc)(void**, size_t, unsigned), (*host_free)(void*);
static void* tbl[1 << 16]; static int ntbl; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct { char sym[96]; size_t size; int redir; unsigned n; } seen[16]; static int nseen;
static void init(void) {
  if (real_ext) return;
  real_ext = dlsym(RTLD_NEXT, "hipExtMallocWithFlags"); real_free = dlsym(RTLD_NEXT, "hipFree");
  host_malloc = dlsym(RTLD_NEXT, "hipHostMalloc"); host_free = dlsym(RTLD_NEXT, "hipHostFree");
}
static void note(const char* sym, size_t size, int redir) {
  for (int i = 0; i < nseen; i++) if (seen[i].size == size && seen[i].redir == redir && !strcmp(seen[i].sym, sym)) { seen[i].n++; return; }
  if (nseen < 16) { snprintf(seen[nseen].sym, 96, "%s", sym); seen[nseen].size = size; seen[nseen].redir = redir; seen[nseen].n = 1; nseen++;
    fprintf(stderr, "[ringshim3] pid %d first: caller=%s size=%zu -> %s\n", getpid(), sym, size, redir ? "hipHostMalloc" : "VRAM"); }
}
hipError_t hipExtMallocWithFlags(void** p, size_t size, unsigned flags) {
  init();
  if (flags != 0x3 || !host_malloc) return real_ext(p, size, flags);
  Dl_info di; const char* sym = "?";
  const char* obj = "?";
  if (dladdr(__builtin_return_address(0), &di)) { if (di.dli_sname) sym = di.dli_sname; if (di.dli_fname) obj = di.dli_fname; }
  const char* mode = getenv("RINGSHIM_MODE"); if (!mode) mode = "callsite";
  int redir = 0;
  if (!strcmp(mode, "callsite")) redir = strstr(sym, "pd_alloc_device_uncached") != NULL;
  else if (!strcmp(mode, "size")) { const char* lim = getenv("RINGSHIM_MAX"); redir = size <= (lim ? strtoull(lim, 0, 0) : (64ull << 20)); }
  else if (!strcmp(mode, "lib")) { const char* lim = getenv("RINGSHIM_MAX"); const char* lib = getenv("RINGSHIM_LIB");
    redir = size <= (lim ? strtoull(lim, 0, 0) : (64ull << 20)) && strstr(obj, lib ? lib : "mori") != NULL; sym = obj; }
  else if (!strcmp(mode, "sizes")) { const char* s = getenv("RINGSHIM_SIZES"); while (s && *s) { if (strtoull(s, 0, 0) == size) redir = 1; s = strchr(s, ','); if (s) s++; } }
  const char* hf = getenv("RINGSHIM_HOSTFLAGS"); unsigned hflags = hf ? strtoul(hf, 0, 0) : 0x40000000u; /* hipHostMallocCoherent */
  hipError_t e = -1;
  pthread_mutex_lock(&mu); note(sym, size, redir); pthread_mutex_unlock(&mu);
  if (redir) {
    e = host_malloc(p, size, hflags);
    if (e == 0) { pthread_mutex_lock(&mu); if (ntbl < (1 << 16)) tbl[ntbl++] = *p; pthread_mutex_unlock(&mu); return 0; }
    fprintf(stderr, "[ringshim3] pid %d hipHostMalloc(%zu) failed rc=%d, falling back to VRAM\n", getpid(), size, e);
  }
  return real_ext(p, size, flags);
}
hipError_t hipFree(void* p) {
  init(); int hit = 0;
  pthread_mutex_lock(&mu);
  for (int i = 0; i < ntbl; i++) if (tbl[i] == p) { tbl[i] = tbl[--ntbl]; hit = 1; break; }
  pthread_mutex_unlock(&mu);
  return hit ? host_free(p) : real_free(p);
}
