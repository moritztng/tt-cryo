#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
static inline int tt_floor(float v) { const int t = (int)v; return t - ((float)t > v); }
int main(){ unsigned long bad=0, n=0; 
  for (uint64_t u=0; u < (1ull<<32); u += 1){ uint32_t b=(uint32_t)u; float v; memcpy(&v,&b,4); if (!(std::fabs(v) < 1.0e9f)) continue; n++; if (tt_floor(v) != (int)floorf(v)) { if (bad<5) printf("bad %a\n", v); bad++; } }
  printf("checked %lu floats with |v| < 1e9, mismatches %lu\n", n, bad); return bad!=0; }
