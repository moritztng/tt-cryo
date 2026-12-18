"""Write a ceiling-probe copy of proj_rot_blk16 whose data-mover scatter moves 4 corner words per pixel instead of 8.

python perf/rlx/w33_hack4.py SRC_DIR DST_DIR

Timing only (the other 4 corner planes keep stale words): it measures what an x-pair-packed table (two corners per
32-bit word, 4 loads + 4 stores per pixel) would cost on BRISC + NCRISC, with the cache, tag loop and TRISC unchanged.
"""
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst)
old_ld = "const uint32_t c0 = c[0], c1 = c[1], c2 = c[5], c3 = c[6];"
old_ld2 = "const uint32_t c4 = c[25], c5 = c[26], c6 = c[30], c7 = c[31];"
old_st = ("*p = c0; p += 1024; *p = c1; p += 1024;", "*p = c2; p += 1024; *p = c3; p += 1024;",
          "*p = c4; p += 1024; *p = c5; p += 1024;", "*p = c6; p += 1024; *p = c7;")
for name in ("reader.cpp", "writer.cpp"):
    f = dst / name
    s = f.read_text()
    assert s.count(old_ld2) == 1 and all(s.count(t) == 1 for t in old_st), name
    s = s.replace(old_ld2, "")
    s = s.replace(old_st[1], "*p = c2; p += 1024; *p = c3;").replace(old_st[2], "").replace(old_st[3], "")
    f.write_text(s)
print("hack4 written", dst)
