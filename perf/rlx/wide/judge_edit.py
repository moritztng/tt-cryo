#!/usr/bin/env python3
"""judge_edit.py <relion src dir>: the backprojected volume (and the per-orientation rows, when the tree has them)
accumulate in double; every product that is added stays as the tree computes it. Used to tell whether a map
difference between two float32 builds comes from the order of float32 adds. Not a build anyone runs for speed."""
import re, sys
from pathlib import Path
S = Path(sys.argv[1])
def sub(rel, pairs):
    p = S / rel; t = p.read_text(); n = 0
    for a, b, want in pairs:
        t, k = re.subn(a, b, t); n += k
        if want is not None and k != want: sys.exit("%s: %r matched %d, expected %d" % (rel, a, k, want))
    p.write_text(t); print(rel, n)
rows = "struct AccOrientRows" in (S / "acc/acc_backprojector.h").read_text()
sub("acc/settings.h", [(r"\Z", "\ntypedef double BPFLOAT;   // judge build: volume and row accumulators\n", 1)])
sub("acc/acc_backprojector.h", [
    (r"XFLOAT \*d_mdlReal, \*d_mdlImag, \*d_mdlWeight;", "BPFLOAT *d_mdlReal, *d_mdlImag, *d_mdlWeight;", 1),
    (r"void getMdlDataPtrs\(XFLOAT \*& real, XFLOAT \*& imag, XFLOAT \*& weights\)", "void getMdlDataPtrs(BPFLOAT *& real, BPFLOAT *& imag, BPFLOAT *& weights)", 1),
    (r"std::mutex m; XFLOAT \*v;", "std::mutex m; BPFLOAT *v;", 1 if rows else 0),
    (r"r->v = \(XFLOAT \*\)calloc\(n, sizeof\(XFLOAT\)\)", "r->v = (BPFLOAT *)calloc(n, sizeof(BPFLOAT))", 1 if rows else 0)])
sub("acc/acc_backprojector_impl.h", [
    (r"\(XFLOAT \*\)allocHugePages\(3 \* mdlXYZ \* sizeof\(XFLOAT\)\)", "(BPFLOAT *)allocHugePages(3 * mdlXYZ * sizeof(BPFLOAT))", 1),
    (r"\(size_t\)mdlXYZ \* sizeof\(XFLOAT\) \* 3", "(size_t)mdlXYZ * sizeof(BPFLOAT) * 3", None),
    (r"XFLOAT \*v = d_mdlReal;", "BPFLOAT *v = d_mdlReal;", None),
    (r"XFLOAT \*q = v \+", "BPFLOAT *q = v +", None),
    (r"memset\(d_mdlReal, 0, 3 \* mdlXYZ \* sizeof\(XFLOAT\)\)", "memset(d_mdlReal, 0, 3 * mdlXYZ * sizeof(BPFLOAT))", 1),
    (r"getMdlDataPtrs\(XFLOAT \*& r, XFLOAT \*& i, XFLOAT \*& w\)", "getMdlDataPtrs(BPFLOAT *& r, BPFLOAT *& i, BPFLOAT *& w)", 1)])
sub("acc/cpu/cpu_kernels/BP.h", [
    (r"XFLOAT ?\* ?g_model_(real|imag|weight)", r"BPFLOAT *g_model_\1", None),
    (r"XFLOAT \*v = row->v;", "BPFLOAT *v = row->v;", 1 if rows else 0),
    (r"const XFLOAT \*a = r->v \+ \(size_t\)iy \* img_x;\n\s*memcpy\(real, a, sizeof\(XFLOAT\) \* xmax\);\n\s*memcpy\(imag, a \+ img_xy, sizeof\(XFLOAT\) \* xmax\);\n\s*memcpy\(Fweight, a \+ 2 \* img_xy, sizeof\(XFLOAT\) \* xmax\);",
     "const BPFLOAT *a = r->v + (size_t)iy * img_x;\n\t\t\t\t\tfor (int k = 0; k < xmax; k++) { real[k] = a[k]; imag[k] = a[k + img_xy]; Fweight[k] = a[k + 2 * img_xy]; }", 1 if rows else 0)])
# the record-only second backprojection writes a float volume of its own; the judge build never records
sub("acc/acc_helper_functions_impl.h", [(r"#ifdef _TT_ENABLED\n(\s*// TT_RELION_RECORD_SUMS only: the same kernel once more)", r"#if 0\n\1", 1)])
for f in ("ml_optimiser.cpp", "ml_optimiser_mpi.cpp"):
    sub(f, [(r"XFLOAT \*(reals|imags|weights) = NULL;", r"BPFLOAT *\1 = NULL;", 3)])
