"""clock.py REFINE_LOG CLOCK_TSV: copy stdin to REFINE_LOG unchanged and stamp RELION's own lines.

RELION prints no clock. Each line of its stdout (chip request and bridge lines left out, progress
bar redraws included) goes to CLOCK_TSV as "<epoch> <text>" with the time its bytes arrived here.
"""
import os, sys, time

skip = (b"TTB ", b"TTP ", b"tt_relion", b"TTPROF")
buf = b""
with open(sys.argv[1], "wb") as log, open(sys.argv[2], "w") as clk:
    while True:
        chunk = os.read(0, 1 << 16)
        if not chunk:
            break
        now = time.time()
        log.write(chunk)
        log.flush()
        *lines, buf = (buf + chunk).replace(b"\r", b"\n").split(b"\n")
        for ln in lines:
            if ln.strip() and not ln.startswith(skip):
                clk.write(f"{now:.3f} {ln.decode(errors='replace')[:200]}\n")
        clk.flush()
