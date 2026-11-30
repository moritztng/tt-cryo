#!/usr/bin/env python3
"""Every 60 s: cores used over a 10 s span by relion_refine, tt_relion.device_server and everything else (D170.1).
usage: foreign_cpu.py <pid to follow>"""
import os, sys, time
HZ = os.sysconf("SC_CLK_TCK")
def snap():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            s = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            c = open(f"/proc/{p}/cmdline").read().replace("\0", " ")
        except OSError: continue
        out[p] = (int(s[11]) + int(s[12]), c or "[kernel]")
    return out
def cls(c):
    return "relion" if "relion_refine" in c else "server" if "tt_relion.device_server" in c else "other"
follow = int(sys.argv[1])
while os.path.exists(f"/proc/{follow}"):
    a = snap(); time.sleep(10); b = snap()
    tot = {"relion": 0.0, "server": 0.0, "other": 0.0}; top = (0.0, "")
    for p, (t, c) in b.items():
        d = (t - a.get(p, (t,))[0]) / HZ / 10
        k = cls(c); tot[k] += d
        if k == "other" and d > top[0]: top = (d, c[:60])
    print(time.strftime("%FT%TZ", time.gmtime()), "relion %.1f server %.1f foreign %.1f" % (tot["relion"], tot["server"], tot["other"]), "top_foreign %.1f %s" % top, flush=True)
    time.sleep(50)
