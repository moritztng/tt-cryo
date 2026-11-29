"""Close every open rlx-full2 line in HOLDER.windows: a running line ends now, a line that has not begun ends at its start.

usage: winclose.py <reason> [windows file]
"""
import os
import re
import sys
import time

path = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/fleet/HOLDER.windows")
now = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
out = []
for line in open(path):
    m = re.match(r"(rlx-full2 )(\S+) (\S+)(.*)", line.rstrip("\n"))
    if m and "CLOSED" not in line and m.group(3) > now:
        end = max(now, m.group(2))
        line = "%s%s %s%s CLOSED EARLY %s by rlx-full2 wfull2.sh (%s): the chips are free\n" % (
            m.group(1), m.group(2), end, m.group(4), now, sys.argv[1])
    out.append(line)
open(path, "w").writelines(out)
