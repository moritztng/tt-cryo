"""Close the running lines of one slug in HOLDER.windows. A line that has not begun stays: the reset-only line's close
once took the arm window booked behind it.

usage: winclose.py <slug> <reason> [windows file]
"""
import os
import re
import sys
import time

slug, reason = sys.argv[1], sys.argv[2]
path = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/fleet/HOLDER.windows")
now = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
out = []
for line in open(path):
    m = re.match(r"(%s )(\S+) (\S+)(.*)" % re.escape(slug), line.rstrip("\n"))
    if m and "CLOSED" not in line and m.group(2) <= now < m.group(3):
        line = "%s%s %s%s CLOSED EARLY %s by %s (%s): the chips are free\n" % (
            m.group(1), m.group(2), now, m.group(4), now, slug, reason)
    out.append(line)
open(path, "w").writelines(out)
