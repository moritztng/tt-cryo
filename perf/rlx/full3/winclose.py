"""Close every open line of one slug in HOLDER.windows: a running line ends now, a line that has not begun ends at its start.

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
    if m and "CLOSED" not in line and m.group(3) > now:
        line = "%s%s %s%s CLOSED EARLY %s by %s (%s): the chips are free\n" % (
            m.group(1), m.group(2), max(now, m.group(2)), m.group(4), now, slug, reason)
    out.append(line)
open(path, "w").writelines(out)
