"""The bridge's shared segment loses its name when the server attaches, and both sides keep the memory."""
import os
import subprocess
import sys

import numpy as np

SERVER = """
import sys
from multiprocessing import shared_memory
import numpy as np
shm = shared_memory.SharedMemory(name=sys.argv[1])
shm.unlink()                                    # the device server's two lines
buf = np.ndarray((int(sys.argv[2]),), np.float32, shm.buf)
print(float(buf.sum()), flush=True)
sys.stdin.readline()
print(float(buf.sum()), flush=True)
"""


def test_segment_name_goes_when_the_server_attaches():
    from tt_relion.relion import _Server
    s = object.__new__(_Server)
    s.shm = None
    buf = s._segment(4 * 1024)
    name = s.shm.name
    buf[:] = 1
    p = subprocess.Popen([sys.executable, "-c", SERVER, name, "1024"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    assert float(p.stdout.readline()) == 1024
    assert not os.path.exists("/dev/shm/" + name)
    buf[:] = 2                                  # a later request on the same segment still reaches the server
    p.stdin.write("\n")
    p.stdin.flush()
    assert float(p.stdout.readline()) == 2048
    assert p.communicate()[1] == "" and p.returncode == 0
    assert s._segment(4 * 512).size == 512 and s.shm.name == name       # a smaller request reuses it
    del buf
    past = s.shm.size + 4                       # segments are reserved with headroom: ask past all of it
    big = s._segment(past)                      # a larger one replaces it; the old one was already unlinked
    assert s.shm.name != name and big.size == past // 4 and s.shm.size >= past
    del big
    os.unlink("/dev/shm/" + s.shm.name)         # this one never met a server
    s.shm.close()


def test_stdin_peek_sees_the_next_line_without_taking_it():
    """device_server._Stdin (TT_RELION_OVERLAP): peek returns the next whole line once it has arrived and never
    waits; the iteration still yields every line once, in order."""
    import os

    from tt_relion.device_server import _Stdin
    r, w = os.pipe()
    s = _Stdin(r)
    assert s.peek() is None
    os.write(w, b'{"a": 1}\n{"b"')
    assert s.peek() == '{"a": 1}'
    it = iter(s)
    assert next(it) == '{"a": 1}'
    assert s.peek() is None             # half a line
    os.write(w, b': 2}\n')
    assert s.peek() == '{"b": 2}' and s.peek() == '{"b": 2}'
    os.close(w)
    assert list(it) == ['{"b": 2}']
