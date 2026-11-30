"""Guest chips (TT_RELION_GUEST): the device server's request loop with an owner on stdin and a guest on the socket,
and the bridge's claim on an idle chip. No device: a stand-in server answers from device_server._requests."""
import os
import socket
import struct
import subprocess
import sys
import time

from tt_relion import relion
from tt_relion.device_server import guest_paths

KEY = "k" * 64
SERVER = """
import os, sys, time
from tt_relion.device_server import _requests
reply = os.fdopen(os.dup(1), "w", buffering=1)
for line, say, segs, guest in _requests(reply, sys.argv[1], lambda: "%s"):
    time.sleep(float(line.split()[1]))
    say("ok %%s %%d\\n" %% (line.split()[0], guest))
""" % KEY


def _serve(chip):
    p = subprocess.Popen([sys.executable, "-c", SERVER, chip], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env=dict(os.environ, TT_RELION_GUEST="1", PYTHONPATH=os.pathsep.join(sys.path)))
    ask = lambda w: (p.stdin.write(w + "\n"), p.stdin.flush(), p.stdout.readline().strip())[2]  # noqa: E731
    assert ask("a 0") == "ok a 0"
    return p, ask


def test_owner_first_and_state():
    chip = "t%d" % os.getpid()
    p, ask = _serve(chip)
    sock, state = guest_paths(chip)
    t, key = struct.unpack("d64s", open(state, "rb").read())
    assert key.decode() == KEY and 0 <= time.time() - t < 5
    c = socket.socket(socket.AF_UNIX)
    c.connect(sock)
    g = c.makefile("rw")
    g.write("slow 0.3\n")
    g.flush()
    time.sleep(0.1)                                 # the guest's request runs: the state reads busy
    assert struct.unpack("d", open(state, "rb").read(8))[0] == float("inf")
    g.write("g2 0\n")                               # waits behind the owner's, though it was written first
    g.flush()
    p.stdin.write("own 0\n")
    p.stdin.flush()
    assert g.readline().strip() == "ok slow 1"
    assert p.stdout.readline().strip() == "ok own 0"
    assert g.readline().strip() == "ok g2 1"
    p.stdin.close()
    assert p.wait(timeout=5) == 0 and not os.path.exists(sock) and not os.path.exists(state)


def test_claim(monkeypatch):
    chip = "u%d" % os.getpid()
    p, ask = _serve(chip)
    monkeypatch.setattr(relion, "_GUEST_IDLE", 0.05)
    a, b = relion._Guest(chip), relion._Guest(chip)     # two ranks
    assert not a.claim(KEY, time.time())                # the owner's request ended a moment ago
    time.sleep(0.1)
    assert not a.claim("x" * 64, time.time())           # another model
    assert a.claim(KEY, time.time()) and a.model_key == KEY
    assert not b.claim(KEY, time.time())                # one guest at a time
    a.release()
    assert b.claim(KEY, time.time())
    b.p.stdin.write("q 0\n")
    b.p.stdin.flush()
    assert b.p.stdout.readline().strip() == "ok q 1"
    b.release()
    assert ask("a 0") == "ok a 0"
    assert not a.claim(KEY, time.time())                # the owner is back
    p.stdin.close()
    p.wait(timeout=5)
    assert not relion._Guest("none").claim(KEY, time.time())
