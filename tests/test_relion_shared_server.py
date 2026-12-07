"""Host-only unit tests for multi-client shared device_server socket mode."""

from pathlib import Path

from tt_cryo.refine import device_server, relion


def _make_stub_server(chip="0"):
    srv = relion._Server.__new__(relion._Server)
    srv.chip = chip
    return srv


def test_device_server_accepts_listen_and_idle_exit_flags():
    """Verify --listen and --idle-exit flags are present in device_server.py."""
    src = Path(device_server.__file__).read_text()
    assert "--listen" in src
    assert "--idle-exit" in src
    assert "selectors.DefaultSelector" in src


def test_shared_sock_path_auto_mpi_single_chip(monkeypatch):
    """Under MPI (>1 rank) with no per-rank chip map, _shared_sock_path returns a shared path."""
    monkeypatch.delenv("TT_RELION_SERVER_SOCK", raising=False)
    monkeypatch.delenv("RLX_RANK_CHIPS", raising=False)
    monkeypatch.setenv("TT_RELION_SHARED_CHIP", "auto")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "3")
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0")
    p, auto = _make_stub_server("0")._shared_sock_path()
    assert p is not None
    assert auto is True
    assert p.endswith(".sock")


def test_shared_sock_path_disabled_for_single_process(monkeypatch):
    """Single-process runs (no MPI) stay on direct socketpair when SERVER_SOCK is unset."""
    monkeypatch.delenv("TT_RELION_SERVER_SOCK", raising=False)
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.setenv("TT_RELION_SHARED_CHIP", "auto")
    p, auto = _make_stub_server("0")._shared_sock_path()
    assert p is None
    assert auto is False


def test_shared_sock_path_explicit_override(monkeypatch):
    """Explicit TT_RELION_SERVER_SOCK overrides auto detection."""
    monkeypatch.setenv("TT_RELION_SERVER_SOCK", "/tmp/custom_tt_relion.sock")
    p, auto = _make_stub_server("0")._shared_sock_path()
    assert p == "/tmp/custom_tt_relion.sock"
    assert auto is False


def test_shared_sock_path_opt_out(monkeypatch):
    """TT_RELION_SHARED_CHIP=0 disables automatic MPI chip sharing."""
    monkeypatch.delenv("TT_RELION_SERVER_SOCK", raising=False)
    monkeypatch.setenv("TT_RELION_SHARED_CHIP", "0")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "3")
    p, auto = _make_stub_server("0")._shared_sock_path()
    assert p is None
    assert auto is False
