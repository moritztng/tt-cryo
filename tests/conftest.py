import pytest


def pytest_addoption(parser):
    parser.addoption("--chip", type=int, default=None, help="/dev/tenstorrent index; the device test runs only when this is given")


@pytest.fixture
def chip(request):
    n = request.config.getoption("--chip")
    if n is None:
        pytest.skip("device test needs --chip N")
    return n
