import pytest


def pytest_addoption(parser):
    parser.addoption("--chip", type=int, default=0, help="/dev/tenstorrent index for the device test")


@pytest.fixture
def chip(request):
    return request.config.getoption("--chip")
