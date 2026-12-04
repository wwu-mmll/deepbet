import pytest

from helpers import open_page


def pytest_addoption(parser):
    parser.addoption('--cpu', action='store_true', help='run the page without WebGPU (WASM nets)')


@pytest.fixture(scope='session')
def cpu(request):
    return request.config.getoption('--cpu')


@pytest.fixture(scope='session')
def page(cpu):
    with open_page(cpu=cpu) as page:
        yield page
