import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from orav_bench.io import cache_lock


def test_cache_lock_excludes_competing_writer_and_releases_on_error(tmp_path):
    started = threading.Event()
    acquired = threading.Event()

    def writer():
        started.set()
        with cache_lock(tmp_path):
            acquired.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="interrupted"):
            with cache_lock(tmp_path):
                future = pool.submit(writer)
                assert started.wait(5)
                assert not acquired.wait(0.1)
                raise RuntimeError("interrupted")
        future.result(timeout=5)
    assert acquired.is_set()
