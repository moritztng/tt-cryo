import threading

from tt_cryo.refine import relion


def test_pixel_coords_built_once_when_threads_meet_a_new_grid():
    """Batch threads that reach a new pixel grid together must share one (x, y) pair: a second pair would be dropped
    and its ids, left in _pix_id_set, reused by later arrays, which then hit a stale _support entry."""
    key = (4097, 33, 128, 31)
    relion._pix_coords_cache.pop(key, None)
    n0 = len(relion._pix_id_set)
    gate = threading.Barrier(16)
    got = [None] * 16

    def run(i):
        gate.wait()
        got[i] = relion._pixel_coords(*key)

    th = [threading.Thread(target=run, args=(i,)) for i in range(16)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert all(g is got[0] for g in got)
    assert len(relion._pix_id_set) == n0 + 1
    x, y, _ = got[0]
    assert x.size == y.size == 4097
