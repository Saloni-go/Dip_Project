import numpy as np

from ffpp_dip.sampling.sampler import stable_seed, uniform_indices


def test_uniform_centres():
    assert uniform_indices(100, 4).tolist() == [12, 37, 62, 87]


def test_bounds_unique_sorted():
    for n in (1, 7, 40, 397, 1000):
        for k in (1, 5, 32, 64):
            for margin in (0, 3):
                idx = uniform_indices(n, k, margin)
                usable = n - 2 * margin
                assert len(idx) == (min(k, usable) if usable > 0 else 0)
                if len(idx):
                    assert idx.min() >= margin and idx.max() < n - margin
                    assert np.all(np.diff(idx) > 0)


def test_short_video_returns_every_usable_frame():
    assert uniform_indices(5, 32).tolist() == [0, 1, 2, 3, 4]
    assert uniform_indices(4, 3, margin_frames=2).tolist() == []
    assert uniform_indices(None, 3).tolist() == []


def test_jitter_is_deterministic_and_seeded():
    a = uniform_indices(500, 16, jitter=True, seed=stable_seed(2026, "000"))
    b = uniform_indices(500, 16, jitter=True, seed=stable_seed(2026, "000"))
    c = uniform_indices(500, 16, jitter=True, seed=stable_seed(2026, "001"))
    assert a.tolist() == b.tolist() and a.tolist() != c.tolist()
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 500


def test_stable_seed_is_process_independent():
    # sha256-based, so this exact value must never change between runs/machines
    assert stable_seed(2026, "000") == stable_seed("2026", "000")
    assert stable_seed(2026, "000") == int.from_bytes(__import__("hashlib").sha256(b"2026|000").digest()[:8], "little")
