import numpy as np

from clipper.config import GateCfg, Rules
from clipper.detect.audio import find_peaks
from clipper.detect.variants import choose_window, generate_variants
from clipper.ranges import range_duplicate
from clipper.transcribe import Segment, Word


def _segs(duration):
    segs = []
    t = 0.0
    while t < duration:
        words = [Word(t + i * 0.4, t + i * 0.4 + 0.3, f"w{i}") for i in range(10)]
        segs.append(Segment(t, t + 4.0, " ".join(w.text for w in words), words))
        t += 5.0
    return segs


def test_range_duplicate_rules():
    assert range_duplicate(0, 30, 3, 33, 5, 0.75)        # start shift < 5s
    assert range_duplicate(0, 30, 6, 36, 5, 0.75)        # overlap 24/30 = 0.8 > 0.75
    assert not range_duplicate(0, 30, 10, 40, 5, 0.75)   # overlap 0.67
    assert not range_duplicate(0, 30, 31, 60, 5, 0.75)


def test_find_peaks_nms():
    s = np.zeros(100)
    s[10], s[12], s[50] = 5, 4, 3
    peaks = find_peaks(s, hop_s=1.0, min_distance_s=5, top_k=5, min_value=1)
    assert [p[0] for p in peaks] == [10.5, 50.5]


def test_choose_window_respects_rules():
    rules = Rules(min_s=15, max_s=30)
    s, e = choose_window(100, 300, rules, [], _segs(300))
    assert 15 <= e - s <= 30 and s <= 100 <= e
    assert choose_window(5, 10, rules, [], []) is None  # source shorter than min_s


def test_variants_distinct_and_capped():
    duration = 600.0
    hop = 0.5
    rms = np.full(int(duration / hop), 0.05, dtype=np.float32)
    for t in (60, 200, 350, 500):
        rms[int(t / hop):int((t + 3) / hop)] = 0.8
    rules = Rules(min_s=15, max_s=30)
    gate = GateCfg()
    styles = ["standard", "punch_in", "wait_for_it", "text_theory"]
    vs = generate_variants(duration, rms, hop, [100, 250], _segs(duration), rules, styles, max_variants=12, gate=gate)
    assert len(vs) == 12
    for i, a in enumerate(vs):
        assert rules.min_s <= a.end - a.start <= rules.max_s
        assert 0 <= a.start and a.end <= duration
        for b in vs[i + 1:]:
            distinct = (a.style != b.style) or abs(a.start - b.start) >= gate.min_start_shift_s
            assert distinct
            if a.style == b.style:
                assert not range_duplicate(a.start, a.end, b.start, b.end, gate.min_start_shift_s, gate.max_range_overlap)
    # the loud moments are covered first
    first_four = vs[:4]
    for t in (60, 200, 350, 500):
        assert any(v.start <= t + 1.5 <= v.end for v in first_four)


def test_variants_respect_existing_budget():
    duration, hop = 300.0, 0.5
    rms = np.random.default_rng(0).random(int(duration / hop)).astype(np.float32)
    rules = Rules(min_s=10, max_s=20)
    existing = [(0.0, 20.0, "standard")] * 3
    vs = generate_variants(duration, rms, hop, [], [], rules, ["standard"], max_variants=5, gate=GateCfg(), existing=existing)
    assert len(vs) == 2
