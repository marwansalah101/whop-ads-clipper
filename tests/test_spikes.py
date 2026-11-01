import random

from clipper.config import LiveCfg
from clipper.detect.spikes import SpikeDetector

T0 = 1_800_000_000


def chat_log(duration, bursts, base_rate=1.0, burst_rate=15, burst_len=8, seed=1):
    """Fake chat log: Poisson-ish baseline plus bursts at given offsets."""
    rng = random.Random(seed)
    msgs = []
    for s in range(duration):
        n = sum(1 for _ in range(4) if rng.random() < base_rate / 4)
        for b in bursts:
            if b <= s < b + burst_len:
                n += burst_rate
        msgs += [T0 + s + rng.random() for _ in range(n)]
    return sorted(msgs)


def run(det, msgs, duration, audio=None):
    spikes, i = [], 0
    for s in range(duration + 1):
        now = T0 + s
        while i < len(msgs) and msgs[i] < now:
            det.add_message(msgs[i])
            i += 1
        if audio:
            det.add_audio(now - 1, audio(s - 1))
        spikes += det.poll(now)
    return spikes


def test_detects_and_merges_bursts():
    det = SpikeDetector(LiveCfg())
    msgs = chat_log(1300, bursts=[700, 730, 1000])
    spikes = run(det, msgs, 1300)
    assert len(spikes) == 2  # 700 and 730 merge (within 45s); 1000 separate
    assert 700 <= spikes[0].peak - T0 <= 745 and spikes[0].first - T0 >= 699
    assert 1000 <= spikes[1].peak - T0 <= 1010
    assert all(s.z > 3 for s in spikes)


def test_no_spikes_before_baseline_or_in_steady_chat():
    det = SpikeDetector(LiveCfg())
    assert run(det, chat_log(900, bursts=[60]), 900) == []  # burst inside the 120 s warm-up
    det = SpikeDetector(LiveCfg())
    assert run(det, chat_log(1500, bursts=[]), 1500) == []


def test_dead_chat_needs_min_rate():
    det = SpikeDetector(LiveCfg(min_rate=0.5))
    msgs = [T0 + s for s in range(0, 1200, 60)] + [T0 + 800 + k * 0.5 for k in range(2)]
    assert run(det, sorted(msgs), 1200) == []


def test_audio_boost():
    cfg = LiveCfg()
    msgs = chat_log(1200, bursts=[900])
    plain = run(SpikeDetector(cfg), msgs, 1200, audio=lambda s: 0.1)
    loud = run(SpikeDetector(cfg), msgs, 1200, audio=lambda s: 0.5 if 895 <= s <= 910 else 0.1)
    assert len(plain) == len(loud) == 1
    assert not plain[0].audio_boost and loud[0].audio_boost
    assert loud[0].score > plain[0].score


def test_max_six_per_hour():
    bursts = [300 + i * 120 for i in range(9)]
    spikes = run(SpikeDetector(LiveCfg()), chat_log(1500, bursts=bursts), 1500)
    assert len(spikes) == 6
