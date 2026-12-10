"""Beat grid + drop finder for any track.

    python analyze_audio.py <audio file> <out.json>

Fits a constant grid (hype tracks are quantised): tempo and phase are found by maximising onset energy on the grid,
then the DROP is the beat where the low-end energy jumps the most. Output: grid (beat times), beat_dur, drop_beat.
"""
import json, sys
import numpy as np
import librosa

path, out = sys.argv[1], sys.argv[2]
y, sr = librosa.load(path, sr=22050, mono=True)
hop = 256
onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
ot = librosa.frames_to_time(np.arange(len(onset)), sr=sr, hop_length=hop)
_tempo = getattr(getattr(librosa.feature, "rhythm", librosa.feature), "tempo", None) or getattr(librosa.feature, "tempo")
tempo = float(np.atleast_1d(_tempo(onset_envelope=onset, sr=sr, hop_length=hop))[0])
d0 = 60.0 / tempo
while d0 > 0.56: d0 /= 2
while d0 < 0.36: d0 *= 2
dur = len(y) / sr

def score(d, off):
    ts = np.arange(off, dur - 0.2, d)
    return float(np.interp(ts, ot, onset).sum()) / len(ts)

best = (-1, d0, 0.0)
for d in d0 * (1 + np.arange(-0.03, 0.0301, 0.0005)):
    for off in np.arange(0, d, 0.005):
        s = score(d, off)
        if s > best[0]: best = (s, d, off)
_, d, off = best; d = float(d); off = float(off)
grid = np.arange(off, dur - 0.2, d)

low = librosa.effects.preemphasis(y, coef=-0.97)               # low-pass-ish: emphasise bass
rms = librosa.feature.rms(y=low, hop_length=hop)[0]
rt = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
be = np.array([rms[(rt >= t) & (rt < t + d)].mean() if ((rt >= t) & (rt < t + d)).any() else 0 for t in grid])
drop, best_ratio = 8, 0.0
for i in range(8, len(be) - 8):
    r = be[i:i + 4].mean() / max(be[i - 8:i].mean(), 1e-6)
    if r > best_ratio: best_ratio, drop = r, i
json.dump({"file": path, "tempo": 60.0 / d, "beat_dur": d, "offset": off, "grid": [round(float(t), 4) for t in grid],
           "drop_beat": int(drop), "drop_ratio": round(float(best_ratio), 2), "duration": float(dur)}, open(out, "w"))
print(f"tempo {60.0 / d:.1f} bpm, beat {d:.4f}s, phase {off:.3f}s, drop at beat {drop} ({grid[drop]:.2f}s, x{best_ratio:.1f} energy), {len(grid)} beats")
