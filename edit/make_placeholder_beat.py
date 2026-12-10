"""Synthetic stand-in track (drill-ish 140 bpm: riser build, then 808 + kick/snare/hats) so the edit can be built and
felt before the real sound is in. NOT the final audio. python make_placeholder_beat.py out.wav"""
import sys, wave
import numpy as np

sr = 44100; bpm = 140; d = 60 / bpm; lead = 0.31; beats = 60
n = int((lead + beats * d + 2) * sr); y = np.zeros(n, np.float32)
rng = np.random.default_rng(1)

def put(t, x, g=1.0):
    i = int(t * sr); j = min(i + len(x), n)
    if i < n: y[i:j] += (x[:j - i] * g).astype(np.float32)

def kick():
    t = np.arange(int(0.35 * sr)) / sr; f = 45 + 95 * np.exp(-t * 28); return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 9)
def snare():
    t = np.arange(int(0.22 * sr)) / sr; return (rng.standard_normal(len(t)) * np.exp(-t * 22) * 0.7 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.5)
def hat():
    t = np.arange(int(0.05 * sr)) / sr; x = rng.standard_normal(len(t)); x = np.diff(x, prepend=0); return x * np.exp(-t * 90) * 0.35
def bass(f, L):
    t = np.arange(int(L * sr)) / sr; return np.sin(2 * np.pi * f * t) * np.minimum(1, t * 80) * np.exp(-t * 2.2)

K, S, Hh = kick(), snare(), hat()
for b in range(beats):
    t = lead + b * d
    if b < 16:                                           # build: soft kick, rising noise riser, hats speed up
        put(t, K, 0.55 + 0.01 * b)
        for h in range(2 if b < 8 else 4): put(t + h * d / (2 if b < 8 else 4), Hh, 0.5)
        if b >= 8:
            m = int(d * sr); r = rng.standard_normal(m) * np.linspace(0, 1, m) ** 2 * (0.04 + 0.012 * (b - 8)); put(t, r)
    else:                                                # drop
        put(t, K, 1.0)
        if b % 2 == 1: put(t, S, 0.9)
        for h in range(4): put(t + h * d / 4, Hh, 0.6 if h % 2 else 0.35)
        put(t, bass([55, 55, 49, 62][(b // 2) % 4], d * 0.95), 0.8)
        if b % 4 == 3: put(t + d * 0.5, K, 0.7)
y /= max(np.abs(y).max(), 1e-6) / 0.9
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((y * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{n / sr:.1f}s")
