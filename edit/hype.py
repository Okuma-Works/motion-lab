"""Beat-synced hype edit from real footage (no CG). Concept HEAT: starts cold and desaturated, warms with every beat,
ignites on the drop. Every cut lands on the grid, every punch impact lands ON a beat, and each impact gets the
treatment real editors use: hit-stop, slow-mo ramp, punch-in zoom, shake, chromatic split, flash, whip into the next shot.

    python hype.py --beats audio/x.json --audio audio/x.wav --out out/hype.mp4 [--preview] [--clips DIR]
"""
import argparse, glob, json, math, os, subprocess, sys
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--beats", required=True); ap.add_argument("--audio", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--clips", default=r"C:\Users\matte\Documents\Claude\Projects\@matteofights\content-bank\real-footage\b-roll\gym")
ap.add_argument("--preview", action="store_true"); ap.add_argument("--sheet", default=None)
A = ap.parse_args()

FPS = 30; W, H = (540, 960) if A.preview else (1080, 1920); S = W / 1080.0
LEAD = 0.10                                   # a cut lands this long before the beat; the punch lands ON the beat
BUILD_BEATS, DROP_BEATS, TAIL_BEATS = int(os.environ.get("BUILD", 8)), int(os.environ.get("DROP", 24)), 2
KEY_REL = (0, 8, 16) if DROP_BEATS >= 24 else (0, 6, 12)

B = json.load(open(A.beats)); grid = B["grid"]; bd = B["beat_dur"]
b0 = max(B["drop_beat"] - BUILD_BEATS, 0)
T0 = grid[b0] - LEAD                          # audio time at output t = 0

# ------------------------------------------------------------------ analyse clips: impact = peak of frame-to-frame energy
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "clip_analysis.json")
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
SKIP = ("respect", "pushup", "lacing", "sitting")
paths = sorted(p for p in glob.glob(os.path.join(A.clips, "*20261202*.mp4")) if not any(k in os.path.basename(p) for k in SKIP))   # Box gym only

def analyse(p):
    cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS); prev = None; e = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(cv2.resize(f, (135, 240)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        e.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    e = np.array(e); sm = np.convolve(e, np.ones(3) / 3, "same"); n = len(e)
    lo, hi = int(0.30 * fps), n - int(0.30 * fps)
    i = lo + int(np.argmax(sm[lo:hi]))
    return dict(fps=fps, n=n, hit=i / fps, energy=float(sm[i]), dur=n / fps)

HITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "clip_hits.json")
pose = json.load(open(HITS)) if os.path.exists(HITS) else {}
for p in paths:
    k = os.path.basename(p)
    if k in pose: cache[k] = pose[k]                       # pose-based impact (fastest wrist) beats frame-diff energy
    elif k not in cache: cache[k] = analyse(p)
os.makedirs(os.path.dirname(CACHE), exist_ok=True); json.dump(cache, open(CACHE, "w"), indent=1)
clips = [dict(path=p, name=os.path.basename(p), **cache[os.path.basename(p)]) for p in paths]

# ------------------------------------------------------------------ casting: quiet gym work in the build, the hardest hits in the drop
CALM = ("warmup-walk", "warmup-ringside", "shadowbox-ringside", "partner-drill-wide", "sparring-stalk", "bag-slips", "partner-drill-side", "sparring-ring-wide")
def moments(c):
    hs = c.get("hits") or [dict(t=c["hit"], e=c["energy"])]
    return [dict(c, hit=h["t"], energy=h["e"]) for h in hs]
calm_clips = [c for c in clips if any(k in c["name"] for k in CALM)]
build = []
for c in sorted(calm_clips, key=lambda c: c["energy"]):
    build.append(dict(c, hit=min(c["dur"] * 0.45, c["dur"] - 0.7)) if "warmup" in c["name"] else moments(c)[0])
build = build[:BUILD_BEATS // 2]
used = {b["name"] for b in build}
hard_clips = [c for c in clips if c["name"] not in used]          # everything not spent in the build feeds the drop
pool = [moments(c)[r] for r in range(2) for c in hard_clips if r < len(moments(c))]
emax = max(m["energy"] for m in pool)
pool = [m for m in pool if m["energy"] >= 0.22 * emax]; pool.sort(key=lambda m: -m["energy"])
order, rest = [], pool[:]
while rest and len(order) < DROP_BEATS:
    pick = next((m for m in rest if all(m["name"] != o["name"] for o in order[-7:])), rest[0])
    order.append(pick); rest.remove(pick)
while len(order) < DROP_BEATS: order.append(order[len(order) % max(len(pool), 1)])
final_m, key_ms, normal_ms = order[0], order[1:4], order[4:]       # strongest closes the edit; next 3 are the slow-mo moments

shots = []
for i, c in enumerate(build):
    shots.append(dict(c=c, beat=b0 + 2 * i, nb=2, power=0.45 + 0.04 * i, heat=0.5, kind="build"))
rel, ki, ni = 0, 0, 0
while rel < DROP_BEATS - 3:
    if rel in KEY_REL and ki < len(key_ms):                          # key moments get 2 beats so the slow-mo can breathe
        shots.append(dict(c=key_ms[ki], beat=b0 + BUILD_BEATS + rel, nb=2, power=1.3, heat=0.5, kind="key")); ki += 1; rel += 2
    else:
        shots.append(dict(c=normal_ms[ni], beat=b0 + BUILD_BEATS + rel, nb=1, power=1.0, heat=0.5, kind="drop")); ni += 1; rel += 1
shots.append(dict(c=final_m, beat=b0 + BUILD_BEATS + rel, nb=TAIL_BEATS + 1, power=1.7, heat=0.5, kind="final"))

def mean_at(c):
    cap = cv2.VideoCapture(c["path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, int(c["hit"] * c["fps"])); ok, f = cap.read()
    if not ok: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, f = cap.read()
    return cv2.resize(f, (135, 240)).reshape(-1, 3).mean(axis=0)
for s_ in shots: s_["mean"] = mean_at(s_["c"])
TARGET = np.median([s_["mean"] for s_ in shots], axis=0)                       # colour-match every clip to the group
for s_ in shots: s_["gain"] = np.clip((TARGET / s_["mean"]) ** 0.75, 0.82, 1.22).astype(np.float32)
for s in shots:
    s["t0"] = grid[s["beat"]] - LEAD - T0; s["t1"] = grid[s["beat"] + s["nb"]] - LEAD - T0
TOTAL = shots[-1]["t1"] + 0.15
N = int(math.ceil(TOTAL * FPS))

# ------------------------------------------------------------------ time map: real speed in, hit-stop, slow-mo, ramp back up
def make_g(kind):
    hold, slow, fast, slow_len = {"build": (0.0, 1.0, 1.0, 0.0), "drop": (0.033, 0.78, 1.12, 0.12),
                                  "key": (0.07, 0.30, 1.25, 0.40), "final": (0.07, 0.28, 1.25, 0.44)}[kind]
    dt = 1 / 600; taus = np.arange(-0.6, 3.5, dt); sp = np.ones_like(taus)
    sp[(taus >= 0) & (taus < hold)] = 0.0
    m = (taus >= hold) & (taus < hold + slow_len); sp[m] = slow
    m = (taus >= hold + slow_len) & (taus < hold + slow_len + 0.30); sp[m] = slow + (fast - slow) * (taus[m] - hold - slow_len) / 0.30
    sp[taus >= hold + slow_len + 0.30] = fast
    g = np.concatenate([[0], np.cumsum(sp[:-1] * dt)]); g -= np.interp(0, taus, g)
    return lambda tau: float(np.interp(tau, taus, g))
G = {k: make_g(k) for k in ("build", "drop", "key", "final")}

# ------------------------------------------------------------------ look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.30 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2).astype(np.float32)[..., None]
rng = np.random.default_rng(7)
GRAIN = [rng.normal(0, 4.5, (H, W, 1)).astype(np.float32) for _ in range(6)]
CURVE = np.clip(((np.arange(256) / 255.0 - 0.035) / 0.965), 0, 1)
CURVE = np.clip(0.5 + (CURVE - 0.5) * 1.14, 0, 1) * 255.0
CURVE = CURVE.astype(np.uint8)

def grade(img, gain):
    f = np.clip(img.astype(np.float32) / 255.0 * gain, 0, 1)
    luma = (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2])[..., None]
    f = luma + (f - luma) * 1.06
    w = np.clip((luma - 0.25) / 0.5, 0, 1); w = w * w * (3 - 2 * w)
    shadow = np.array([1.045, 1.010, 0.965], np.float32); high = np.array([0.965, 1.0, 1.045], np.float32)   # BGR: teal shadows, warm highlights
    f = np.clip(f * (shadow * (1 - w) + high * w), 0, 1)
    out = cv2.LUT((f * 255).astype(np.uint8), CURVE).astype(np.float32)
    small = cv2.resize(out, (max(W // 8, 1), max(H // 8, 1)), interpolation=cv2.INTER_AREA)
    hi = np.clip(small - 175, 0, None); hi = cv2.GaussianBlur(hi, (0, 0), 6)
    out += cv2.resize(hi, (W, H), interpolation=cv2.INTER_LINEAR) * 0.7
    return out * VIG

def affine(img, z, dx, dy, rot):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def whip(img, k, from_end, sign):
    """k = frames since cut (or until it), strongest right at the cut"""
    L = [120, 70, 28][k]; off = [0.20, 0.08, 0.02][k] * W * sign * (1 if not from_end else -1)
    img = affine(img, 1.02, off * (1 if from_end else -1), 0, 0)
    return cv2.blur(img, (max(int(L * S) | 1, 3), 1))

# ------------------------------------------------------------------ decode helpers
cache_frames = {"key": None, "frames": {}}
def load_window(s):
    c = s["c"]; fps = c["fps"]; g = G[s["kind"]]
    ts = [c["hit"] + g((f / FPS) - LEAD) for f in range(int((s["t1"] - s["t0"]) * FPS) + 2)]
    i0 = max(int(math.floor(min(ts) * fps)) - 1, 0); i1 = min(int(math.ceil(max(ts) * fps)) + 1, c["n"] - 1)
    cap = cv2.VideoCapture(c["path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, i0); fr = {}
    for i in range(i0, i1 + 1):
        ok, f = cap.read()
        if not ok: break
        fr[i] = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) if f.shape[1] != W else f
    cache_frames["key"] = id(s); cache_frames["frames"] = fr

def src_frame(s, t_src):
    c = s["c"]; fr = cache_frames["frames"]; f = min(max(t_src * c["fps"], 0), c["n"] - 1.001); i = int(f); a = f - i
    lo = max(i, min(fr)) if i not in fr else i; lo = min(lo, max(fr)); hi = min(lo + 1, max(fr))
    if a < 0.02 or lo == hi: return fr[lo]
    return cv2.addWeighted(fr[lo], 1 - a, fr[hi], a, 0)

# ------------------------------------------------------------------ render
audio_fade = f"afade=t=in:d=0.12,afade=t=out:st={TOTAL - 0.6:.2f}:d=0.6"
ff = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
      "-ss", f"{max(T0, 0):.3f}", "-t", f"{TOTAL:.3f}", "-i", A.audio, "-af", audio_fade,
      "-c:v", "libx264", "-preset", "medium", "-crf", "17" if not A.preview else "23", "-pix_fmt", "yuv420p",
      "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", A.out]
proc = subprocess.Popen(ff, stdin=subprocess.PIPE)
sheet = []
cur = None; rn = np.random.default_rng(3)
for k in range(N):
    t = k / FPS
    si = max(j for j, s in enumerate(shots) if s["t0"] <= t) if t >= shots[0]["t0"] else 0
    s = shots[si]
    if cache_frames["key"] != id(s): load_window(s);
    u = t - s["t0"]; tau = u - LEAD; kf = int(round(tau * FPS))
    frame = src_frame(s, s["c"]["hit"] + G[s["kind"]](tau)).copy()
    if kf == 0 and A.sheet: sheet.append(cv2.resize(frame, (162, 288)))
    p = s["power"]
    z = 1.0 + 0.04 * (u / max(s["t1"] - s["t0"], 0.2)) + (0.12 * p * math.exp(-max(kf, 0) / 3.0) if kf >= 0 else 0.015 * (1 + tau / LEAD))
    dx = dy = rot = 0.0
    if 0 <= kf < 12:
        A_ = 30 * p * math.exp(-kf / 4.0) * S; ph = rn.uniform(0, 2 * math.pi)
        dx, dy, rot = A_ * math.cos(ph), A_ * math.sin(ph), (rn.uniform(-1, 1)) * 1.1 * p * math.exp(-kf / 4.0)
    frame = affine(frame, z, dx, dy, rot)
    if 0 <= kf < 8:                                                         # chromatic split on the hit
        sh = int(round(11 * p * math.exp(-kf / 3.0) * S))
        if sh:
            b, g_, r = cv2.split(frame); r = np.roll(r, sh, axis=1); b = np.roll(b, -sh, axis=1); frame = cv2.merge([b, g_, r])
    fi = si_f = int(round((t - s["t0"]) * FPS)); to_end = int(round((s["t1"] - t) * FPS))
    if si > 0 and fi < 3: frame = whip(frame, fi, False, 1 if si % 2 else -1)
    elif si < len(shots) - 1 and 1 <= to_end <= 3: frame = whip(frame, to_end - 1, True, 1 if (si + 1) % 2 else -1)
    out = grade(frame, s["gain"])
    if 0 <= kf < 3:                                                         # flash
        a_ = [0.55, 0.28, 0.10][kf] * min(p, 1.3) * (1.0 if s["kind"] != "build" else 0.5)
        out = out * (1 - a_) + 255 * a_
    out += GRAIN[k % 6]
    if s["kind"] == "final":                                                # last hit: whiteout then cut to black
        tt = t - (s["t0"] + LEAD)
        if 0 <= tt < 0.2: out = out * (1 - 0.8 * (1 - tt / 0.2)) + 255 * 0.8 * (1 - tt / 0.2)
        if t > TOTAL - 0.45: out *= max(0.0, (TOTAL - t) / 0.45)
    if t < 0.25: out *= min(1.0, t / 0.25) * 0.4 + 0.6
    proc.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
    if k % 60 == 0: print(f"frame {k}/{N}", file=sys.stderr)
proc.stdin.close(); proc.wait()
if A.sheet and sheet:
    cols = 8; rows = (len(sheet) + cols - 1) // cols
    canvas = np.zeros((rows * 288, cols * 162, 3), np.uint8)
    for i, im in enumerate(sheet): canvas[(i // cols) * 288:(i // cols + 1) * 288, (i % cols) * 162:(i % cols + 1) * 162] = im
    cv2.imwrite(A.sheet, canvas)
print(f"{len(shots)} shots, {TOTAL:.1f}s, tempo {B['tempo']:.0f}, drop at {shots[BUILD_BEATS // 2]['t0'] + LEAD:.2f}s -> {A.out}")
