"""Find each clip's punch/kick impact with pose: peak wrist (or ankle) speed in shoulder-widths per second.
    python pose_hits.py DIR out.json"""
import glob, json, os, sys
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

src, out = sys.argv[1], sys.argv[2]
MODEL = os.path.expanduser("~/.cache/mocap/pose_landmarker_heavy.task")
res = json.load(open(out)) if os.path.exists(out) else {}
SKIP = ("respect", "pushup", "lacing", "sitting")
ONLY = os.environ.get("ONLY", "")
for p in sorted(glob.glob(os.path.join(src, "*.mp4"))):
    name = os.path.basename(p)
    if name in res or any(k in name for k in SKIP) or (ONLY and ONLY not in name): continue
    cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS)
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_poses=1)
    lm_all, vis = [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            f = cv2.resize(f, (540, 960)); r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i / fps * 1000))
            if r.pose_landmarks:
                lm_all.append([[q.x * 540, q.y * 960] for q in r.pose_landmarks[0]]); vis.append(1)
            else:
                lm_all.append(lm_all[-1] if lm_all else [[0, 0]] * 33); vis.append(0)
            i += 1
    P = np.array(lm_all); n = len(P)
    sw = np.median(np.linalg.norm(P[:, 11] - P[:, 12], axis=1)) + 1e-6
    best = None
    kicks = ("kick" in name) or ("knee" in name)
    cands = (("l_wrist", 15), ("r_wrist", 16)) + ((("l_ankle", 27), ("r_ankle", 28)) if kicks else ())
    from scipy.signal import medfilt
    for name_j, j in cands:
        v = np.linalg.norm(np.diff(P[:, j], axis=0), axis=1) * fps / sw
        v = medfilt(v, 5)
        lo, hi = int(0.25 * fps), len(v) - int(0.30 * fps)
        if hi <= lo: continue
        k = lo + int(np.argmax(v[lo:hi]))
        if best is None or v[k] > best[1]: best = (k, float(v[k]), name_j)
    k, speed, joint = best
    from scipy.signal import find_peaks
    vs = np.zeros(n - 1)
    for name_j, j in cands:
        vv = medfilt(np.linalg.norm(np.diff(P[:, j], axis=0), axis=1) * fps / sw, 5); vs = np.maximum(vs, vv)
    lo, hi = int(0.25 * fps), n - 1 - int(0.30 * fps)
    pk, _ = find_peaks(vs[lo:hi], distance=max(int(0.6 * fps), 1))
    pk = sorted(((float(vs[lo + i]), (lo + i + 1) / fps + 0.03) for i in pk), reverse=True)[:3]
    res[name] = dict(fps=fps, n=n, hit=(k + 1) / fps + 0.03, energy=speed, dur=n / fps, joint=joint, found=float(np.mean(vis)),
                     hits=[dict(t=t, e=e) for e, t in pk])
    json.dump(res, open(out, "w"), indent=1)
    print(f"{name:55s} hit {res[name]['hit']:.2f}s  speed {speed:5.1f}  {joint}  pose {np.mean(vis):.2f}", flush=True)
