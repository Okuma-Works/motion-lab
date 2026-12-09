"""Markerless motion capture: one video of one person -> motion.json (33 joints per frame, metres, Blender axes).

    python capture.py <video> <out.json> [--start S] [--end S] [--model pose_landmarker_heavy.task]

MediaPipe's world landmarks are hip-centred, so root travel (footwork) is rebuilt from the image: hip centre in
pixels gives sideways travel, apparent body size gives depth. Assumes a locked-off camera.
"""
import argparse, json, os, sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from scipy.signal import savgol_filter

NAMES = ["nose", "l_eye_in", "l_eye", "l_eye_out", "r_eye_in", "r_eye", "r_eye_out", "l_ear", "r_ear", "mouth_l",
         "mouth_r", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_pinky", "r_pinky",
         "l_index", "r_index", "l_thumb", "r_thumb", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
         "l_heel", "r_heel", "l_foot", "r_foot"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/.cache/mocap/pose_landmarker_heavy.task"))
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    world, img, vis, missing = [], [], [], 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            t = a.start + i / fps
            if a.end is not None and t > a.end: break
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                    int(t * 1000))
            if r.pose_world_landmarks:
                world.append([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]])
                img.append([[p.x * W, p.y * H] for p in r.pose_landmarks[0]])
                vis.append([p.visibility for p in r.pose_world_landmarks[0]])
            else:
                missing += 1
                world.append(world[-1] if world else None); img.append(img[-1] if img else None); vis.append([0.0] * 33)
            i += 1
            if i % 300 == 0: print(f"{i} frames", file=sys.stderr)
    first = next(k for k, w in enumerate(world) if w is not None)
    for k in range(first): world[k], img[k] = world[first], img[first]
    w = np.array(world); p = np.array(img); v = np.array(vis)

    # root travel from the image: hip centre (px) and body scale (shoulder-hip-ankle length in px) for depth
    hip_px = (p[:, 23] + p[:, 24]) / 2
    seg = lambda A, B: np.linalg.norm(p[:, A] - p[:, B], axis=1)
    body_px = (seg(11, 23) + seg(12, 24)) / 2 + (seg(23, 27) + seg(24, 28)) / 2
    wseg = lambda A, B: np.linalg.norm(w[:, A] - w[:, B], axis=1)
    body_m = np.median((wseg(11, 23) + wseg(12, 24)) / 2 + (wseg(23, 27) + wseg(24, 28)) / 2)
    focal = 0.9 * H  # rough phone focal length in px for a vertical frame; only scales the travel
    depth = focal * body_m / np.maximum(body_px, 1)
    root_x = (hip_px[:, 0] - W / 2) * depth / focal
    root_y = depth - np.median(depth)
    win = max(5, int(fps * 0.25) | 1)
    root_x = savgol_filter(root_x, win, 2); root_y = savgol_filter(root_y, win * 2 + 1, 2)

    # light smoothing on joints; fists keep a short window so punches stay sharp
    ws = savgol_filter(w, max(5, int(fps * 0.08) | 1), 2, axis=0)
    # MediaPipe world: x right, y down, z larger = farther from camera -> Blender: X right, Y away from camera, Z up
    # (the filming camera sits at -Y looking +Y, like Blender's front view)
    bl = np.stack([ws[..., 0] + root_x[:, None], ws[..., 2] + root_y[:, None], -ws[..., 1]], axis=-1)
    bl[..., 2] -= np.percentile(np.minimum(bl[:, 29, 2], bl[:, 30, 2]), 5)  # heels to the floor

    json.dump({"fps": fps, "frames": len(bl), "start": a.start, "source": os.path.basename(a.video),
               "missing_frames": missing, "joints": NAMES,
               "width": W, "height": H, "img": np.round(savgol_filter(p, max(5, int(fps * 0.05) | 1), 2, axis=0), 1).tolist(),
               "visibility": np.round(v, 3).tolist(), "pos": np.round(bl, 4).tolist()}, open(a.out, "w"))
    print(f"{len(bl)} frames @ {fps:.2f} fps, {missing} without a pose, mean visibility {v.mean():.2f}")


if __name__ == "__main__":
    main()
