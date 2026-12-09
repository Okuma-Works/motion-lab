# motion-lab

Markerless capture from one video, Blender shots built on the motion, rendered free on GitHub runners.

- `capture/capture.py` video -> `data/*.json` (33 joints per frame, metres, Blender axes). Runs anywhere with MediaPipe.
- `blender/<shot>.py` one shot concept, driven by a motion file. `--preview` for a cheap pass first, always.
- `.github/workflows/render.yml` splits a shot across parallel runners and joins the frames into an MP4:
  `gh workflow run render -f script=freeze_strike -f motion=data/condo-0020.json -f preview=true`

Public repo: no secrets, no licensed audio. `blender/assets/studio.hdr` is CC0 (Poly Haven, studio_small_09).
