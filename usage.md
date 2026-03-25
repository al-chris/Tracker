Here's a complete system with three components:

1. **`tracker.py`** — the main OpenCV pipeline (capture + periodic face check + metadata writer)
2. **`editor.py`** — CLI tool to cut/trim video using the metadata
3. **`dashboard.html`** — a visual dashboard to inspect presence logs and trigger editsNow the dashboard:Here's the full system. Three files, one clear pipeline:

---

**`tracker.py` — the main pipeline**

Install deps: `pip install opencv-python face_recognition numpy`

```bash
# Webcam, check every 3s, save to session.json
python tracker.py

# From a video file, check every 5s, use known faces
python tracker.py --source meeting.mp4 --interval 5 --known-faces ./faces/
```

Put reference images in `./known_faces/` named `Alice.jpg`, `Bob.png`, etc. Without them it runs in anonymous mode (`unknown_0`, `unknown_1`…). Every `--interval` seconds it:
1. Grabs the current frame, scales it down 50% for speed
2. Runs face detection + recognition via `face_recognition`
3. Updates open/closed presence intervals in memory
4. Writes the JSON to disk (so it survives crashes)

---

**`editor.py` — cuts the video**

```bash
# List who's in a session
python editor.py session.json --list

# Keep only segments where Alice was present (+0.5s padding)
python editor.py session.json Alice --input raw.mp4 --output alice.mp4

# Keep segments where Alice OR Bob was present
python editor.py session.json Alice Bob --input raw.mp4 --output both.mp4

# Wider padding to avoid hard cuts
python editor.py session.json Alice --input raw.mp4 --padding 2.0
```

It merges overlapping segments, then seeks through the video frame-by-frame writing only the keepers — no re-encoding overhead beyond what OpenCV does.

---

**Dashboard (above)** — drop in a real `session.json` to see the presence timeline, select people, adjust padding, and get the exact `editor.py` command to run.