"""
tracker.py — Continuous camera stream with periodic person detection.
Writes per-session JSON metadata tracking who was present and when.

Requirements:
    pip install opencv-python face_recognition numpy

Usage:
    python tracker.py                        # webcam (device 0)
    python tracker.py --source video.mp4     # from file
    python tracker.py --interval 5           # check every 5 seconds (default: 3)
    python tracker.py --known-faces ./faces  # folder of reference images
    python tracker.py --output session.json  # custom metadata path
"""

import cv2
import face_recognition
import json
import time
import argparse
import os
import numpy as np
from datetime import datetime
from pathlib import Path


# ──────────────────────────────────────────────
# Metadata helpers
# ──────────────────────────────────────────────

def load_known_faces(faces_dir: str) -> dict[str, np.ndarray]:
    """
    Load reference face encodings from a folder.
    Each image file should be named <person_name>.<ext>.
    Returns {name: encoding}.
    """
    known = {}
    if not faces_dir or not os.path.isdir(faces_dir):
        print(f"[WARN] Known-faces folder '{faces_dir}' not found — running in anonymous mode.")
        return known

    for img_path in Path(faces_dir).iterdir():
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        img = face_recognition.load_image_file(str(img_path))
        encodings = face_recognition.face_encodings(img)
        if encodings:
            name = img_path.stem
            known[name] = encodings[0]
            print(f"[INFO] Loaded face: {name}")
        else:
            print(f"[WARN] No face found in {img_path.name}, skipping.")
    return known


def init_metadata(source: str) -> dict:
    return {
        "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "source": source,
        "started_at": datetime.now().isoformat(),
        "ended_at": None,
        "fps": None,
        "frame_count": 0,
        # {person_name: [ {start_frame, start_time, end_frame, end_time}, ... ]}
        "presence": {}
    }


def save_metadata(meta: dict, path: str):
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


# ──────────────────────────────────────────────
# Presence interval tracker
# ──────────────────────────────────────────────

class PresenceTracker:
    """
    Maintains open intervals for each person currently on screen.
    Closes them when they disappear.
    """

    def __init__(self, meta: dict):
        self.meta = meta
        # { name: {"start_frame": int, "start_time": float} }
        self._open: dict[str, dict] = {}

    def update(self, detected_names: set[str], current_frame: int, current_time: float):
        now_present = set(detected_names)
        was_present = set(self._open.keys())

        # People who just appeared
        for name in now_present - was_present:
            self._open[name] = {"start_frame": current_frame, "start_time": current_time}
            if name not in self.meta["presence"]:
                self.meta["presence"][name] = []
            print(f"  [+] {name} entered  (frame {current_frame})")

        # People who just left
        for name in was_present - now_present:
            interval = self._open.pop(name)
            segment = {
                "start_frame": interval["start_frame"],
                "start_time":  round(interval["start_time"], 3),
                "end_frame":   current_frame,
                "end_time":    round(current_time, 3),
            }
            self.meta["presence"][name].append(segment)
            print(f"  [-] {name} left     (frame {current_frame})")

    def close_all(self, current_frame: int, current_time: float):
        """Call at session end to close any still-open intervals."""
        self.update(set(), current_frame, current_time)


# ──────────────────────────────────────────────
# Face detection / recognition
# ──────────────────────────────────────────────

def detect_people(
    frame_rgb: np.ndarray,
    known_faces: dict[str, np.ndarray],
    tolerance: float = 0.55,
) -> set[str]:
    """
    Returns a set of names visible in the frame.
    Uses 'unknown_N' labels when no reference faces are loaded.
    """
    locations = face_recognition.face_locations(frame_rgb, model="hog")
    if not locations:
        return set()

    encodings = face_recognition.face_encodings(frame_rgb, locations)
    found = set()

    if not known_faces:
        # Anonymous mode — just count faces
        for i in range(len(encodings)):
            found.add(f"unknown_{i}")
        return found

    known_names = list(known_faces.keys())
    known_encs  = list(known_faces.values())

    for enc in encodings:
        distances = face_recognition.face_distance(known_encs, enc)
        best_idx  = int(np.argmin(distances))
        if distances[best_idx] <= tolerance:
            found.add(known_names[best_idx])
        else:
            found.add("unknown")

    return found


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────

def run(args):
    source      = int(args.source) if args.source.isdigit() else args.source
    interval    = args.interval          # seconds between checks
    output_path = args.output
    known_faces = load_known_faces(args.known_faces)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    meta = init_metadata(str(args.source))
    meta["fps"] = fps

    tracker = PresenceTracker(meta)

    last_check_time  = -interval   # force immediate first check
    frame_idx        = 0
    session_start_ts = time.time()

    print(f"\n[INFO] Stream started — checking every {interval}s. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        frame_idx += 1
        meta["frame_count"] = frame_idx
        elapsed = time.time() - session_start_ts   # wall-clock seconds into session

        # ── Periodic check ──────────────────────────
        if elapsed - last_check_time >= interval:
            last_check_time = elapsed
            ts_str = str(round(elapsed, 2)).rjust(8)
            print(f"[CHECK] t={ts_str}s  frame={frame_idx}")

            # Resize for speed, then run detection
            small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            found = detect_people(rgb, known_faces)

            tracker.update(found, frame_idx, elapsed)
            save_metadata(meta, output_path)

        # ── Display ──────────────────────────────────
        label_y = 30
        for name in tracker._open:
            cv2.putText(frame, f"● {name}", (10, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 80), 2)
            label_y += 28

        cv2.putText(frame, f"frame {frame_idx}", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow("Tracker — Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Cleanup ──────────────────────────────────
    elapsed_final = time.time() - session_start_ts
    tracker.close_all(frame_idx, elapsed_final)
    meta["ended_at"] = datetime.now().isoformat()
    save_metadata(meta, output_path)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Session saved → {output_path}")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Periodic person-presence tracker")
    parser.add_argument("--source",      default="0",              help="Camera index or video file path")
    parser.add_argument("--interval",    type=float, default=3.0,  help="Seconds between presence checks")
    parser.add_argument("--known-faces", default="./known_faces",  help="Folder of reference face images")
    parser.add_argument("--output",      default="session.json",   help="Path for JSON metadata output")
    args = parser.parse_args()
    run(args)