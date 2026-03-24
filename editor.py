"""
editor.py — Auto-edit a video to keep only the segments where a person was present.
Reads the JSON metadata produced by tracker.py.

Requirements:
    pip install opencv-python numpy

Usage:
    python editor.py session.json Alice --input raw.mp4 --output alice_cut.mp4
    python editor.py session.json Alice Bob --input raw.mp4 --output together.mp4
    python editor.py session.json Alice --input raw.mp4 --padding 1.5
    python editor.py session.json --list          # list who is in the metadata
"""

import cv2
import json
import argparse
import os
import sys
import numpy as np
from pathlib import Path


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def load_meta(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def list_people(meta: dict):
    print(f"\nSession: {meta['session_id']}")
    print(f"Source : {meta['source']}")
    print(f"FPS    : {meta['fps']}")
    print(f"Frames : {meta['frame_count']}\n")
    print("People detected:")
    for name, segs in meta["presence"].items():
        total = sum(s["end_time"] - s["start_time"] for s in segs)
        print(f"  {name:20s}  {len(segs)} segment(s)  ~{total:.1f}s total")
    print()


def merge_intervals(intervals: list[tuple[float, float]], padding: float = 0.0) -> list[tuple[float, float]]:
    """Merge overlapping/adjacent intervals, with optional padding (seconds)."""
    if not intervals:
        return []
    padded = [(max(0, s - padding), e + padding) for s, e in intervals]
    padded.sort()
    merged = [padded[0]]
    for start, end in padded[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def segments_for_people(meta: dict, names: list[str], padding: float) -> list[tuple[float, float]]:
    """
    Collect all time segments for the requested people (union = any of them present).
    Returns merged list of (start_sec, end_sec).
    """
    raw = []
    for name in names:
        key = name.lower()
        # case-insensitive match
        for k, segs in meta["presence"].items():
            if k.lower() == key:
                for s in segs:
                    raw.append((s["start_time"], s["end_time"]))
                break
        else:
            print(f"[WARN] '{name}' not found in metadata. Available: {list(meta['presence'].keys())}")

    return merge_intervals(raw, padding)


# ──────────────────────────────────────────────
# Core editing
# ──────────────────────────────────────────────

def cut_video(
    input_path: str,
    output_path: str,
    segments: list[tuple[float, float]],
    fps: float,
):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    orig_fps  = cap.get(cv2.CAP_PROP_FPS) or fps
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc    = getattr(cv2, "VideoWriter_fourcc")(*'mp4v')

    out = cv2.VideoWriter(output_path, fourcc, orig_fps, (width, height))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kept = 0

    # Convert time-based segments to frame ranges
    frame_segments = [
        (int(s * orig_fps), int(e * orig_fps))
        for s, e in segments
    ]

    print(f"\n[EDIT] Source : {input_path}  ({total_frames} frames @ {orig_fps:.1f} fps)")
    print(f"[EDIT] Output : {output_path}")
    print(f"[EDIT] Segments ({len(frame_segments)}):")
    for i, (sf, ef) in enumerate(frame_segments):
        print(f"       [{i+1}] frames {sf}–{ef}  ({sf/orig_fps:.2f}s – {ef/orig_fps:.2f}s)")

    frame_idx = 0
    seg_iter  = iter(frame_segments)
    try:
        cur_start, cur_end = next(seg_iter)
    except StopIteration:
        print("[WARN] No segments to write. Output will be empty.")
        cap.release()
        out.release()
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx > cur_end:
            try:
                cur_start, cur_end = next(seg_iter)
            except StopIteration:
                break   # no more segments needed

        # Seek forward efficiently if we're before the next segment
        if frame_idx < cur_start:
            frame_idx += 1
            continue

        if cur_start <= frame_idx <= cur_end:
            out.write(frame)
            kept += 1

        frame_idx += 1

    cap.release()
    out.release()

    duration_kept = kept / orig_fps
    print(f"\n[DONE] Wrote {kept} frames (~{duration_kept:.1f}s) → {output_path}\n")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Auto-edit video from presence metadata")
    parser.add_argument("metadata",         help="Path to session JSON produced by tracker.py")
    parser.add_argument("people", nargs="*",help="Name(s) of person/people to include")
    parser.add_argument("--input",  "-i",   default=None,           help="Source video file (overrides metadata source)")
    parser.add_argument("--output", "-o",   default="output.mp4",   help="Output video file")
    parser.add_argument("--padding",        type=float, default=0.5,help="Extra seconds to keep before/after each segment")
    parser.add_argument("--list",           action="store_true",     help="List people in metadata and exit")
    args = parser.parse_args()

    meta = load_meta(args.metadata)

    if args.list:
        list_people(meta)
        return

    if not args.people:
        print("[ERROR] Specify at least one person name, or use --list.")
        parser.print_help()
        sys.exit(1)

    input_path = args.input or meta.get("source")
    if not input_path or not os.path.isfile(str(input_path)):
        print(f"[ERROR] Video file not found: {input_path}")
        print("        Use --input <file> to specify the source video.")
        sys.exit(1)

    segments = segments_for_people(meta, args.people, args.padding)
    if not segments:
        print("[ERROR] No presence segments found for the requested people.")
        sys.exit(1)

    cut_video(input_path, args.output, segments, fps=meta.get("fps", 30))


if __name__ == "__main__":
    main()