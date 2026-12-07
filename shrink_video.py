"""Make a small copy of a long phone video that can be uploaded to chat.

    python shrink_video.py "C:/path/to/video.mp4"
    python shrink_video.py video.mp4 --seconds 300 --width 640 --crf 28

What it does
  - keeps only the first --seconds seconds (default 300: the part tilt_pipeline.py processed)
  - scales to --width pixels wide (default 640: the width the pipeline works at anyway)
  - drops the audio
  - keeps the frame rate unchanged and the picture upright (phone rotation applied)
It uses ffmpeg when it is installed, otherwise OpenCV (which tilt_pipeline.py already needs).
The original file is never touched; the result is written next to it as <name>_small.mp4.
"""
import argparse
import os
import shutil
import subprocess
import sys


def with_ffmpeg(src, dst, seconds, width, crf):
    cmd = ["ffmpeg", "-y", "-i", src, "-t", str(seconds),
           "-vf", f"scale={width}:-2", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    print("running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.run(cmd).returncode == 0


def with_opencv(src, dst, seconds, width):
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        return False
    h0, w0 = frame.shape[:2]
    w = width - width % 2
    h = int(round(h0 * w / w0)) // 2 * 2
    out = None
    for fourcc in ("avc1", "mp4v"):
        out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if out.isOpened():
            break
    if out is None or not out.isOpened():
        return False
    n_max = int(seconds * fps)
    n = 0
    while ok and n < n_max:
        out.write(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))
        n += 1
        ok, frame = cap.read()
    out.release()
    cap.release()
    print(f"wrote {n} frames at {fps:.2f} fps")
    return n > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--crf", type=int, default=28, help="ffmpeg quality, higher = smaller (default 28)")
    a = ap.parse_args()
    if not os.path.isfile(a.video):
        sys.exit(f"file not found: {a.video}")
    root, _ = os.path.splitext(a.video)
    dst = root + "_small.mp4"
    ok = False
    if shutil.which("ffmpeg"):
        ok = with_ffmpeg(a.video, dst, a.seconds, a.width, a.crf)
    if not ok:
        print("ffmpeg not available or failed, using OpenCV")
        ok = with_opencv(a.video, dst, a.seconds, a.width)
    if not ok:
        sys.exit("could not make the small video")
    mb = os.path.getsize(dst) / 1e6
    print(f"\nwrote {dst}  ({mb:.1f} MB)")
    if mb > 28:
        print("still large: re-run with --crf 32 or --width 480, or a smaller --seconds")


if __name__ == "__main__":
    main()
