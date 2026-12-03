#!/usr/bin/env python3
"""Build a reviewable tilt dataset from every video in a folder.

For each video: run the pipeline (poses are cached), detect events, and export
  dataset/clips/<video>_<t>.mp4      raw (unannotated) clip around the event
  dataset/signals/<video>.csv        per-frame t, roll, pitch, fast_roll, fast_pitch, score, ok
  dataset/events.csv                 one row per candidate, with an empty `label` for you to fill in

Re-running keeps labels you already gave (rows are matched on video + time).
Optionally adds random low-score windows as negative examples (label=negative, source=auto_negative).

Review the candidates with review_dataset.py.
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

import tilt_pipeline as tp

FIELDS = ["id", "video", "t", "score", "roll_deg", "pitch_deg", "cause", "ok_frac", "source",
          "clip", "label", "label_cause", "notes"]


def read_events(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_events(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def export_clip(video, t, pre, post, width, out_path):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = max(0, int(round((t - pre) * fps)))
    f1 = min(n - 1, int(round((t + post) * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = None
    for _ in range(f0, f1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w > width:
            fr = cv2.resize(fr, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        if out is None:
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fr.shape[1], fr.shape[0]))
        out.write(fr)
    cap.release()
    if out is None:
        return False
    out.release()
    return True


def process_video(video, args, parser_defaults):
    stem = os.path.splitext(os.path.basename(video))[0]
    work = os.path.join(args.dataset, "work", stem)
    os.makedirs(work, exist_ok=True)
    pose_file = os.path.join(work, "poses.csv")
    if os.path.exists(pose_file) and not args.redo_poses:
        P = tp.load_poses(pose_file)
        print(f"[{stem}] using cached poses", file=sys.stderr)
    else:
        print(f"[{stem}] extracting poses...", file=sys.stderr)
        P = tp.extract_poses(video, args.fov, None, args.width, args.mask_top, args.mask_bottom,
                             args.max_seconds, args.min_inliers)
        tp.save_poses(pose_file, P)
    t, fs = P["t"], P["fps"]

    a = parser_defaults
    a.filter, a.k, a.min_gap, a.cutoff = args.filter, args.k, args.min_gap, args.cutoff
    a.k_roll, a.k_pitch = args.k_roll, args.k_pitch
    br, fr = tp.split(P["roll"], fs, a, args.filter)
    bp, fp_ = tp.split(P["pitch"], fs, a, args.filter)
    ev, score = tp.detect_events(t, fr, fp_, fs, args.k, args.min_gap, a.use, args.k_roll, args.k_pitch)

    os.makedirs(os.path.join(args.dataset, "signals"), exist_ok=True)
    np.savetxt(os.path.join(args.dataset, "signals", f"{stem}.csv"),
               np.column_stack([t, P["roll"], P["pitch"], fr, fp_, score, P["ok"].astype(int)]),
               delimiter=",", header="t,roll,pitch,fast_roll,fast_pitch,score,ok", comments="", fmt="%.5f")

    cands = [dict(t=e["t"], score=e["score"], roll_deg=e["roll"], pitch_deg=e["pitch"], cause=e["cause"],
                  source="auto") for e in ev]
    if args.negatives:
        rng = np.random.default_rng(args.seed)
        quiet = np.where((score < 1.5) & P["ok"] & (t > args.pre) & (t < t[-1] - args.post))[0]
        taken = [e["t"] for e in ev]
        picked = 0
        for i in rng.permutation(quiet):
            if picked >= args.negatives:
                break
            if all(abs(t[i] - x) > args.pre + args.post for x in taken):
                taken.append(t[i])
                cands.append(dict(t=t[i], score=score[i], roll_deg=fr[i], pitch_deg=fp_[i], cause="",
                                  source="auto_negative"))
                picked += 1

    rows = []
    for c in cands:
        i = int(np.argmin(np.abs(t - c["t"])))
        lo, hi = max(0, i - int(args.pre * fs)), min(len(t), i + int(args.post * fs) + 1)
        name = f"{stem}_{c['t']:08.2f}.mp4"
        clip = os.path.join(args.dataset, "clips", name)
        if not os.path.exists(clip):
            export_clip(video, c["t"], args.pre, args.post, args.clip_width, clip)
        rows.append(dict(video=os.path.basename(video), t=f"{c['t']:.3f}", score=f"{c['score']:.2f}",
                         roll_deg=f"{c['roll_deg']:.3f}", pitch_deg=f"{c['pitch_deg']:.3f}", cause=c["cause"],
                         ok_frac=f"{P['ok'][lo:hi].mean():.2f}", source=c["source"],
                         clip=os.path.join("clips", name),
                         label="negative" if c["source"] == "auto_negative" else ""))
    print(f"[{stem}] {len(ev)} events" + (f" + {len(cands) - len(ev)} negatives" if args.negatives else ""),
          file=sys.stderr)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="?", default="In", help="folder with videos (default In)")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--filter", choices=["lowpass", "kalman"], default="lowpass")
    ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--k-roll", type=float, default=None)
    ap.add_argument("--k-pitch", type=float, default=None)
    ap.add_argument("--min-gap", type=float, default=0.5)
    ap.add_argument("--cutoff", type=float, default=0.5)
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--mask-top", type=float, default=0.30)
    ap.add_argument("--mask-bottom", type=float, default=0.20)
    ap.add_argument("--min-inliers", type=int, default=40)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--pre", type=float, default=2.0, help="clip seconds before the event")
    ap.add_argument("--post", type=float, default=2.0, help="clip seconds after the event")
    ap.add_argument("--clip-width", type=int, default=640)
    ap.add_argument("--negatives", type=int, default=0, help="random quiet windows per video")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo-poses", action="store_true")
    args = ap.parse_args()
    try:
        build(args)
    except ValueError as e:
        sys.exit(str(e))


def build(args):
    """Process every video in args.videos into args.dataset. Returns the number of candidates."""
    vids = sorted(v for ext in ("mp4", "avi", "mov", "mkv") for v in glob.glob(os.path.join(args.videos, f"*.{ext}")))
    if not vids:
        raise ValueError(f"no videos found in {args.videos}")
    os.makedirs(os.path.join(args.dataset, "clips"), exist_ok=True)
    with open(os.path.join(args.dataset, "meta.json"), "w") as fh:
        json.dump(dict(pre=args.pre, post=args.post), fh)   # lets the review window place the event in a clip
    ev_path = os.path.join(args.dataset, "events.csv")
    old = {(r["video"], r["t"]): r for r in read_events(ev_path)}

    rows = []
    for n, v in enumerate(vids, 1):
        if tp.CANCEL.is_set():
            raise tp.Cancelled()
        print(f"=== video {n}/{len(vids)}: {os.path.basename(v)}", file=sys.stderr)
        defaults = tp.build_parser().parse_args([])
        rows += process_video(v, args, defaults)
    # keep the user's labels and drop in stable ids
    for r in rows:
        prev = old.get((r["video"], r["t"]))
        if prev:
            for k in ("label", "label_cause", "notes"):
                if prev.get(k):
                    r[k] = prev[k]
    # candidates the user already labelled but that this run no longer produces stay in the file
    keys = {(r["video"], r["t"]) for r in rows}
    rows += [r for k, r in old.items() if k not in keys and r.get("label")]
    rows.sort(key=lambda r: (r["video"], float(r["t"])))
    for n, r in enumerate(rows, 1):
        r["id"] = n
    write_events(ev_path, rows)
    done = sum(1 for r in rows if r["label"])
    print(f"\nwrote {ev_path}: {len(rows)} candidates, {done} labelled, {len(rows) - done} to review")
    return len(rows)


if __name__ == "__main__":
    main()
