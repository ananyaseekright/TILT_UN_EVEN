#!/usr/bin/env python3
"""Per-video self-test for tilt_pipeline.py: measures what the detector can and cannot see ON THIS VIDEO.

Why: there is no hardware ground truth. But a pure camera rotation can be added to the video in software
(warp every frame with H = K R K^-1), so the true size of every added jolt is known exactly. This script
  1. runs the pipeline on your video (or reuses its poses.csv) to learn where the video is quiet,
  2. adds pitch and roll jolts of known size (0.5 ... 3 deg) at quiet moments of the video,
  3. runs the pipeline again on that modified copy,
  4. prints how many of the added jolts were found, per size, and where the detection floor is.
It also prints how many accepted events there are that are neither added by the test nor present in the
original run (these are encoding-noise events; a few borderline ones are normal).

usage:
    python selftest.py In/clip.mp4 --fov 112 --out selftest_clip
    python selftest.py In/clip.mp4 --fov 112 --poses out_clip/poses.csv --out selftest_clip   # faster
Anything the pipeline accepts can be passed through with --extra, for example --extra "--min-pp 0.8".
Takes about as long as two normal runs of the video."""
import argparse
import csv
import os
import shlex
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tilt_pipeline as tp  # noqa: E402

PITCH_AMPS = [0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
ROLL_AMPS = [1.0, 1.5, 2.0, 3.0]
MATCH = 0.8          # s: an added jolt counts as found if an accepted event peaks within this of its start+0.1


def run_pipeline(video, out, fov, width, poses, max_seconds, extra):
    cmd = [sys.executable, os.path.join(HERE, "tilt_pipeline.py"), video, "--out", out,
           "--fov", str(fov), "--width", str(width), "--filter", "lowpass"]
    if poses:
        cmd = [sys.executable, os.path.join(HERE, "tilt_pipeline.py"), "--poses", poses, "--out", out,
               "--fov", str(fov), "--filter", "lowpass"]
    if max_seconds:
        cmd += ["--max-seconds", str(max_seconds)]
    cmd += extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("pipeline failed:\n" + r.stdout[-1500:] + r.stderr[-1500:])
    return r.stdout + r.stderr


def read_events(path):
    if not os.path.exists(path):
        return []
    return [(float(r["t"]), r) for r in csv.DictReader(open(path))]


def choose_slots(P, avoid, n, min_flow, t_end, spacing=6.0, clear=3.0):
    """Quiet, moving, non-fallback moments of the video, away from every event/candidate of the original run.
    Only moments before t_end (the end of the video part that is actually used)."""
    t = P["t"]
    flow = P.get("flow")
    fb = P.get("fb")
    if P.get("gres") is not None:          # picture detector: speed = scene flow left after removing the camera turn
        flow, fb, min_flow = P["gres"], None, 0.5     # clearly moving, not at the edge of the low_speed gate (0.35)
    slots = []
    for t0 in np.arange(8.0, min(t[-1], t_end) - 5.0, 0.5):
        m = (t >= t0 - 2) & (t <= t0 + 3)
        if not m.any():
            continue
        if avoid and min(abs(t0 - a) for a in avoid) < clear:
            continue
        if flow is not None and np.nanmedian(flow[m]) < min_flow:
            continue
        if fb is not None and np.mean(fb[m] > 0) > 0.02:
            continue
        if not slots or t0 - slots[-1] >= spacing:
            slots.append(float(t0))
    if len(slots) > n:
        idx = np.linspace(0, len(slots) - 1, n).round().astype(int)
        slots = [slots[i] for i in idx]
    return slots


def jolt(tau, A):
    """peak excursion A deg, nose up (or clockwise) first, then back, decaying, about 1 s long"""
    return np.where((tau >= 0) & (tau <= 2.0), A * np.exp(-np.maximum(tau, 0) / 0.3) * np.sin(2 * np.pi * 2.5 * tau), 0.0)


def write_injected(src, dst, fov, width, plan, max_seconds):
    cap = cv2.VideoCapture(src)
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = width, int(round(H0 * width / W0))
    f = (W / 2) / np.tan(np.radians(fov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    Ki = np.linalg.inv(K)
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok or (max_seconds and n / fps > max_seconds):
            break
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        t = n / fps
        pit = sum(float(jolt(t - t0, A)) for kind, t0, A in plan if kind == "pitch")
        rol = sum(float(jolt(t - t0, A)) for kind, t0, A in plan if kind == "roll")
        if abs(pit) > 1e-6 or abs(rol) > 1e-6:
            a, b = np.radians(-pit), np.radians(rol)
            Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1.0]])
            fr = cv2.warpPerspective(fr, K @ Rz @ Rx @ Ki, (W, H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        vw.write(fr)
        n += 1
    vw.release()
    cap.release()
    return n, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="selftest")
    ap.add_argument("--fov", type=float, default=100, help="horizontal FOV, same value you use for the pipeline")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--poses", help="poses.csv of an earlier normal run of this video (skips one VO pass)")
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--reps", type=int, default=2, help="jolts per size and axis (default 2)")
    ap.add_argument("--extra", default="", help="extra pipeline options, e.g. \"--min-pp 0.8\"")
    a = ap.parse_args()
    extra = shlex.split(a.extra)
    os.makedirs(a.out, exist_ok=True)

    print("1/3  original video: finding quiet moments ...", flush=True)
    base_dir = os.path.join(a.out, "base")
    base_log = run_pipeline(a.video, base_dir, a.fov, a.width, a.poses, a.max_seconds, extra)
    P = tp.load_poses(a.poses or os.path.join(base_dir, "poses.csv"))
    base_acc = [t for t, _ in read_events(os.path.join(base_dir, "events_lowpass.csv"))]
    base_rej = [t for t, _ in read_events(os.path.join(base_dir, "events_lowpass_rejected.csv"))]
    if "gpitch" not in P and "ipitch" not in P:
        print("   note: no independent pixel channel in these poses; the pixel check is OFF in this test")

    need = (len(PITCH_AMPS) + len(ROLL_AMPS)) * a.reps
    cap = cv2.VideoCapture(a.video)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    t_end = min(dur, a.max_seconds) if a.max_seconds else dur
    slots = choose_slots(P, base_acc + base_rej, need, min_flow=0.6, t_end=t_end)
    if len(slots) < need:
        print(f"   only {len(slots)} quiet moments found (wanted {need}); the test uses fewer jolts, "
              f"so each size has fewer samples")
    if len(slots) < 6:
        sys.exit("   too few quiet, moving moments in this video for a meaningful test (is the car mostly "
                 "stopped, or is the video very short?).")
    kinds = [("pitch", A) for A in PITCH_AMPS * a.reps] + [("roll", A) for A in ROLL_AMPS * a.reps]
    rng = np.random.default_rng(3)
    rng.shuffle(kinds)
    plan = [(k, t0, A) for (k, A), t0 in zip(kinds, slots)]

    print(f"2/3  adding {len(plan)} known jolts and re-running ...", flush=True)
    inj = os.path.join(a.out, "injected.avi")
    write_injected(a.video, inj, a.fov, a.width, plan, a.max_seconds)
    inj_dir = os.path.join(a.out, "injected")
    inj_log = run_pipeline(inj, inj_dir, a.fov, a.width, None, a.max_seconds, extra)
    acc = read_events(os.path.join(inj_dir, "events_lowpass.csv"))
    rej = read_events(os.path.join(inj_dir, "events_lowpass_rejected.csv"))

    for line in (inj_log.splitlines()):
        if "pixel check" in line or "WARNING" in line:
            print("   " + line.strip())

    print("3/3  result\n")
    found = {}
    detail = []
    for kind, t0, A in plan:
        hit = [r for t, r in acc if abs(t - (t0 + 0.1)) <= MATCH]
        gated = [r for t, r in rej if abs(t - (t0 + 0.1)) <= MATCH]
        state = "found" if hit else ("seen but rejected" if gated else "missed")
        found.setdefault((kind, A), []).append(state)
        detail.append((kind, A, t0, state, hit[0].get("grade", "") if hit else
                       (gated[0].get("reasons", "") if gated else "")))

    print("  size    found / added      (found = accepted as a tilt event)")
    floors = {}
    for kind, amps in (("pitch", PITCH_AMPS), ("roll", ROLL_AMPS)):
        print(f"  {kind}:")
        for A in amps:
            s = found.get((kind, A), [])
            if not s:
                continue
            nf = s.count("found")
            extra_txt = ""
            if s.count("seen but rejected"):
                extra_txt = f"   ({s.count('seen but rejected')} seen but rejected by a gate)"
            print(f"    {A:4.1f} deg   {nf} / {len(s)}{extra_txt}")
        # floor = smallest size such that it and every larger size were all found
        ok_sizes = [A for A in amps if found.get((kind, A)) and found[(kind, A)].count("found") == len(found[(kind, A)])]
        floor = None
        for A in sorted(ok_sizes):
            if all(found[(kind, B)].count("found") == len(found[(kind, B)]) for B in amps if B >= A and found.get((kind, B))):
                floor = A
                break
        floors[kind] = floor

    print()
    for kind in ("pitch", "roll"):
        if floors[kind] is None:
            print(f"  {kind}: even the largest added jolts were not all found -> the detector is NOT reliable on "
                  f"this video (see the table; check the pixel-check message above).")
        else:
            n_above = sum(len(found[(kind, B)]) for B in (PITCH_AMPS if kind == "pitch" else ROLL_AMPS)
                          if B >= floors[kind] and found.get((kind, B)))
            print(f"  {kind}: all {n_above} added jolts of {floors[kind]:.1f} deg or more were found on this video. "
                  f"Smaller {kind} bumps may be missed."
                  + ("  (few samples: " + ("run again with --reps 3 for a firmer number)" if a.reps < 3 else "this video has few quiet moments to test in)") if n_above < 6 else ""))

    dirs = {}
    for kind, t0, A in plan:
        hit = [r for t, r in acc if abs(t - (t0 + 0.1)) <= MATCH and r.get("first_move")]
        if hit:
            dirs.setdefault(kind, []).append(hit[0]["first_move"])
    for kind, lst in dirs.items():
        print(f"  {kind}: the injected jolts start nose up / (roll) content turning clockwise; reported first moves: "
              + ", ".join(f"{m} x{lst.count(m)}" for m in sorted(set(lst))))

    plan_t = [t0 + 0.1 for _, t0, _ in plan]
    unexplained = [t for t, r in acc
                   if min(abs(t - p) for p in plan_t) > 1.5 and (not base_acc or min(abs(t - b) for b in base_acc) > 1.5)]
    print(f"\n  accepted events that are neither added by this test nor in the original run: {len(unexplained)}"
          + (f"  at t = {', '.join(f'{u:.1f}' for u in unexplained)} s" if unexplained else ""))
    print("  (re-encoding changes borderline bumps a little; a few of these are normal. Many would mean the "
          "video is noisy for this detector.)")
    print(f"\n  files: {inj} (the modified video), {inj_dir}/ (events, plot)")
    print("  Note: the added jolts are pure camera rotations. Real bumps also shake the picture in other "
          "ways, so treat these numbers as best case.")


if __name__ == "__main__":
    main()