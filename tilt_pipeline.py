#!/usr/bin/env python3
"""Dashcam tilt-event detection.

Pipeline
  1. Pose extraction  : monocular visual odometry (idea 4) -> roll / pitch per frame
  2. Baseline removal : low-pass (Butterworth) OR Kalman filter  (--filter)
  3. Event detection  : robust z-score + peak detection on the fast (high-pass) signal
  4. Validation       : against IMU csv and/or manually marked event times
  (opt) Annotated output video with overlay            (--save-video)
  (opt) 3-panel feature-tracking video                  (--save-tracking-video)

Angle convention (camera upright, looking forward):
  roll  > 0  : right side down        pitch > 0 : nose up
Angles are integrated from per-frame rotation, so they drift; that is fine because
only the fast component is used for detection.
"""
import argparse
import os
import sys
import threading

import numpy as np

CANCEL = threading.Event()   # set by the GUI to abort step 1


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- #
# Step 1 - pose extraction (monocular visual odometry)
# --------------------------------------------------------------------------- #


def camera_setup(cap, fov, fx, width, mask_top, mask_bottom):
    """Processing size, intrinsics K and feature mask shared by step 1 and the tracking video."""
    import cv2
    w0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    scale = min(1.0, width / w0)
    w, h = int(round(w0 * scale)), int(round(h0 * scale))
    f = fx * scale if fx else (w / 2) / np.tan(np.radians(fov) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    # ignore sky/dashboard/hood: those carry no useful static-road structure
    mask = np.full((h, w), 255, np.uint8)
    mask[: int(h * mask_top)] = 0
    mask[int(h * (1 - mask_bottom)):] = 0
    return w, h, scale, K, mask


STATS = {"fallback": 0}   # frames solved by the rotation-only fallback


def rotation_from_homography(a, b, K, min_inliers, max_deg=5.0):
    """Rotation-only fallback for (almost) stationary camera: with no real translation the
    essential-matrix solver is degenerate, but x2 ~ K R K^-1 x1 still holds.
    Returns (R, inlier flags) or (None, None)."""
    import cv2
    H, m = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
    if H is None or m is None or int(m.sum()) < min_inliers:
        return None, None
    M = np.linalg.inv(K) @ H @ K
    d = np.linalg.det(M)
    if abs(d) < 1e-9:
        return None, None
    M = M / np.cbrt(d)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R
    if np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])) > max_deg:   # implausible per-frame rotation
        return None, None
    return R, m.ravel() == 1


def track_pair(prev, gray, K, mask, min_inliers):
    """Track features prev -> gray and solve relative rotation.
    Returns (a, b, inliers, R): matched points in both frames, RANSAC inlier flags
    (None if not solved) and the rotation (None if the pair could not be solved)."""
    import cv2
    p0 = cv2.goodFeaturesToTrack(prev, 600, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < min_inliers:
        return None, None, None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
    st = st.ravel() == 1
    a, b = p0[st].reshape(-1, 2), p1[st].reshape(-1, 2)
    if len(a) < min_inliers:
        return a, b, None, None
    E, inl = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return _fallback(a, b, None, K, min_inliers)
    cnt, R, _, _ = cv2.recoverPose(E, a, b, K, mask=inl)
    inl = inl.ravel() == 1
    if cnt >= min_inliers:
        return a, b, inl, R
    return _fallback(a, b, inl, K, min_inliers)


def _fallback(a, b, inl, K, min_inliers):
    R, hin = rotation_from_homography(a, b, K, min_inliers)
    if R is None:
        return a, b, inl, None
    STATS["fallback"] += 1
    return a, b, hin, R


def extract_poses(video, fov, fx, width, mask_top, mask_bottom, max_seconds, min_inliers):
    import cv2

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h, scale, K, mask = camera_setup(cap, fov, fx, width, mask_top, mask_bottom)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(max_seconds * fps) if max_seconds else total
    t, roll, pitch, yaw, ok = [0.0], [0.0], [0.0], [0.0], [True]
    r = p = y = 0.0
    prev = None
    n = 0
    while n < limit:
        if CANCEL.is_set():
            cap.release()
            raise Cancelled()
        good, frame = cap.read()
        if not good:
            break
        if scale < 1:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            _, _, _, R = track_pair(prev, gray, K, mask, min_inliers)
            valid = R is not None
            if valid:
                rv = cv2.Rodrigues(R)[0].ravel()   # x2 = R x1
                # camera orientation increment is R^T -> negate
                p += -rv[0]
                y += -rv[1]
                r += -rv[2]
            t.append(n / fps)
            roll.append(np.degrees(r))
            pitch.append(np.degrees(p))
            yaw.append(np.degrees(y))
            ok.append(valid)
        prev = gray
        n += 1
        if n % 300 == 0:
            print(f"  VO: {n}/{limit} frames", file=sys.stderr)
    cap.release()
    print(f"  rotation-only fallback solved {STATS['fallback']} frames the pose solver could not", file=sys.stderr)
    return dict(t=np.array(t), roll=np.array(roll), pitch=np.array(pitch),
                yaw=np.array(yaw), ok=np.array(ok), fps=fps)


def save_poses(path, P):
    arr = np.column_stack([P["t"], P["roll"], P["pitch"], P["yaw"], P["ok"].astype(int)])
    np.savetxt(path, arr, delimiter=",", header=f"t,roll,pitch,yaw,ok  fps={P['fps']}", comments="# ",
               fmt="%.6f")


def load_poses(path):
    with open(path) as fh:
        fps = float(fh.readline().split("fps=")[1])
    a = np.loadtxt(path, delimiter=",")
    return dict(t=a[:, 0], roll=a[:, 1], pitch=a[:, 2], yaw=a[:, 3], ok=a[:, 4].astype(bool), fps=fps)


# --------------------------------------------------------------------------- #
# Step 2 - baseline removal: low-pass OR Kalman
# --------------------------------------------------------------------------- #


def split_lowpass(x, fs, cutoff, order=2):
    from scipy.signal import butter, filtfilt
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    base = filtfilt(b, a, x)            # zero-phase: no lag, offline only
    return base, x - base


def split_kalman(x, fs, q, r):
    """Constant-velocity Kalman filter. state=[angle, rate].
    q: process accel noise (deg/s^2) - higher follows changes faster
    r: measurement noise (deg)       - higher smooths more
    The baseline is the filtered estimate; the residual is the fast component."""
    dt = 1.0 / fs
    F = np.array([[1, dt], [0, 1]])
    H = np.array([[1.0, 0.0]])
    Q = q ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    R = r ** 2
    s = np.array([x[0], 0.0])
    P = np.eye(2) * 10.0
    base = np.empty_like(x)
    for i, z in enumerate(x):
        s = F @ s
        P = F @ P @ F.T + Q
        S = (H @ P @ H.T)[0, 0] + R
        k = (P @ H.T)[:, 0] / S
        s = s + k * (z - s[0])
        P = (np.eye(2) - np.outer(k, H[0])) @ P
        base[i] = s[0]
    return base, x - base


def split(x, fs, args, method):
    if method == "lowpass":
        return split_lowpass(x, fs, args.cutoff)
    return split_kalman(x, fs, args.q, args.r)


# --------------------------------------------------------------------------- #
# Step 3 - event detection
# --------------------------------------------------------------------------- #


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 1e-9 else 1e-9)


def detect_events(t, fast_roll, fast_pitch, fs, k, min_gap, use, k_roll=None, k_pitch=None):
    """k is the base threshold; k_roll / k_pitch override it per channel (None = k).
    Each channel's z is rescaled by k/k_channel so one peak test at height k applies to both."""
    k_roll = k if k_roll is None else k_roll
    k_pitch = k if k_pitch is None else k_pitch
    zs = []
    zr = np.abs(robust_z(fast_roll)) * (k / k_roll) if "roll" in use else np.zeros(len(t))
    zp = np.abs(robust_z(fast_pitch)) * (k / k_pitch) if "pitch" in use else np.zeros(len(t))
    if "roll" in use:
        zs.append(zr)
    if "pitch" in use:
        zs.append(zp)
    score = np.max(zs, axis=0)
    from scipy.signal import find_peaks
    idx, _ = find_peaks(score, height=k, distance=max(1, int(min_gap * fs)))
    ev = []
    for i in idx:
        cause = "pitch" if zp[i] >= zr[i] else "roll"   # which channel drives the event
        ev.append(dict(t=t[i], score=score[i], roll=fast_roll[i], pitch=fast_pitch[i], cause=cause))
    return ev, score


# --------------------------------------------------------------------------- #
# Step 4 - validation
# --------------------------------------------------------------------------- #


def match_events(pred, truth, tol):
    """Greedy one-to-one matching within +-tol seconds. Returns tp, fp, fn, offsets."""
    pred, truth = sorted(pred), sorted(truth)
    used, offs, tp = set(), [], 0
    for tp_t in pred:
        best, bd = None, tol + 1e-9
        for j, tt in enumerate(truth):
            if j in used:
                continue
            d = abs(tp_t - tt)
            if d <= bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            offs.append(tp_t - truth[best])
            tp += 1
    return tp, len(pred) - tp, len(truth) - tp, offs


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def load_imu(path):
    """csv with header; needs columns t, roll, pitch (degrees, seconds)."""
    a = np.genfromtxt(path, delimiter=",", names=True)
    names = [n.lower() for n in a.dtype.names]
    col = lambda n: a[a.dtype.names[names.index(n)]]
    return col("t"), col("roll"), col("pitch")


def load_marks(path):
    vals = []
    for line in open(path):
        line = line.strip().split(",")[0]
        if line and not line.startswith("#"):
            try:
                vals.append(float(line))
            except ValueError:
                pass   # header
    return vals


# --------------------------------------------------------------------------- #
# Step 5 - annotated output video
# --------------------------------------------------------------------------- #


def make_annotator(P, fr, fp_, score, ev, W, H, hold=0.4, window=3.0):
    """Returns annotate(img, i): draws readout, scrolling strip chart of the fast
    signals, and a red border + banner while a tilt event is active (in place)."""
    import cv2
    fps = P["fps"]
    ev_t = np.array([e["t"] for e in ev])
    sc = max(1.0, W / 960)                       # scale overlay with resolution
    lim = max(1.0, np.percentile(np.abs(np.r_[fr, fp_]), 99.5))
    cw, ch = int(W * 0.42), int(H * 0.20)        # strip chart size
    x0, y0 = 10, H - ch - 10
    win = int(window * fps)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def annotate(img, i):
        near = int(np.argmin(np.abs(ev_t - P["t"][i]))) if len(ev_t) else -1
        active = near >= 0 and abs(ev_t[near] - P["t"][i]) <= hold
        roi = img[y0:y0 + ch, x0:x0 + cw]
        roi[:] = (roi * 0.35).astype(np.uint8)   # darken chart background
        a, b = max(0, i - win), i + 1
        xs = x0 + ((np.arange(a, b) - (i - win)) / win * (cw - 1)).astype(int)
        for sig, color in ((fr, (80, 200, 255)), (fp_, (120, 255, 120))):
            ys = y0 + ch / 2 - np.clip(sig[a:b] / lim, -1, 1) * (ch / 2 - 3)
            pts = np.c_[xs, ys].astype(np.int32).reshape(-1, 1, 2)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, color, max(1, int(sc)), cv2.LINE_AA)
        cv2.line(img, (x0, y0 + ch // 2), (x0 + cw, y0 + ch // 2), (200, 200, 200), 1)
        cv2.putText(img, "roll", (x0 + 4, y0 + int(14 * sc)), font, 0.45 * sc, (80, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "pitch", (x0 + int(44 * sc), y0 + int(14 * sc)), font, 0.45 * sc,
                    (120, 255, 120), 1, cv2.LINE_AA)
        txt = f"t={P['t'][i]:6.2f}s  roll={fr[i]:+5.2f}  pitch={fp_[i]:+5.2f}  z={score[i]:4.1f}"
        cv2.putText(img, txt, (10, int(26 * sc)), font, 0.6 * sc, (0, 0, 0), max(2, int(3 * sc)), cv2.LINE_AA)
        cv2.putText(img, txt, (10, int(26 * sc)), font, 0.6 * sc, (255, 255, 255), max(1, int(sc)), cv2.LINE_AA)
        if not P["ok"][i]:
            cv2.putText(img, "tracking lost", (10, int(52 * sc)), font, 0.55 * sc,
                        (0, 165, 255), max(1, int(sc)), cv2.LINE_AA)
        if active:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 255), int(6 * sc))
            label = f"TILT EVENT ({ev[near]['cause'].upper()})"
            tw = cv2.getTextSize(label, font, 0.9 * sc, max(2, int(3 * sc)))[0][0]
            cv2.putText(img, label, ((W - tw) // 2, int(50 * sc)), font, 0.9 * sc,
                        (0, 0, 255), max(2, int(3 * sc)), cv2.LINE_AA)

    return annotate


def write_video(video, P, fr, fp_, score, ev, out_path):
    """Original video re-encoded with the tilt overlay (see make_annotator)."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  cannot reopen video for annotation: {video}", file=sys.stderr)
        return None
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), P["fps"], (W, H))
    annotate = make_annotator(P, fr, fp_, score, ev, W, H)
    for i in range(len(P["t"])):
        good, img = cap.read()
        if not good:
            break
        annotate(img, i)
        vw.write(img)
    cap.release()
    vw.release()
    return out_path


def write_tracking_video(video, P, fr, fp_, score, ev, out_path, args):
    """Three panels side by side: frame k | frame k+1 with the tracked features joined by
    lines (green = RANSAC inlier, red = rejected) | frame k+1 with tilt events flagged."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  cannot reopen video: {video}", file=sys.stderr)
        return None
    w, h, scale, K, mask = camera_setup(cap, args.fov, args.fx, args.width, args.mask_top, args.mask_bottom)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), P["fps"], (3 * w, h))
    annotate = make_annotator(P, fr, fp_, score, ev, w, h)
    font = cv2.FONT_HERSHEY_SIMPLEX
    dim = np.where(mask > 0, 1.0, 0.45).astype(np.float32)[:, :, None]   # darken ignored regions
    rng = np.random.default_rng(0)
    max_lines = args.match_lines
    n_frames = len(P["t"])
    prev = prev_img = None
    for i in range(n_frames):
        if CANCEL.is_set():
            cap.release()
            vw.release()
            raise Cancelled()
        good, frame = cap.read()
        if not good:
            break
        if scale < 1:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is None:
            prev, prev_img = gray, frame
        a, b, inl, R = track_pair(prev, gray, K, mask, args.min_inliers) if i else (None,) * 4

        left = (prev_img * dim).astype(np.uint8)
        mid = (frame * dim).astype(np.uint8)
        canvas = np.hstack([left, mid, frame.copy()])
        if a is not None and len(a):
            bad = np.flatnonzero(~inl) if inl is not None else np.arange(len(a))
            good_i = np.flatnonzero(inl) if inl is not None else np.array([], int)
            if len(good_i) > max_lines:
                good_i = rng.choice(good_i, max_lines, replace=False)
            if len(bad) > max_lines // 3:
                bad = rng.choice(bad, max_lines // 3, replace=False)
            layer = canvas[:, : 2 * w].copy()      # draw on a copy, then blend -> translucent lines
            for idx, col in ((bad, (60, 60, 255)), (good_i, (60, 230, 60))):
                for j in idx:
                    p1 = (int(a[j, 0]), int(a[j, 1]))
                    p2 = (int(b[j, 0]) + w, int(b[j, 1]))
                    cv2.line(layer, p1, p2, col, 1, cv2.LINE_AA)
                    cv2.circle(layer, p1, 3, col, -1, cv2.LINE_AA)
                    cv2.circle(layer, p2, 3, col, -1, cv2.LINE_AA)
            canvas[:, : 2 * w] = cv2.addWeighted(layer, 0.6, canvas[:, : 2 * w], 0.4, 0)
            n_in = int(inl.sum()) if inl is not None else 0
            info = f"tracked {len(a)}  inliers {n_in}  rejected {len(a) - n_in}"
        else:
            info = "no tracks" if i else "first frame"
        for x, label in ((0, f"frame k = {max(i - 1, 0)}"), (w, f"frame k+1 = {i}   {info}")):
            cv2.putText(canvas, label, (x + 8, 20), font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, label, (x + 8, 20), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        annotate(canvas[:, 2 * w:], i)
        cv2.line(canvas, (w, 0), (w, h), (255, 255, 255), 1)
        cv2.line(canvas, (2 * w, 0), (2 * w, h), (255, 255, 255), 1)
        vw.write(canvas)
        prev, prev_img = gray, frame
        if i and i % 300 == 0:
            print(f"  tracking video: {i}/{n_frames} frames", file=sys.stderr)
    cap.release()
    vw.release()
    return out_path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def run_filter(P, args, method, out):
    t = P["t"]
    fs = P["fps"]
    br, fr = split(P["roll"], fs, args, method)
    bp, fp_ = split(P["pitch"], fs, args, method)
    ev, score = detect_events(t, fr, fp_, fs, args.k, args.min_gap, args.use, args.k_roll, args.k_pitch)
    print(f"\n[{method}] {len(ev)} tilt events")
    for e in ev:
        print(f"  t={e['t']:8.2f}s  z={e['score']:5.1f}  roll={e['roll']:+.2f}  pitch={e['pitch']:+.2f}"
              f"  cause={e['cause']}")
    with open(os.path.join(out, f"events_{method}.csv"), "w") as fh:
        fh.write("t,score,roll_deg,pitch_deg,cause\n")
        for e in ev:
            fh.write(f"{e['t']:.3f},{e['score']:.2f},{e['roll']:.3f},{e['pitch']:.3f},{e['cause']}\n")

    report = {}
    pred = [e["t"] for e in ev]
    if args.marks:
        tp, fpn, fn, offs = match_events(pred, load_marks(args.marks), args.tol)
        report["marks"] = (tp, fpn, fn, offs)
    if args.imu:
        ti, ri, pi = load_imu(args.imu)
        fsi = 1.0 / np.median(np.diff(ti))
        _, ifr = split(ri, fsi, args, method)
        _, ifp = split(pi, fsi, args, method)
        iev, _ = detect_events(ti, ifr, ifp, fsi, args.k, args.min_gap, args.use, args.k_roll, args.k_pitch)
        tp, fpn, fn, offs = match_events(pred, [e["t"] for e in iev], args.tol)
        report["imu"] = (tp, fpn, fn, offs)
        # signal-level agreement of the fast components
        grid = np.arange(max(t[0], ti[0]), min(t[-1], ti[-1]), 1.0 / 30)
        c = np.corrcoef(np.interp(grid, t, fr), np.interp(grid, ti, ifr))[0, 1]
        print(f"  fast-roll correlation with IMU: {c:+.2f}")
    for name, (tp, fpn, fn, offs) in report.items():
        p, r, f = prf(tp, fpn, fn)
        off = f"{np.mean(offs):+.2f}s" if offs else "n/a"
        print(f"  vs {name:5s}: TP={tp} FP={fpn} FN={fn}  precision={p:.2f} recall={r:.2f} F1={f:.2f}"
              f"  mean offset={off}")

    fig = plot(P, br, fr, bp, fp_, score, ev, args, method, out)
    for flag, name, fn in (("save_video", "annotated", lambda vp: write_video(args.video, P, fr, fp_, score, ev, vp)),
                           ("save_tracking_video", "tracking",
                            lambda vp: write_tracking_video(args.video, P, fr, fp_, score, ev, vp, args))):
        if not getattr(args, flag, False):
            continue
        if not args.video:
            print(f"  --{flag.replace('_', '-')} needs the original video (not just --poses); skipped",
                  file=sys.stderr)
            continue
        vp = os.path.join(out, f"{name}_{method}.mp4")
        print(f"  writing {name} video: {vp}", file=sys.stderr)
        if fn(vp):
            print(f"  saved {vp}")
    return ev, fig


def plot(P, br, fr, bp, fp_, score, ev, args, method, out):
    from matplotlib.figure import Figure
    t = P["t"]
    fig = Figure(figsize=(13, 8))
    ax = fig.subplots(3, 1, sharex=True)
    ax[0].plot(t, P["roll"], lw=.7, label="roll raw")
    ax[0].plot(t, br, lw=1.2, label="roll baseline")
    ax[0].plot(t, P["pitch"], lw=.7, alpha=.6, label="pitch raw")
    ax[0].plot(t, bp, lw=1.2, alpha=.8, label="pitch baseline")
    ax[0].set_ylabel("deg"); ax[0].legend(ncol=4, fontsize=8)
    ax[1].plot(t, fr, lw=.7, label="roll fast"); ax[1].plot(t, fp_, lw=.7, alpha=.7, label="pitch fast")
    ax[1].set_ylabel("deg"); ax[1].legend(ncol=2, fontsize=8)
    ax[2].plot(t, score, lw=.7); ax[2].axhline(args.k, color="r", ls="--", lw=.8)
    ax[2].set_ylabel("robust z"); ax[2].set_xlabel("time (s)")
    for e in ev:
        for a in ax:
            a.axvline(e["t"], color="r", alpha=.3, lw=.8)
    if args.marks:
        for m in load_marks(args.marks):
            ax[2].axvline(m, color="g", ls=":", lw=1.2)
    ax[0].set_title(f"filter = {method}   (red = detected, green dotted = marked)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"tilt_{method}.png"), dpi=110)
    return fig


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="dashcam video (not needed with --poses)")
    ap.add_argument("--out", default="out", help="output directory")
    ap.add_argument("--poses", help="reuse a poses.csv from an earlier run (skips slow step 1)")
    g = ap.add_argument_group("step 1: pose extraction")
    g.add_argument("--fov", type=float, default=100, help="horizontal FOV in degrees (default 100)")
    g.add_argument("--fx", type=float, help="focal length in pixels at full resolution (overrides --fov)")
    g.add_argument("--width", type=int, default=640, help="processing width (default 640)")
    g.add_argument("--mask-top", type=float, default=0.30, help="fraction of top ignored (sky)")
    g.add_argument("--mask-bottom", type=float, default=0.20, help="fraction of bottom ignored (hood)")
    g.add_argument("--max-seconds", type=float, help="only process the first N seconds")
    g.add_argument("--min-inliers", type=int, default=40)
    g = ap.add_argument_group("step 2: baseline removal")
    g.add_argument("--filter", choices=["lowpass", "kalman", "both"], default="lowpass")
    g.add_argument("--cutoff", type=float, default=0.5, help="lowpass cutoff Hz (default 0.5)")
    g.add_argument("--q", type=float, default=2.0, help="kalman process noise, deg/s^2 (default 2)")
    g.add_argument("--r", type=float, default=0.3, help="kalman measurement noise, deg (default 0.3)")
    g = ap.add_argument_group("step 3: detection")
    g.add_argument("--k", type=float, default=4.0, help="robust-z threshold (default 4)")
    g.add_argument("--k-roll", type=float, help="roll-only z threshold (default: same as --k)")
    g.add_argument("--k-pitch", type=float, help="pitch-only z threshold (default: same as --k)")
    g.add_argument("--min-gap", type=float, default=0.5, help="min seconds between events")
    g.add_argument("--use", nargs="+", default=["roll", "pitch"], choices=["roll", "pitch"])
    g = ap.add_argument_group("output")
    g.add_argument("--save-video", action="store_true",
                   help="write annotated_<filter>.mp4 with readout, strip chart and event banner")
    g.add_argument("--save-tracking-video", action="store_true",
                   help="write tracking_<filter>.mp4: frame k | frame k+1 with feature matches | tilt-flagged frame")
    g.add_argument("--match-lines", type=int, default=40,
                   help="max feature-match lines drawn in the tracking video (default 40)")
    g = ap.add_argument_group("step 4: validation")
    g.add_argument("--imu", help="csv with columns t,roll,pitch (s, deg)")
    g.add_argument("--marks", help="text/csv of manually marked event times in seconds")
    g.add_argument("--tol", type=float, default=0.5, help="match tolerance in seconds (default 0.5)")
    return ap


def run(args):
    """Run the whole pipeline. Returns {method: (events, figure)}."""
    os.makedirs(args.out, exist_ok=True)
    pose_file = os.path.join(args.out, "poses.csv")
    if args.poses:
        P = load_poses(args.poses)
    else:
        if not args.video:
            raise ValueError("a video is required unless a poses file is given")
        print("Step 1: extracting poses (visual odometry)...", file=sys.stderr)
        P = extract_poses(args.video, args.fov, args.fx, args.width, args.mask_top,
                          args.mask_bottom, args.max_seconds, args.min_inliers)
        save_poses(pose_file, P)
        print(f"  tracking ok on {P['ok'].mean() * 100:.0f}% of frames; saved {pose_file}", file=sys.stderr)

    results = {}
    for m in (["lowpass", "kalman"] if args.filter == "both" else [args.filter]):
        results[m] = run_filter(P, args, m, args.out)
    return results


def main():
    ap = build_parser()
    args = ap.parse_args()
    if not args.poses and not args.video:
        ap.error("video is required unless --poses is given")
    run(args)


if __name__ == "__main__":
    main()
