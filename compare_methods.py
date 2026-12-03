#!/usr/bin/env python3
"""Compare roll/pitch estimation front-ends under IDENTICAL filtering and event detection.

Every method turns the same video into per-frame roll/pitch steps. Those go through the same
low-pass (or Kalman) filter and the same z-score detector from tilt_pipeline.py, so any difference
in the results comes from the pose estimation only.

Built-in methods
  essential           KLT tracking + essential matrix; frames it cannot solve get NO rotation
                      (the original pipeline, before the fallback)
  essential+fallback  same, but unsolved frames use the rotation-only homography (current pipeline)
  flow2d              no 3-D geometry: a 2-D similarity fit of the tracked points
                      (pitch <- vertical shift, yaw <- horizontal shift, roll <- image rotation)
  orb-essential       ORB descriptor matching instead of KLT tracking, then essential matrix
                      (a feature-matching front end; NOT ORB-SLAM3: no map, no bundle adjustment)
External method
  orbslam3            --orbslam-traj CameraTrajectory.txt (TUM format) from a real ORB-SLAM3 run.
                      Use --export-orbslam DIR to write the frames + settings it needs.

Outputs (in --out): comparison.md, comparison.csv, compare_<filter>.png, poses_<method>.csv
"""
import argparse
import os
import sys
import time

import numpy as np

import tilt_pipeline as tp

BUILTIN = ["essential", "essential+fallback", "flow2d", "orb-essential"]


# --------------------------------------------------------------------------- #
# per-pair solvers: each returns (pitch_step, roll_step, yaw_step) in degrees, or None
# --------------------------------------------------------------------------- #


def lk_pair(prev, gray, mask, min_inl):
    import cv2
    p0 = cv2.goodFeaturesToTrack(prev, 600, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < min_inl:
        return None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
    st = st.ravel() == 1
    return p0[st].reshape(-1, 2), p1[st].reshape(-1, 2)


def steps_from_R(R):
    import cv2
    rv = np.degrees(cv2.Rodrigues(R)[0].ravel())   # x2 = R x1 ; camera orientation step is the negative
    return -rv[0], -rv[2], -rv[1]


def solve_essential(a, b, K, min_inl):
    import cv2
    if a is None or len(a) < min_inl:
        return None
    E, inl = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    cnt, R, _, _ = cv2.recoverPose(E, a, b, K, mask=inl)
    return steps_from_R(R) if cnt >= min_inl else None


def solve_fallback(a, b, K, min_inl):
    if a is None or len(a) < min_inl:
        return None
    R, _ = tp.rotation_from_homography(a, b, K, min_inl)
    return steps_from_R(R) if R is not None else None


def solve_flow2d(a, b, K, min_inl):
    import cv2
    if a is None or len(a) < min_inl:
        return None
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if M is None or int(inl.sum()) < min_inl:
        return None
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    phi = np.degrees(np.arctan2(M[1, 0], M[0, 0]))          # image rotation
    c = M @ np.array([cx, cy, 1.0])                          # where the picture centre went
    pitch = np.degrees(np.arctan2(c[1] - cy, f))             # scene moves down = nose up
    yaw = -np.degrees(np.arctan2(c[0] - cx, f))
    return pitch, -phi, yaw


class OrbFrontEnd:
    """ORB descriptors + brute-force matching between consecutive frames, then essential matrix."""

    def __init__(self, mask, K, min_inl):
        import cv2
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.mask, self.K, self.min_inl = mask, K, min_inl
        self.prev = None

    def step(self, gray):
        cur = self.orb.detectAndCompute(gray, self.mask)
        prev, self.prev = self.prev, cur
        if prev is None or prev[1] is None or cur[1] is None:
            return None
        m = self.bf.match(prev[1], cur[1])
        if len(m) < self.min_inl:
            return None
        a = np.float32([prev[0][x.queryIdx].pt for x in m])
        b = np.float32([cur[0][x.trainIdx].pt for x in m])
        return solve_essential(a, b, self.K, self.min_inl)


# --------------------------------------------------------------------------- #
# external ORB-SLAM3
# --------------------------------------------------------------------------- #


def poses_from_tum(path, fps, start_frame, n):
    """CameraTrajectory.txt from ORB-SLAM3: `ts tx ty tz qx qy qz qw`, camera-to-world (Twc)."""
    from scipy.spatial.transform import Rotation as Rot
    rows = np.loadtxt(path, ndmin=2)
    frame_of = np.round(rows[:, 0] * fps).astype(int)
    by_frame = {f: i for i, f in enumerate(frame_of)}
    pitch = roll = yaw = 0.0
    out = dict(pitch=[0.0], roll=[0.0], yaw=[0.0], ok=[True])
    prevC = None
    j = by_frame.get(start_frame)
    if j is not None:
        prevC = Rot.from_quat(rows[j, 4:8]).as_matrix()
    for k in range(1, n):
        j = by_frame.get(start_frame + k)
        ok = False
        if j is not None:
            C = Rot.from_quat(rows[j, 4:8]).as_matrix()
            if prevC is not None:
                d = np.degrees(Rot.from_matrix(prevC.T @ C).as_rotvec())   # camera orientation step
                pitch += d[0]; yaw += d[1]; roll += d[2]
                ok = True
            prevC = C
        else:
            prevC = None
        out["pitch"].append(pitch); out["roll"].append(roll); out["yaw"].append(yaw); out["ok"].append(ok)
    return {k: np.array(v) for k, v in out.items()}


def export_orbslam(video, outdir, start, duration, width, fov, fx, mask_top, mask_bottom):
    """Write frames, rgb.txt and a settings template so ORB-SLAM3 (mono_tum) can be run on the clip."""
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h, scale, K, _ = tp.camera_setup(cap, fov, fx, width, mask_top, mask_bottom)
    s0, n = int(start * fps), int(duration * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    os.makedirs(os.path.join(outdir, "rgb"), exist_ok=True)
    with open(os.path.join(outdir, "rgb.txt"), "w") as fh:
        fh.write("# timestamp filename\n")
        for k in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA) if scale < 1 else fr
            name = f"rgb/{(s0 + k) / fps:.6f}.png"
            cv2.imwrite(os.path.join(outdir, name), fr)
            fh.write(f"{(s0 + k) / fps:.6f} {name}\n")
    yaml = f"""%YAML:1.0
# TEMPLATE written by compare_methods.py. Check the key names against the README of your ORB-SLAM3
# version (newer versions use File.version / Camera1.* keys). The distortion values below are ZERO:
# replace them with your real calibration, otherwise wide-angle dashcams will track badly.
Camera.type: "PinHole"
Camera.fx: {K[0, 0]:.4f}
Camera.fy: {K[1, 1]:.4f}
Camera.cx: {K[0, 2]:.4f}
Camera.cy: {K[1, 2]:.4f}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.k3: 0.0
Camera.width: {w}
Camera.height: {h}
Camera.fps: {fps:.2f}
Camera.RGB: 0
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
"""
    with open(os.path.join(outdir, "dashcam.yaml"), "w") as fh:
        fh.write(yaml)
    print(f"Wrote frames, rgb.txt and dashcam.yaml to {outdir}\nRun, e.g.:\n"
          f"  ./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt {outdir}/dashcam.yaml {outdir}\n"
          f"then:  python3 compare_methods.py VIDEO --start {start} --duration {duration} "
          f"--orbslam-traj CameraTrajectory.txt")


# --------------------------------------------------------------------------- #
# main experiment
# --------------------------------------------------------------------------- #


def run_methods(args):
    import cv2
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h, scale, K, mask = tp.camera_setup(cap, args.fov, args.fx, args.width, args.mask_top, args.mask_bottom)
    s0, n = int(args.start * fps), int(args.duration * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)

    names = [m for m in args.methods if m in BUILTIN]
    steps = {m: [(0.0, 0.0, 0.0)] for m in names}
    ok = {m: [True] for m in names}
    cost = {m: 0.0 for m in names}
    flows = [np.inf]                    # median |flow| per pair, to find slow / near-stationary frames
    orb = OrbFrontEnd(mask, K, args.min_inliers) if "orb-essential" in names else None
    prev = None
    track_time = 0.0
    for k in range(n):
        good, frame = cap.read()
        if not good:
            break
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if orb is not None:
            t0 = time.perf_counter()
            o = orb.step(gray)
            cost["orb-essential"] += time.perf_counter() - t0
        if prev is not None:
            t0 = time.perf_counter()
            a, b = lk_pair(prev, gray, mask, args.min_inliers)
            track_time += time.perf_counter() - t0
            flows.append(float(np.median(np.linalg.norm(b - a, axis=1))) if a is not None and len(a) else np.inf)
            res = {}
            for m in names:
                t0 = time.perf_counter()
                if m == "essential":
                    res[m] = solve_essential(a, b, K, args.min_inliers)
                elif m == "essential+fallback":
                    r = solve_essential(a, b, K, args.min_inliers)
                    res[m] = r if r is not None else solve_fallback(a, b, K, args.min_inliers)
                elif m == "flow2d":
                    res[m] = solve_flow2d(a, b, K, args.min_inliers)
                elif m == "orb-essential":
                    res[m] = o
                cost[m] += time.perf_counter() - t0
            for m in names:
                steps[m].append(res[m] if res[m] is not None else (0.0, 0.0, 0.0))
                ok[m].append(res[m] is not None)
        prev = gray
        if k and k % 300 == 0:
            print(f"  {k}/{n} frames", file=sys.stderr)
    cap.release()
    N = len(flows)
    t = (s0 + np.arange(N)) / fps
    P = {}
    for m in names:
        s = np.array(steps[m])
        P[m] = dict(t=t, pitch=np.cumsum(s[:, 0]), roll=np.cumsum(s[:, 1]), yaw=np.cumsum(s[:, 2]),
                    ok=np.array(ok[m]), fps=fps, step_pitch=s[:, 0],
                    ms=(cost[m] + (track_time if m != "orb-essential" else 0.0)) / max(N - 1, 1) * 1000)
    if args.orbslam_traj:
        o = poses_from_tum(args.orbslam_traj, fps, s0, N)
        s_p = np.diff(np.r_[0.0, o["pitch"]])
        P["orbslam3"] = dict(t=t, pitch=o["pitch"], roll=o["roll"], yaw=o["yaw"], ok=o["ok"], fps=fps,
                             step_pitch=s_p, ms=float("nan"))
    return P, np.array(flows), t


def analyse(P, flows, t, args):
    fs = next(iter(P.values()))["fps"]
    ref = []
    if args.marks:
        ref = [x for x in tp.load_marks(args.marks) if t[0] <= x <= t[-1]]
    imu = None
    if args.imu:
        ti, ri, pi = tp.load_imu(args.imu)
        sel = (ti >= t[0]) & (ti <= t[-1])
        imu = (ti[sel], ri[sel], pi[sel])
    slow = flows < args.slow_flow
    R = {}
    for m, p in P.items():
        if args.filter == "lowpass":
            _, fr = tp.split_lowpass(p["roll"], fs, args.cutoff)
            _, fp = tp.split_lowpass(p["pitch"], fs, args.cutoff)
        else:
            _, fr = tp.split_kalman(p["roll"], fs, args.q, args.r)
            _, fp = tp.split_kalman(p["pitch"], fs, args.q, args.r)
        ev, score = tp.detect_events(t, fr, fp, fs, args.k, args.min_gap, ["roll", "pitch"],
                                     args.k_roll, args.k_pitch)
        d = dict(fast_roll=fr, fast_pitch=fp, ev=ev, ev_t=[e["t"] for e in ev], score=score)
        d["ok_pct"] = p["ok"].mean() * 100
        d["n_ev"] = len(ev)
        d["n_pitch"] = sum(e["cause"] == "pitch" for e in ev)
        d["n_roll"] = len(ev) - d["n_pitch"]
        d["pitch_range"] = float(np.ptp(p["pitch"]))
        sp = p["step_pitch"][1:][slow[1:]]
        d["slow_pitch_bias"] = float(np.mean(sp)) if len(sp) else float("nan")   # truth ~ 0 on average
        d["ms"] = p["ms"]
        if ref:
            tpn, fpn, fn, offs = tp.match_events(d["ev_t"], ref, args.tol)
            d["prec"], d["rec"], d["f1"] = tp.prf(tpn, fpn, fn)
            d["off"] = float(np.mean(offs)) if offs else float("nan")
        if imu is not None:
            ti, ri, pi = imu
            g = np.arange(max(t[0], ti[0]), min(t[-1], ti[-1]), 1 / 30)
            fsi = 1.0 / np.median(np.diff(ti))
            _, ifr = tp.split_lowpass(ri, fsi, args.cutoff)
            _, ifp = tp.split_lowpass(pi, fsi, args.cutoff)
            d["corr_roll"] = float(np.corrcoef(np.interp(g, t, fr), np.interp(g, ti, ifr))[0, 1])
            d["corr_pitch"] = float(np.corrcoef(np.interp(g, t, fp), np.interp(g, ti, ifp))[0, 1])
        R[m] = d
    return R, ref, slow


def agreement(R, tol):
    names = list(R)
    M = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            tpn, fpn, fn, _ = tp.match_events(R[a]["ev_t"], R[b]["ev_t"], tol)
            M[i, j] = tp.prf(tpn, fpn, fn)[2]
    return names, M


def report(R, ref, slow, t, args):
    names = list(R)
    has_ref = bool(ref)
    has_imu = any("corr_roll" in d for d in R.values())
    cols = ["method", "tracked %", f"events (k={args.k})", "pitch / roll", "pitch range (deg)",
            "slow-frame pitch bias (deg/frame)", "ms / frame"]
    if has_ref:
        cols += ["precision", "recall", "F1", "mean offset (s)"]
    if has_imu:
        cols += ["corr fast roll", "corr fast pitch"]
    rows = []
    for m in names:
        d = R[m]
        row = [m, f"{d['ok_pct']:.1f}", d["n_ev"], f"{d['n_pitch']} / {d['n_roll']}", f"{d['pitch_range']:.1f}",
               "n/a" if np.isnan(d["slow_pitch_bias"]) else f"{d['slow_pitch_bias']:+.4f}", "n/a" if np.isnan(d["ms"]) else f"{d['ms']:.1f}"]
        if has_ref:
            row += [f"{d['prec']:.2f}", f"{d['rec']:.2f}", f"{d['f1']:.2f}",
                    "n/a" if np.isnan(d["off"]) else f"{d['off']:+.2f}"]
        if has_imu:
            row += [f"{d['corr_roll']:+.2f}", f"{d['corr_pitch']:+.2f}"]
        rows.append(row)
    names2, M = agreement(R, args.tol)

    lines = [f"# Method comparison", "",
             f"Video: `{os.path.basename(args.video)}`, window {t[0]:.1f} s to {t[-1]:.1f} s "
             f"({len(t)} frames), filter = {args.filter}, k = {args.k}, match tolerance = {args.tol} s",
             f"Slow frames (median flow < {args.slow_flow} px): {int(slow.sum())} of {len(t)}", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    if has_ref:
        lines += ["", f"Reference: {len(ref)} marked events in this window."]
    lines += ["", "## Event agreement between methods (F1, 1.0 = identical event lists)", "",
              "| | " + " | ".join(names2) + " |", "|" + "---|" * (len(names2) + 1)]
    for i, a in enumerate(names2):
        lines.append(f"| **{a}** | " + " | ".join(f"{M[i, j]:.2f}" for j in range(len(names2))) + " |")
    lines += ["", "## How to read this", "",
              "- **tracked %**: share of frames the method could solve. Unsolved frames add no rotation.",
              "- **pitch range**: total span of the summed pitch. Large values mean drift.",
              "- **slow-frame pitch bias**: average pitch step on frames where the picture barely moves. "
              "Over many frames the true value is close to 0, so a clearly positive or negative number means bias.",
              "- **precision / recall / F1 / offset** need `--marks` (hand-marked times); **corr** needs `--imu`.",
              "- Without marks or IMU there is no ground truth: agreement between methods is not accuracy."]
    md = "\n".join(lines)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "comparison.md"), "w") as fh:
        fh.write(md + "\n")
    with open(os.path.join(args.out, "comparison.csv"), "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    print(md)


def plot(P, R, ref, t, args):
    from matplotlib.figure import Figure
    names = list(R)
    fig = Figure(figsize=(13, 2.2 * len(names) + 1))
    ax = fig.subplots(len(names), 1, sharex=True, squeeze=False)[:, 0]
    for a, m in zip(ax, names):
        d = R[m]
        a.plot(t, d["fast_pitch"], lw=.7, label="fast pitch")
        a.plot(t, d["fast_roll"], lw=.7, alpha=.7, label="fast roll")
        for e in d["ev"]:
            a.axvline(e["t"], color="r", alpha=.35, lw=.8)
        for x in ref:
            a.axvline(x, color="g", ls=":", lw=1.2)
        a.set_ylabel(m, fontsize=8)
        a.text(0.995, 0.88, f"{d['n_ev']} events, {d['ok_pct']:.0f}% tracked", transform=a.transAxes,
               ha="right", va="top", fontsize=8)
    ax[0].legend(ncol=2, fontsize=8, loc="upper left")
    ax[-1].set_xlabel("time (s)")
    ax[0].set_title("fast tilt per method (red = detected, green dotted = marked)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"compare_{args.filter}.png"), dpi=110)


def save_poses(P, out):
    for m, p in P.items():
        tp.save_poses(os.path.join(out, f"poses_{m.replace('+', '_')}.csv"), p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="compare_out")
    ap.add_argument("--start", type=float, default=0.0, help="clip start, seconds")
    ap.add_argument("--duration", type=float, default=60.0, help="clip length, seconds")
    ap.add_argument("--methods", nargs="+", default=BUILTIN, choices=BUILTIN)
    ap.add_argument("--orbslam-traj", help="CameraTrajectory.txt from ORB-SLAM3 (TUM format)")
    ap.add_argument("--export-orbslam", metavar="DIR", help="write frames/rgb.txt/yaml for ORB-SLAM3, then exit")
    g = ap.add_argument_group("shared pose settings (same defaults as tilt_pipeline.py)")
    g.add_argument("--fov", type=float, default=100)
    g.add_argument("--fx", type=float)
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--mask-top", type=float, default=0.30)
    g.add_argument("--mask-bottom", type=float, default=0.20)
    g.add_argument("--min-inliers", type=int, default=40)
    g = ap.add_argument_group("shared filter / detector settings")
    g.add_argument("--filter", choices=["lowpass", "kalman"], default="lowpass")
    g.add_argument("--cutoff", type=float, default=0.5)
    g.add_argument("--q", type=float, default=2.0)
    g.add_argument("--r", type=float, default=0.3)
    g.add_argument("--k", type=float, default=4.0)
    g.add_argument("--k-roll", type=float)
    g.add_argument("--k-pitch", type=float)
    g.add_argument("--min-gap", type=float, default=0.5)
    g = ap.add_argument_group("evaluation")
    g.add_argument("--marks", help="hand-marked event times in seconds (video time)")
    g.add_argument("--imu", help="csv t,roll,pitch (seconds, degrees, video time)")
    g.add_argument("--tol", type=float, default=0.5)
    g.add_argument("--slow-flow", type=float, default=1.5, help="median flow below this = 'slow' frame (px)")
    args = ap.parse_args()

    if args.export_orbslam:
        export_orbslam(args.video, args.export_orbslam, args.start, args.duration, args.width, args.fov,
                       args.fx, args.mask_top, args.mask_bottom)
        return
    os.makedirs(args.out, exist_ok=True)
    print(f"Running {', '.join(args.methods)} on {args.duration:.0f} s from {args.start:.0f} s ...",
          file=sys.stderr)
    P, flows, t = run_methods(args)
    save_poses(P, args.out)
    R, ref, slow = analyse(P, flows, t, args)
    plot(P, R, ref, t, args)
    report(R, ref, slow, t, args)


if __name__ == "__main__":
    main()
