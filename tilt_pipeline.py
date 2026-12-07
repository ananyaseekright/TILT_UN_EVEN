#!/usr/bin/env python3
"""Dashcam tilt-event (jolt) detection.

Pipeline
  1. Pose extraction  : monocular visual odometry -> roll / pitch per frame (+ speed / fallback flags)
  1b. De-spiking      : isolated single-frame VO glitches are removed from the angle steps
  2. Baseline removal : low-pass (Butterworth) OR Kalman filter  (--filter), then 8 Hz smoothing
  3. Candidates       : robust z-score + peak detection on the fast signal, close peaks merged
  3b. Verification    : each candidate must look like a real jolt (local contrast, isolation,
                        amplitude, rebound, not turning, not stopped, not fallback pose, tracked,
                        and visible in the raw pixels: an independent far-field image-shift check)
  4. Validation       : against IMU csv and/or manually marked event times
  (opt) Annotated output video with overlay            (--save-video)
  (opt) 3-panel feature-tracking video                  (--save-tracking-video)

Angle convention (camera upright, looking forward):
  roll  > 0  : right side down        pitch > 0 : nose up
Angles are integrated from per-frame rotation, so they drift; that is fine because
only the fast component is used for detection.

Step 3b only ever REMOVES candidates, so it can lower false positives but never adds events.
Rejected candidates and the reason are written to events_<filter>_rejected.csv.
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


class FarFieldPitch:
    """Independent pitch / roll measurement used to cross-check the visual odometry.

    Phase correlation (no feature tracking, no essential matrix, no fallback) on a band of the image
    holding sky, horizon and distant objects: there forward translation barely moves the picture, so
    what moves it is camera rotation. Per frame pair:
      pitch = atan(dy / f) of the central 128 px blocks      (content moving down = nose up = pitch > 0)
      roll  = -slope of dy across all blocks                 (right side down: content on the right moves up)
      quality = median phase-correlation peak response of the central blocks; low means the band has too
                little texture (night, fog, tunnel, blank sky) and the pixel check must not be trusted."""

    BW = 128

    def __init__(self, w, h, f):
        self.ok = h >= 160 and w >= 3 * self.BW
        if not self.ok:
            return
        self.f = f
        self.y0 = int(0.07 * h)
        self.bh = min(128, int(0.40 * h))
        nb = w // self.BW
        x0 = (w - nb * self.BW) // 2
        self.xs = [x0 + k * self.BW for k in range(nb)]
        xc = np.array([x + self.BW / 2 - w / 2 for x in self.xs])
        self.xc = xc
        self.central = np.abs(xc) <= 0.3 * w
        import cv2
        self.win = cv2.createHanningWindow((self.BW, self.bh), cv2.CV_32F)

    def band(self, gray):
        return gray[self.y0:self.y0 + self.bh].astype(np.float32)

    def step(self, prev_band, band):
        """(pitch step deg, roll step deg, quality) for one frame pair."""
        import cv2
        dys, resp = [], []
        for x in self.xs:
            (_, dy), r = cv2.phaseCorrelate(prev_band[:, x:x + self.BW], band[:, x:x + self.BW], self.win)
            dys.append(dy)
            resp.append(r)
        dys, resp = np.array(dys), np.array(resp)
        pitch = np.degrees(np.arctan(np.median(dys[self.central]) / self.f))
        roll = -np.degrees(np.arctan(np.polyfit(self.xc, dys, 1)[0]))
        return float(pitch), float(roll), float(np.median(resp[self.central]))


def extract_poses(video, fov, fx, width, mask_top, mask_bottom, max_seconds, min_inliers):
    import cv2

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h, scale, K, mask = camera_setup(cap, fov, fx, width, mask_top, mask_bottom)
    STATS["fallback"] = 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(max_seconds * fps) if max_seconds else total
    t, roll, pitch, yaw, ok = [0.0], [0.0], [0.0], [0.0], [True]
    flow, fb = [np.nan], [0]          # speed proxy (median feature shift, px) and fallback flag per frame
    ff = FarFieldPitch(w, h, K[0, 0])
    ipitch, ip = [0.0], 0.0           # independent pitch / roll from raw pixel shifts (cross-check)
    iroll, ir = [0.0], 0.0
    iq = [np.nan]                     # texture quality of the far-field band, per frame
    r = p = y = 0.0
    prev = prev_band = None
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
        band = ff.band(gray) if ff.ok else None
        if prev is not None:
            fb0 = STATS["fallback"]
            a, b, _, R = track_pair(prev, gray, K, mask, min_inliers)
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
            flow.append(float(np.median(np.linalg.norm(b - a, axis=1))) if a is not None and len(a) else np.nan)
            fb.append(int(STATS["fallback"] > fb0))
            if ff.ok:
                dp, dr, q = ff.step(prev_band, band)
                ip += dp
                ir += dr
                ipitch.append(ip)
                iroll.append(ir)
                iq.append(q)
        prev, prev_band = gray, band
        n += 1
        if n % 300 == 0:
            print(f"  VO: {n}/{limit} frames", file=sys.stderr)
    cap.release()
    print(f"  rotation-only fallback solved {STATS['fallback']} frames the pose solver could not", file=sys.stderr)
    P = dict(t=np.array(t), roll=np.array(roll), pitch=np.array(pitch),
             yaw=np.array(yaw), ok=np.array(ok), fps=fps,
             flow=np.array(flow), fb=np.array(fb))
    if ff.ok:
        P["ipitch"], P["iroll"], P["iq"] = np.array(ipitch), np.array(iroll), np.array(iq)
    return P


def save_poses(path, P):
    cols = [P["t"], P["roll"], P["pitch"], P["yaw"], P["ok"].astype(int)]
    names = "t,roll,pitch,yaw,ok"
    if P.get("flow") is not None and P.get("fb") is not None:     # absent for poses from other tools
        cols += [P["flow"], P["fb"].astype(int)]
        names += ",flow,fb"
        if P.get("ipitch") is not None and P.get("iroll") is not None and P.get("iq") is not None:
            cols += [P["ipitch"], P["iroll"], P["iq"]]
            names += ",ipitch,iroll,iq"
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=f"{names}  fps={P['fps']}",
               comments="# ", fmt="%.6f")


def load_poses(path):
    """Reads new files (with flow, fb) and old ones (t,roll,pitch,yaw,ok only)."""
    with open(path) as fh:
        fps = float(fh.readline().split("fps=")[1])
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    P = dict(t=a[:, 0], roll=a[:, 1], pitch=a[:, 2], yaw=a[:, 3], ok=a[:, 4].astype(bool), fps=fps)
    if a.shape[1] >= 7:
        P["flow"], P["fb"] = a[:, 5], a[:, 6].astype(int)
    if a.shape[1] >= 8:
        P["ipitch"] = a[:, 7]          # independent far-field pitch (deg), see FarFieldPitch
    if a.shape[1] >= 10:
        P["iroll"], P["iq"] = a[:, 8], a[:, 9]
    return P


def drop_fallback_rotation(P):
    """The rotation-only homography fallback is biased (fake nose-up pitch, about +0.4 deg per frame
    when the car is slow or stopped). Integrated, it made the pitch climb ~70 deg in one stop-and-go
    and produced a fake 'jolt' at its start and end. Frames solved by the fallback therefore add NO
    rotation here; the fb flag is kept, so the fallback_pose gate still works. The poses.csv on disk
    is not changed. Needs the fb column (poses.csv written by this version)."""
    if P.get("fb") is None:
        return P, None
    bad = np.asarray(P["fb"]) > 0
    Q = dict(P)
    for ch in ("roll", "pitch", "yaw"):
        d = np.r_[0.0, np.diff(P[ch])]
        d[bad] = 0.0
        Q[ch] = np.cumsum(d) + P[ch][0]
    return Q, int(bad.sum())


# --------------------------------------------------------------------------- #
# Step 1b - remove isolated single-frame VO glitches
# --------------------------------------------------------------------------- #


def despike_angle(angle, thr=6.0, neigh=3.0, comp=0.5, span=10):
    """A wrong essential-matrix solution on ONE frame shows up as one huge angle step that never comes
    back: after the high-pass it looks exactly like a jolt. A real jolt differs in two ways:
      * it needs several consecutive large steps (the camera cannot move 1 frame and stop), and
      * it rebounds: the following steps cancel the first one.
    A step is replaced by the local median step only if it is a >thr-sigma outlier, both neighbours are
    ordinary, and the surrounding steps do NOT compensate it. Returns (cleaned angle, glitches fixed)."""
    s = np.diff(angle, prepend=angle[0])
    n = len(s)
    med = np.median(s)
    sig = 1.4826 * np.median(np.abs(s - med))
    if sig < 1e-9:
        return angle.copy(), 0
    fixed = 0
    for i in np.flatnonzero(np.abs(s - med) > thr * sig):
        if i == 0:
            continue
        nb = [s[j] for j in (i - 1, i + 1) if 0 <= j < n]
        if any(abs(v - med) > neigh * sig for v in nb):
            continue                                   # several large steps in a row: physical motion
        w = np.r_[s[max(0, i - span):i], s[i + 1:i + 1 + span]]
        lm = np.median(w)
        if abs(np.sum(w - lm)) >= comp * abs(s[i] - lm):
            continue                                   # the neighbours compensate it: real oscillation
        s[i] = lm
        fixed += 1
    return np.cumsum(s) + angle[0], fixed


def despike_poses(P):
    Q = dict(P)
    total = 0
    for ch in ("roll", "pitch", "yaw"):
        Q[ch], k = despike_angle(P[ch])
        total += k
    return Q, total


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


def split_fast(x, fs, args, method):
    """Baseline removal plus smoothing of the fast part (--band-hi Hz). Frame-to-frame VO noise sits
    far above the ~1-6 Hz where a car body reacts to a bump, so removing it sharpens real jolts."""
    base, fast = split(x, fs, args, method)
    if args.band_hi and 0 < args.band_hi < 0.9 * fs / 2:
        fast = split_lowpass(fast, fs, args.band_hi)[0]
    return base, fast


# --------------------------------------------------------------------------- #
# Step 3 - candidate detection
# --------------------------------------------------------------------------- #


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 1e-9 else 1e-9)


def mad_scale(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def merge_close(idx, score, gap):
    """One physical jolt rings for 0.5-1 s (suspension + the zero-phase filter), which produced
    several peaks. Keep only the strongest peak inside any window of `gap` frames."""
    keep = []
    for i in sorted(idx, key=lambda j: -score[j]):
        if all(abs(i - j) > gap for j in keep):
            keep.append(i)
    return sorted(keep)


def detect_events(t, fast_roll, fast_pitch, fs, k, min_gap, use, k_roll=None, k_pitch=None, merge_gap=0.0):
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
    if merge_gap and merge_gap > min_gap and len(idx):
        idx = merge_close(list(idx), score, int(round(merge_gap * fs)))
    ev = []
    for i in idx:
        cause = "pitch" if zp[i] >= zr[i] else "roll"   # which channel drives the event
        ev.append(dict(t=t[i], score=score[i], roll=fast_roll[i], pitch=fast_pitch[i], cause=cause,
                       idx=int(i)))
    return ev, score


# --------------------------------------------------------------------------- #
# Step 3b - verification of candidates (false-positive reduction)
# --------------------------------------------------------------------------- #


def lagged_corr(x, y, i, half, maxlag):
    """Best correlation of x and y over [i-half, i+half], allowing y to be shifted by up to +-maxlag frames."""
    best = -1.0
    n = len(x)
    a0, a1 = max(0, i - half), min(n, i + half + 1)
    for lag in range(-maxlag, maxlag + 1):
        b0, b1 = a0 + lag, a1 + lag
        if b0 < 0 or b1 > len(y):
            continue
        u, v = x[a0:a1], y[b0:b1]
        if u.std() > 0 and v.std() > 0:
            best = max(best, float(np.corrcoef(u, v)[0, 1]))
    return best


def verify_events(P, fr, fp_, ev, args):
    """Keep only candidates that behave like a surface jolt. Gates (all on the channel that caused
    the event, window +-0.5 s around the peak):
      weak_vs_local_noise  peak < k_local x the noise of the surrounding +-10 s (rough road, shaky VO)
      small_amplitude      peak-to-peak below --min-pp degrees
      not_isolated         energy not --min-iso times the energy of the neighbouring seconds
                           (sustained shaking / rough patch is not a discrete jolt)
      no_rebound           the opposite lobe is < --min-rebound of the main lobe (lane change, braking,
                           road-slope change: one-sided; a bump pushes the body up AND back down)
      turning              yaw rate above --max-yawrate (cornering couples into roll / pitch)
      tracking_poor        < --min-ok of the window frames solved by the VO
      low_speed            median feature shift < --min-flow px (car almost stopped)    [needs flow]
      fallback_pose        > --max-fb of the window solved by the biased rotation-only fallback [needs fb]
      no_pixel_support     the independent far-field pixel-shift signal of the same channel shows no
                           peak of at least --min-pixel-z (+-0.4 s) or, for PITCH events, does not
                           follow the VO waveform (correlation over +-0.3 s, +-1 frame, below
                           --min-pixel-corr). For ROLL events only the peak is required (the
                           independent roll estimate is noisy); a roll event whose waveform does not
                           match is graded borderline. Switched off automatically on a video whose
                           far-field band has too little texture (--min-pixel-quality)
                                                                           [needs ipitch / iroll / iq]
    Returns (accepted, rejected); every event gets pp, local_z, iso, rebound, yawrate, flow, fb, pix_z, pix_corr,
    conf (smallest margin over its thresholds; >= 1 means all passed) and reasons."""
    t, fs = P["t"], P["fps"]
    n = len(t)
    h = max(1, int(round(0.5 * fs)))
    ex = int(round(1.5 * fs))
    near, far = int(round(5 * fs)), int(round(10 * fs))
    yawrate = np.abs(np.gradient(split_lowpass(P["yaw"], fs, 0.5)[0])) * fs
    okv = P["ok"].astype(float)
    flow, fb = P.get("flow"), P.get("fb")
    have_speed = flow is not None and np.isfinite(flow).any()
    sig = {"roll": fr, "pitch": fp_}
    gscale = {c: max(mad_scale(v), 1e-6) for c, v in sig.items()}
    isig = {}                                   # independent far-field signal per channel, if available
    if args.pixel_check:
        for ch, key in (("pitch", "ifast"), ("roll", "ifast_roll")):
            if P.get(key) is not None:
                isig[ch] = P[key]
    izs = {ch: (v - np.median(v)) / max(mad_scale(v), 1e-6) for ch, v in isig.items()}
    # peak search +-0.4 s; waveform comparison over +-0.3 s (about one jolt: a bump is ~0.5 s long, a longer
    # window mostly compares unrelated drift) with +-1 frame tolerance (the two measurements are not
    # frame-synchronous)
    pw, pw2 = max(1, int(round(0.4 * fs))), max(3, int(round(0.3 * fs)))
    acc, rej = [], []
    for e in ev:
        x, g, i = sig[e["cause"]], gscale[e["cause"]], e["idx"]
        a, b = max(0, i - h), min(n, i + h + 1)
        seg = x[a:b]
        up, dn = max(seg.max(), 0.0), max(-seg.min(), 0.0)
        pp = float(seg.max() - seg.min())
        rebound = float(min(up, dn) / max(up, dn)) if max(up, dn) > 0 else 0.0

        sur = np.r_[x[max(0, i - far):max(0, i - ex)], x[min(n, i + ex + 1):min(n, i + far + 1)]]
        ls = max(mad_scale(sur), 0.5 * g) if sur.size >= 2 * fs else g
        local_z = float(np.max(np.abs(x[max(0, i - 3):i + 4])) / ls)

        o = np.r_[x[max(0, i - near):max(0, i - ex)], x[min(n, i + ex + 1):min(n, i + near + 1)]]
        # median (not mean) of the surrounding energy: a neighbouring big jolt must not hide this one,
        # while sustained shaking (rough road) still raises it. 0.4549 = median of chi-square(1)
        ms_out = (np.median(o ** 2) if o.size >= fs else np.median(x ** 2)) / 0.4549
        iso = float(np.mean(seg ** 2) / max(ms_out, (0.5 * g) ** 2))

        yr = float(yawrate[i])
        okf = float(okv[a:b].mean())
        mflow, fbf = np.nan, np.nan
        if have_speed:
            fl = flow[a:b][np.isfinite(flow[a:b])]
            mflow = float(np.median(fl)) if fl.size else np.nan
            if fb is not None:
                fbf = float(np.mean(fb[a:b]))

        pixz = pixc = np.nan
        if e["cause"] in isig:
            pixz = float(np.max(np.abs(izs[e["cause"]][max(0, i - pw):i + pw + 1])))
            pixc = lagged_corr(x, isig[e["cause"]], i, pw2, 1)

        why = []
        if local_z < args.k_local:
            why.append("weak_vs_local_noise")
        if pp < args.min_pp:
            why.append("small_amplitude")
        if iso < args.min_iso:
            why.append("not_isolated")
        if rebound < args.min_rebound:
            why.append("no_rebound")
        if yr > args.max_yawrate:
            why.append("turning")
        if okf < args.min_ok:
            why.append("tracking_poor")
        if np.isfinite(mflow) and mflow < args.min_flow:
            why.append("low_speed")
        if np.isfinite(fbf) and fbf > args.max_fb:
            why.append("fallback_pose")
        # pitch: the independent signal must show a peak AND follow the VO waveform. roll: the independent
        # roll estimate is noisy (about 1 deg), so its waveform can disagree even for a real, large jolt;
        # there a peak alone counts as support, and the event is only graded borderline if the waveform
        # does not match.
        weak_wave = False
        if np.isfinite(pixz):
            if e["cause"] == "pitch":
                if pixz < args.min_pixel_z or pixc < args.min_pixel_corr:
                    why.append("no_pixel_support")
            else:
                if pixz < args.min_pixel_z:
                    why.append("no_pixel_support")
                weak_wave = pixc < args.min_pixel_corr

        pairs = [(local_z, args.k_local), (pp, args.min_pp), (iso, args.min_iso), (rebound, args.min_rebound)]
        if np.isfinite(pixz):
            pairs.append((pixz, args.min_pixel_z))
        margins = [m / th for m, th in pairs if th > 0]
        e2 = dict(e, pp=pp, local_z=local_z, iso=iso, rebound=rebound, yawrate=yr, flow=mflow, fb=fbf,
                  pix_z=pixz, pix_corr=pixc,
                  conf=float(min(margins)) if margins else float("inf"), reasons="|".join(why))
        e2["grade"] = "" if why else ("clear" if e2["conf"] >= 1.25 and not weak_wave else "borderline")
        (rej if why else acc).append(e2)
    return acc, rej


def write_events_csv(path, evs, with_reasons=False):
    with open(path, "w") as fh:
        fh.write("t,score,roll_deg,pitch_deg,cause,pp_deg,local_z,isolation,rebound,confidence,pix_z,pix_corr,grade"
                 + (",reasons\n" if with_reasons else "\n"))
        for e in evs:
            opt = lambda k, f: (f % e[k]) if k in e and np.isfinite(e[k]) else ""
            line = (f"{e['t']:.3f},{e['score']:.2f},{e['roll']:.3f},{e['pitch']:.3f},{e['cause']},"
                    + (f"{e['pp']:.3f},{e['local_z']:.2f},{e['iso']:.2f},{e['rebound']:.2f},{e['conf']:.2f},"
                       f"{opt('pix_z', '%.1f')},{opt('pix_corr', '%.2f')},{e.get('grade', '')}"
                       if "pp" in e else ",,,,,,,"))
            fh.write(line + (f",{e['reasons']}\n" if with_reasons else "\n"))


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


def pixel_channel(P, args, method):
    """Adds the filtered independent far-field signals (ifast / ifast_roll) used by the no_pixel_support
    gate, unless the band has too little texture to trust (median phase-correlation response while the
    car is moving below --min-pixel-quality): then the gate is switched off for this video and says so,
    instead of silently rejecting real events."""
    P = dict(P)
    fs = P["fps"]
    if not args.pixel_check or P.get("ipitch") is None:
        return P
    if P.get("iq") is not None:
        mov = np.isfinite(P["iq"])
        if P.get("flow") is not None:
            mov &= np.nan_to_num(P["flow"], nan=0.0) > args.min_flow
        q = float(np.median(P["iq"][mov])) if mov.sum() > 30 else float("nan")
        P["pixel_quality"] = q
        if np.isfinite(q) and q < args.min_pixel_quality:
            print(f"  WARNING: the far-field band of this video has too little texture for the pixel check "
                  f"(quality {q:.2f} < {args.min_pixel_quality:g}: night, fog, tunnel, blank sky?). "
                  f"no_pixel_support gate is OFF; events are verified by the other gates only.", file=sys.stderr)
            return P
        print(f"  pixel check: far-field texture quality {q:.2f} (>= {args.min_pixel_quality:g}, trusted)",
              file=sys.stderr)
    P["ifast"] = split_fast(P["ipitch"], fs, args, method)[1]
    if P.get("iroll") is not None:
        P["ifast_roll"] = split_fast(P["iroll"], fs, args, method)[1]
    return P


def run_filter(P, args, method, out):
    t = P["t"]
    fs = P["fps"]
    br, fr = split_fast(P["roll"], fs, args, method)
    bp, fp_ = split_fast(P["pitch"], fs, args, method)
    P = pixel_channel(P, args, method)
    cand, score = detect_events(t, fr, fp_, fs, args.k, args.min_gap, args.use, args.k_roll, args.k_pitch,
                                args.merge_gap)
    if args.verify:
        ev, rej = verify_events(P, fr, fp_, cand, args)
        if "flow" not in P:
            print("  note: poses file has no speed/fallback columns -> low_speed and fallback_pose gates "
                  "are skipped (re-run step 1 to enable them)", file=sys.stderr)
        if args.pixel_check and P.get("ipitch") is None:
            print("  note: poses file has no ipitch column -> no_pixel_support gate is skipped "
                  "(re-run step 1 on the video to enable it)", file=sys.stderr)
        print(f"\n[{method}] {len(cand)} candidates -> {len(ev)} tilt events ({len(rej)} rejected)")
    else:
        ev, rej = cand, []
        print(f"\n[{method}] {len(ev)} tilt events")
    for e in ev:
        print(f"  t={e['t']:8.2f}s  z={e['score']:5.1f}  roll={e['roll']:+.2f}  pitch={e['pitch']:+.2f}"
              f"  cause={e['cause']}" + (f"  conf={e['conf']:.2f} {e['grade']}" if "conf" in e else ""))
    for e in rej:
        print(f"  rejected t={e['t']:8.2f}s  z={e['score']:5.1f}  -> {e['reasons']}")
    write_events_csv(os.path.join(out, f"events_{method}.csv"), ev)
    if args.verify:
        write_events_csv(os.path.join(out, f"events_{method}_rejected.csv"), rej, with_reasons=True)

    report = {}
    pred = [e["t"] for e in ev]
    if args.marks:
        truth = load_marks(args.marks)
        if args.verify:
            report["marks (raw detector)"] = match_events([e["t"] for e in cand], truth, args.tol)
        report["marks"] = match_events(pred, truth, args.tol)
    if args.imu:
        ti, ri, pi = load_imu(args.imu)
        fsi = 1.0 / np.median(np.diff(ti))
        _, ifr = split_fast(ri, fsi, args, method)
        _, ifp = split_fast(pi, fsi, args, method)
        iev, _ = detect_events(ti, ifr, ifp, fsi, args.k, args.min_gap, args.use, args.k_roll, args.k_pitch,
                               args.merge_gap)
        report["imu"] = match_events(pred, [e["t"] for e in iev], args.tol)
        # signal-level agreement of the fast components
        grid = np.arange(max(t[0], ti[0]), min(t[-1], ti[-1]), 1.0 / 30)
        c = np.corrcoef(np.interp(grid, t, fr), np.interp(grid, ti, ifr))[0, 1]
        print(f"  fast-roll correlation with IMU: {c:+.2f}")
    for name, (tp, fpn, fn, offs) in report.items():
        p, r, f = prf(tp, fpn, fn)
        off = f"{np.mean(offs):+.2f}s" if offs else "n/a"
        print(f"  vs {name:20s}: TP={tp} FP={fpn} FN={fn}  precision={p:.2f} recall={r:.2f} F1={f:.2f}"
              f"  mean offset={off}")

    fig = plot(P, br, fr, bp, fp_, score, ev, args, method, out, rej)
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


def plot(P, br, fr, bp, fp_, score, ev, args, method, out, rej=()):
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
    for e in rej:                                   # rejected candidates: grey
        for a in ax:
            a.axvline(e["t"], color="0.5", alpha=.5, lw=.8, ls="--")
    for e in ev:                                    # accepted events: red
        for a in ax:
            a.axvline(e["t"], color="r", alpha=.35, lw=.8)
    if args.marks:
        for m in load_marks(args.marks):
            ax[2].axvline(m, color="g", ls=":", lw=1.2)
    ax[0].set_title(f"filter = {method}   (red = accepted, grey dashed = rejected, green dotted = marked)")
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
    g.add_argument("--no-despike", dest="despike", action="store_false",
                   help="keep isolated single-frame VO glitches (default: remove them)")
    g.add_argument("--fb-rotation", choices=["zero", "keep"], default="zero",
                   help="rotation of frames solved by the biased fallback: zero = ignore it (default), "
                        "keep = integrate it as before")
    g = ap.add_argument_group("step 2: baseline removal")
    g.add_argument("--filter", choices=["lowpass", "kalman", "both"], default="lowpass")
    g.add_argument("--cutoff", type=float, default=0.5, help="lowpass cutoff Hz (default 0.5)")
    g.add_argument("--q", type=float, default=2.0, help="kalman process noise, deg/s^2 (default 2)")
    g.add_argument("--r", type=float, default=0.3, help="kalman measurement noise, deg (default 0.3)")
    g.add_argument("--band-hi", type=float, default=8.0,
                   help="smooth the fast signal below this Hz to drop VO noise (default 8, 0 = off)")
    g = ap.add_argument_group("step 3: candidate detection")
    g.add_argument("--k", type=float, default=4.0, help="robust-z threshold (default 4)")
    g.add_argument("--k-roll", type=float, help="roll-only z threshold (default: same as --k)")
    g.add_argument("--k-pitch", type=float, help="pitch-only z threshold (default: same as --k)")
    g.add_argument("--min-gap", type=float, default=0.5, help="min seconds between events")
    g.add_argument("--merge-gap", type=float, default=1.5,
                   help="peaks closer than this are one jolt, strongest kept (default 1.5 s, 0 = off)")
    g.add_argument("--use", nargs="+", default=["roll", "pitch"], choices=["roll", "pitch"])
    g = ap.add_argument_group("step 3b: false-positive verification")
    g.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip verification (return the raw candidates)")
    g.add_argument("--k-local", type=float, default=4.0,
                   help="peak must exceed this many times the local (+-10 s) noise (default 4)")
    g.add_argument("--min-pp", type=float, default=1.0, help="min peak-to-peak in degrees (default 1.0)")
    g.add_argument("--min-iso", type=float, default=3.0,
                   help="min energy ratio event window / surrounding seconds (default 3)")
    g.add_argument("--min-rebound", type=float, default=0.3,
                   help="min opposite-lobe / main-lobe ratio (default 0.3, 0 = off)")
    g.add_argument("--max-yawrate", type=float, default=8.0, help="reject while turning faster, deg/s (default 8)")
    g.add_argument("--min-flow", type=float, default=0.6,
                   help="reject when median feature shift (px/frame at the processing width) is below this = "
                        "car stopped or crawling (default 0.6; normal driving is about 1.2-3)")
    g.add_argument("--no-pixel-check", dest="pixel_check", action="store_false",
                   help="skip the no_pixel_support gate (independent far-field pixel-shift check)")
    g.add_argument("--min-pixel-z", type=float, default=3.0,
                   help="no_pixel_support: the independent pitch must peak at least this many robust sigma "
                        "within +-0.4 s of a pitch event (default 3)")
    g.add_argument("--min-pixel-quality", type=float, default=0.4,
                   help="the pixel check is trusted only if the far-field band's phase-correlation response "
                        "(median, while driving) is at least this (default 0.4; normal footage about 0.9, fog 0.5, blank sky 0.3, night 0.07)")
    g.add_argument("--min-pixel-corr", type=float, default=0.8,
                   help="no_pixel_support: correlation of the independent and VO fast pitch over +-0.3 s, "
                        "+-1 frame lag allowed (default 0.8)")
    g.add_argument("--max-fb", type=float, default=0.3,
                   help="reject when more than this share of the window used the fallback pose (default 0.3)")
    g.add_argument("--min-ok", type=float, default=0.8,
                   help="min share of tracked frames in the window (default 0.8)")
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
    ap.set_defaults(despike=True, verify=True)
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
        save_poses(pose_file, P)                      # raw poses are cached untouched
        print(f"  tracking ok on {P['ok'].mean() * 100:.0f}% of frames; saved {pose_file}", file=sys.stderr)
    if not args.poses and not args.fx:
        print(f"  camera model: horizontal FOV {args.fov:g} deg assumed; every angle in the output scales with "
              f"it, so give --fov for your camera (VIOFO A229 Pro: about 112)", file=sys.stderr)
    if args.fb_rotation == "zero":
        P, nfb = drop_fallback_rotation(P)
        if nfb is None:
            print("  WARNING: this poses file is from an old version (no fallback column). The biased "
                  "fallback rotation cannot be removed from it, so slow/stopped stretches can produce FAKE "
                  "events, and the pixel check is off. Re-extract from the video before trusting the result.",
                  file=sys.stderr)
        else:
            print(f"  fallback frames: {nfb} ({nfb / len(P['t']) * 100:.1f}%) add no rotation", file=sys.stderr)
    if args.despike:
        P, nfix = despike_poses(P)
        print(f"  removed {nfix} isolated single-frame VO glitches", file=sys.stderr)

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