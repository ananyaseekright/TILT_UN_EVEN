"""jolt_gyro.py - find road jolts (sudden pitch / roll of the car) in ANY dashcam video, from the picture alone,
and say when each one STARTED.

How it works (three ideas, all different from "track corners, add up angles, filter the drift"):

 1. VISUAL GYROSCOPE.  For every pair of consecutive frames, ALL pixels vote on one question: "by how many degrees
    did the camera turn (pitch, yaw, roll) so that frame 2 looks like frame 1?"  A bad pixel (a passing car, a
    wiper, a reflection) is outvoted automatically.  The output is a turn RATE per frame - nothing is added up,
    so nothing can drift and no baseline filter is needed.
 2. SHOCK MATCHED FILTER.  A real jolt has a fixed physical signature: the car body is hit and then rings like a
    damped spring (pitch up/down a few times in about a second).  A bank of such ring shapes (different ringing
    frequency, damping, run-up and start moment inside a frame) is slid along the rate signal.  The place where a shape fits
    best (relative to the noise of THIS video) is where the jolt starts, and the same fit gives its size and the
    direction of its first move.
 3. MATCHING PURSUIT + PHYSICS CHECKS.  The best jolt is fitted and subtracted, then the rest is searched again (so
    ringing is not counted twice, but a second impact is).  Every candidate must also pass physical checks: left and
    right half of the picture must report the same turn, sky and road must move the same way, the vehicle must not
    be turning, and a smooth one-way manoeuvre (lane change, braking) must not explain the signal better.

Only genuine jolts are reported (high / medium confidence).  Smaller bumps of about 1-1.5 degrees that pass every
physical check but are not clearly bigger than the usual bounce of the road go to jolts_rejected.csv with the reason.
Running with --low (or include_low=True) also reports them, marked "low", drawn orange / dashed, with a "note".

Odd videos it copes with: frozen / repeated frames (the lost timing is put back), variable frame rate or a wrong
frame rate in the file header (frames are re-sampled evenly using the video's own time stamps), on-screen text or
logos that never move (ignored), 60 / 120 fps (every 2nd / 4th frame), upside-down or black-barred pictures.

Usage:   python3 jolt_gyro.py video.mp4 [--fov 100] [--video] [--out folder]
Output:  jolts.csv (start time, size, direction, confidence ...), jolts_rejected.csv, overview.png,
         closeups.png, optional annotated.mp4.   Needs numpy, scipy, opencv, matplotlib.
Limits:  smallest reported jolt about 1.2-1.5 degrees by default; sizes scale with --fov; night, fog and tunnels are
         outside what it was tested on (a warning is printed); it cannot promise zero false alarms or zero misses.
         For a slowly ringing jolt (about 1 Hz, several equal swings) the exact START can differ by up to ~0.5 s
         between two re-encodings of the same drive - the PEAK time is the steadier number.
"""
import numpy as np
import cv2
from scipy.signal import fftconvolve, find_peaks
from numpy.lib.stride_tricks import sliding_window_view

# ======================================================================================================================
#  1. Direct visual gyroscope
# ======================================================================================================================
class DirectGyro:
    def __init__(self, w, h, f, levels=3, iters=(3, 2, 1), strides=(1, 2, 3), sigma=1.0, rows=(0.08, 0.90), expansion=False):
        self.w, self.h, self.f = w, h, f
        self.nl, self.iters, self.sigma = levels, iters, sigma
        self.expansion = expansion
        self.npar = 6 if expansion else 5
        self.rows = rows
        self.lv = []
        for l in range(levels):
            s = 2 ** l
            lw, lh = w // s, h // s
            ys, xs = np.mgrid[0:lh, 0:lw].astype(np.float32)
            self.lv.append(dict(w=lw, h=lh, f=f / s, xs=xs, ys=ys, st=strides[l] if l < len(strides) else 1))
        self.set_mask(None)

    def set_mask(self, use):
        """use: bool (h, w) of pixels allowed (None = all). Precomputes the flat pixel lists of every level."""
        for l, L in enumerate(self.lv):
            lw, lh, f = L["w"], L["h"], L["f"]
            m = np.zeros((lh, lw), bool)
            m[int(self.rows[0] * lh):int(self.rows[1] * lh), 2:-2] = True
            if use is not None:
                m &= cv2.resize(use.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST) > 0
            st = L["st"]
            if st > 1:
                g = np.zeros_like(m)
                g[::st, ::st] = True
                m &= g
            idx = np.flatnonzero(m.ravel())
            x = L["xs"].ravel()[idx] - (lw - 1) / 2
            y = L["ys"].ravel()[idx] - (lh - 1) / 2
            L["idx"] = idx
            L["x"], L["y"] = x, y
            L["Au"] = np.stack([x * y / f, -(f + x * x / f), y], 1).astype(np.float32)
            L["Av"] = np.stack([f + y * y / f, -x * y / f, -x], 1).astype(np.float32)
            # full-image rotation flow basis, for warping
            xf = L["xs"] - (lw - 1) / 2
            yf = L["ys"] - (lh - 1) / 2
            L["Bu"] = np.stack([xf * yf / f, -(f + xf * xf / f), yf], -1).astype(np.float32)
            L["Bv"] = np.stack([f + yf * yf / f, -xf * yf / f, -xf], -1).astype(np.float32)

    def prep(self, gray):
        g = cv2.GaussianBlur(gray, (0, 0), self.sigma)
        pyr = [g]
        for _ in range(1, self.nl):
            pyr.append(cv2.pyrDown(pyr[-1]))
        out = []
        for l, im in enumerate(pyr):
            L = self.lv[l]
            ix = cv2.Scharr(im, cv2.CV_32F, 1, 0).ravel()[L["idx"]] / 32.0
            iy = cv2.Scharr(im, cv2.CV_32F, 0, 1).ravel()[L["idx"]] / 32.0
            J = (ix[:, None] * L["Au"] + iy[:, None] * L["Av"]).astype(np.float32)
            i0 = im.ravel()[L["idx"]]
            cols = [J, np.ones((len(i0), 1), np.float32), (i0 - i0.mean())[:, None]]
            if self.expansion:
                cols.append((ix * L["x"] + iy * L["y"])[:, None].astype(np.float32))
            Jf = np.concatenate(cols, 1)
            out.append((im, Jf, i0, np.abs(ix) > np.abs(iy)))
        return out

    def step(self, A, B):
        """A, B = prep() of frame k and k + 1.  Returns dict(w=(pitch, yaw, roll) in degrees, sig, info)."""
        w = np.zeros(3)
        H = e = wt = None
        for l in range(self.nl - 1, -1, -1):
            L = self.lv[l]
            _, Jf, i0, _ = A[l]
            I1 = B[l][0]
            idx = L["idx"]
            for it in range(self.iters[l]):
                fu = L["Bu"] @ w.astype(np.float32)
                fv = L["Bv"] @ w.astype(np.float32)
                I1w = cv2.remap(I1, L["xs"] + fu, L["ys"] + fv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                r = I1w.ravel()[idx] - i0
                wt = np.ones(len(r), np.float32)
                for k in range(3):
                    Jw = Jf * wt[:, None]
                    H = Jw.T @ Jf + 1e-3 * np.eye(self.npar, dtype=np.float32)
                    p = np.linalg.solve(H, -(Jw.T @ r))
                    e = r + Jf @ p
                    sub = e[::7]
                    s = max(1.4826 * np.median(np.abs(sub - np.median(sub))), 1.0) * 4.685
                    wt = ((1 - np.clip(e / s, -1, 1) ** 2) ** 2).astype(np.float32)
                w = w + p[:3].astype(np.float64)
        # (1) pitch seen by parts of the picture alone (other turns fixed at the global value): for a real camera
        # rotation every part agrees, a passing vehicle or a near object moves only one part
        L = self.lv[0]
        Jf0 = A[0][1]
        J0 = Jf0[:, 0]
        x, y = L["x"], L["y"]
        parts = dict(pl=x < 0, pr=x >= 0, pt=y < -L["h"] / 6, pb=y > L["h"] / 6)
        part = {}
        for k, m in parts.items():
            den = float(np.sum(wt[m] * J0[m] ** 2)) + 1e-6
            part[k] = float(np.degrees(w[0] - np.sum(wt[m] * J0[m] * e[m]) / den))
        # (2) two independent pixel sets: pixels whose gradient is mostly vertical (they feel horizontal motion, V)
        # and mostly horizontal (they feel vertical motion, H). Each set alone gives its own estimate of the turn.
        vert = A[0][3]
        split = {}
        for k, m in (("v", vert), ("h", ~vert)):
            Jm = Jf0[m]
            Hm = (Jm * wt[m][:, None]).T @ Jm + 1e-3 * np.eye(self.npar, dtype=np.float32)
            dp = np.linalg.solve(Hm, -((Jm * wt[m][:, None]).T @ e[m]))
            split[k] = np.degrees(w + dp[:3])
        rms = float(np.sqrt(np.sum(wt * e * e) / max(float(wt.sum()), 1.0)))
        # precision of this frame pair: pixel noise / sqrt(information); small texture = large uncertainty
        try:
            cov = np.linalg.inv(H.astype(np.float64))
            se = np.degrees(np.sqrt(np.maximum(np.diag(cov)[[0, 2]], 0))) * rms
        except np.linalg.LinAlgError:
            se = np.array([np.inf, np.inf])
        return dict(w=np.degrees(w), rms=rms, info=float(wt.sum()), se=se, wv=split["v"], wh=split["h"], **part)


# ======================================================================================================================
#  2. Shock matched filter, matching pursuit and the physical checks
# ======================================================================================================================
def theta(tau, f, zeta):
    w = 2 * np.pi * f
    wd = w * np.sqrt(1 - zeta ** 2)
    return np.where(tau > 0, np.exp(-zeta * w * np.maximum(tau, 0)) * np.sin(wd * np.maximum(tau, 0)), 0.0)


def make_bank(fs, freqs=(0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.5, 5.0), zetas=(0.1, 0.2, 0.35, 0.5), excite=(0.0, 0.12, 0.25, 0.4),
              subs=(0.0, 0.5), length=1.4):
    """Per-frame ANGLE INCREMENTS of unit-amplitude jolts. A jolt = an excitation of length T_e (the wheel climbing
    the bump; 0 = a sudden knock) followed by the damped ringing of the body (frequency f, damping zeta). The
    template starts at sub-frame offset s (fraction of one frame)."""
    L = int(round(length * fs))
    dt = 1.0 / (16 * fs)
    tt = np.arange(0, length + 1 / fs, dt)
    bank = []
    for f in freqs:
        for z in zetas:
            w = 2 * np.pi * f
            wd = w * np.sqrt(1 - z ** 2)
            imp = np.exp(-z * w * tt) * np.sin(wd * tt)                     # angle after a unit knock
            for te in excite:
                n_e = max(1, int(round(te / dt)))
                ker = np.ones(n_e) / n_e                                   # excitation spread over T_e
                th = np.convolve(imp, ker)[:len(tt)]
                for s in subs:
                    t_inc = (np.arange(L + 1) - s) / fs                     # times of the frame boundaries after onset
                    thf = np.interp(t_inc, tt, th, left=0.0)
                    thf[t_inc < 0] = 0.0
                    h = np.diff(thf)
                    bank.append(dict(f=f, zeta=z, te=te, sub=s, h=h, norm=float(np.linalg.norm(h)),
                                     pp=float(th.max() - th.min()), first_pos=bool(np.argmax(th) < np.argmin(th)),
                                     t_pk=float(tt[int(np.argmax(np.abs(th)))])))
    return bank


def make_pulses(fs, widths=(0.25, 0.5, 1.0), length=3.0):
    """Unipolar rate pulses = smooth one-way angle change (lane change, braking, slope, bend). The 'not a jolt' rival."""
    L = int(round(length * fs))
    t = (np.arange(L) + 0.5) / fs
    out = []
    for w in widths:
        h = np.exp(-0.5 * ((t - length / 2) / w) ** 2)
        out.append(dict(h=h, norm=float(np.linalg.norm(h)), width=w))
    return out


def match(x, h):
    """c[n0] = sum_k h[k] x[n0 + k]   (n0 = first sample of the template)"""
    return fftconvolve(x, h[::-1], mode="full")[len(h) - 1:len(h) - 1 + len(x)]


def local_scale(c, fs, block=5.0, win=30.0):
    """Robust scale (1.4826 MAD about 0) of c, in blocks of `block` s each using +-win/2 s around it, linearly joined."""
    n = len(c)
    nb = max(1, int(round(n / (block * fs))))
    centres = (np.arange(nb) + 0.5) * n / nb
    half = int(win * fs / 2)
    sc = np.empty(nb)
    for i, m in enumerate(centres.astype(int)):
        seg = c[max(0, m - half):m + half]
        sc[i] = 1.4826 * np.median(np.abs(seg - np.median(seg)))
    sc = np.maximum(sc, 1e-9)
    return np.interp(np.arange(n), centres, sc)


class Opts:
    z_stop = 5.0           # stop looking for more jolts when the best remaining fit is below this many sigma
    z_pitch = 6.0          # smallest accepted significance (sigma of THIS video's own matched-filter noise)
    z_roll = 8.0           # roll needs more evidence (its estimate is noisier)
    min_pp = 1.0           # smallest reported jolt: visible swing of the fast angle, degrees
    min_pp_roll = 1.5
    min_fit = 0.6          # smallest fitted size of the single impact (deg, peak-to-peak of the fitted waveform)
    max_yaw = 12.0         # deg/s: while turning faster than this the rotation is a manoeuvre
    max_disagree = 0.35    # left and right halves must give the same pitch (relative error, see detect)
    min_tb_corr = 0.7      # sky half and road half must move the same way (waveform correlation)
    min_top_gain = 0.15    # ... and the sky half must show at least this share of the global swing
    min_ratio = 4.0        # an event must swing this many times more than the usual 1-s swing of this video there
    # LOW-CONFIDENCE tier: a bump whose picture evidence is fully consistent (every physical test below passes) but that
    # misses one SOFT test narrowly is still reported, marked "low", instead of being thrown away.
    low_tier = False       # OFF by default: only genuine jolts are reported.  True (command line --low) also reports the
                           # borderline 1-1.5 degree bumps, marked "low".
    low_dz = 1.0           # soft test "weak_vs_noise": allowed this many sigma below z_pitch / z_roll
    low_ratio = 2.0        # soft test "not_above_background": pitch must still swing this many times the usual 1-s swing
    low_ratio_roll = 3.5   # ... roll (noisier) needs more
    min_sep = 0.35         # s: a pitch and a roll fit this close are the same bump
    merge_gap = 1.0        # s: impacts closer than this are one event (the strongest fit wins)
    kmax = 40


def pursuit(x, bank, fs, z_stop, kmax, refine=0.4, amp_floor=0.3):
    """Matching pursuit: repeatedly take the best-fitting jolt waveform (any shape / onset in the bank), subtract it,
    and look again at what is LEFT. Ringing of an impact is explained by its own waveform and does not trigger a new
    event, while a second impact (the rear axle of a speed breaker) leaves a residual and does."""
    n = len(x)
    L = len(bank[0]["h"])
    M = len(bank)
    U = np.stack([b["h"] / b["norm"] for b in bank], 1)                     # (L, M) unit-norm waveforms
    norms = np.array([b["norm"] for b in bank])
    C = np.stack([match(x, U[:, m]) for m in range(M)])                     # (M, n) match with the original signal
    S = np.stack([local_scale(C[m], fs) for m in range(M)])                 # noise scale per waveform, fixed
    ppm = np.array([b["pp"] for b in bank]) / norms                          # swing (deg) per unit of C
    xp = np.r_[x, np.zeros(L)]
    comps = []
    for _ in range(kmax):
        # a fit smaller than amp_floor degrees is never an impact, however quiet the video is around it (a parked
        # car or frozen frames have almost no noise, so a 0.1 degree wobble would otherwise look 'significant')
        Zm = np.abs(C) / S * (np.abs(C) * ppm[:, None] >= amp_floor)
        m, n0 = np.unravel_index(np.argmax(Zm), Zm.shape)
        z = float(Zm[m, n0])
        if z < z_stop:
            break
        # detection was by significance (z); now that a jolt is there, its exact start and shape are refined by plain
        # least squares over the whole waveform (best explained energy within +-0.4 s), which is not tilted towards
        # high-frequency shapes the way a per-shape significance is
        if refine > 0:
            half = int(refine * fs)
            lo_, hi_ = max(0, n0 - half), min(n, n0 + half + 1)
            m, k = np.unravel_index(np.argmax(np.abs(C[:, lo_:hi_])), (M, hi_ - lo_))
            n0 = lo_ + int(k)
        A = C[m, n0] / norms[m]
        comps.append(dict(n0=int(n0), m=int(m), A=float(A), z=z))
        xp[n0:n0 + L] -= A * bank[m]["h"]
        lo, hi = max(0, n0 - L + 1), min(n, n0 + L)
        C[:, lo:hi] = (sliding_window_view(xp, L)[lo:hi] @ U).T
    return comps


def rival_z(x_res, n0, pulses, scales, fs):
    """Best one-way-manoeuvre fit (unipolar rate pulse, 0.25-1 s wide) near n0, in sigma of this video."""
    n = len(x_res)
    best = 0.0
    for p, S in zip(pulses, scales):
        Lp = len(p["h"])
        u = p["h"] / p["norm"]
        xp = np.r_[np.zeros(Lp), x_res, np.zeros(Lp)]
        for c in range(max(0, n0 - int(0.5 * fs)), min(n, n0 + int(1.2 * fs))):
            a = c - Lp // 2 + Lp
            best = max(best, abs(float(u @ xp[a:a + Lp])) / S[min(c, len(S) - 1)])
    return best


def ambient_swing(fast, fs, win=15.0):
    """Typical 1-second peak-to-peak swing of the fast angle around each moment (median over +-win s): how restless
    the road / camera is in THIS video right there."""
    n = len(fast)
    L = max(2, int(fs))
    w = sliding_window_view(np.r_[fast, np.zeros(L)], L)[:n]
    pp = w.max(1) - w.min(1)
    out = np.empty(n)
    h = int(win * fs)
    for i in range(0, n, L):
        out[i:i + L] = np.median(pp[max(0, i - h):i + h])
    return np.maximum(out, 0.05)


def detect(rate, parts, se, fs, opt=None, bank=None):
    """rate: (n, 3) camera rotation per frame in degrees (pitch, yaw, roll); parts: (n, 4) pitch of the left / right
    half and the top / bottom band; se: (n, 2) per-frame precision (pitch, roll).  Returns (events, rejected, diag)."""
    from scipy.signal import butter, sosfiltfilt
    opt = opt or Opts()
    bank = bank or make_bank(fs)
    pulses = make_pulses(fs)
    n = len(rate)
    ch = {"pitch": rate[:, 0], "roll": rate[:, 2]}
    hp = butter(2, 0.5 / (fs / 2), "high", output="sos")
    lp = butter(2, min(8.0, 0.45 * fs) / (fs / 2), "low", output="sos")
    fast = {k: sosfiltfilt(lp, sosfiltfilt(hp, np.cumsum(v))) for k, v in ch.items()}
    pscale = []
    for p in pulses:
        c = match(ch["pitch"], p["h"] / p["norm"])
        pscale.append(local_scale(np.r_[np.zeros(len(p["h"]) // 2), c][:n], fs))
    yaw = np.abs(np.convolve(rate[:, 1], np.ones(int(fs)) / int(fs), mode="same")) * fs
    seref = [np.median(se[1:, 0]), np.median(se[1:, 1])]

    amb = {k: ambient_swing(v, fs) for k, v in fast.items()}
    items = []
    for k, v in ch.items():
        for c in pursuit(v, bank, fs, opt.z_stop, max(opt.kmax, int(n / fs / 3))):
            b = bank[c["m"]]
            pp_fit = abs(c["A"]) * b["pp"]
            if pp_fit < 0.5 * opt.min_fit:
                continue                                   # shape-mismatch crumbs, not an impact
            items.append(dict(cause=k, n0=c["n0"], A=c["A"], z=c["z"], b=b, m=c["m"], pp_fit=pp_fit,
                              t_on=(c["n0"] - 1 + b["sub"]) / fs))
    items.sort(key=lambda d: -d["z"])                      # strongest first: ringing / crumbs next to it are absorbed
    ev, rej = [], []
    for it in items:
        near = [e for e in ev if abs(e["t"] - it["t_on"]) <= opt.merge_gap]
        if near:
            e = near[0]
            if it["cause"] != e["cause"] and abs(e["t"] - it["t_on"]) <= opt.min_sep and not e["other_cause"]:
                e["other_cause"], e["pp_other"] = it["cause"], float(it["pp_fit"])      # same bump, other axis
            continue
        cause, b, n0, Af = it["cause"], it["b"], it["n0"], it["A"]
        tpk = int(round(n0 + b["t_pk"] * fs))
        seg = fast[cause][max(0, tpk - int(0.5 * fs)):tpk + int(0.5 * fs) + 1]
        pp = float(np.ptp(seg)) if len(seg) else 0.0
        soft, hard = [], []                                # soft tests may be missed narrowly (low tier); hard tests never
        zmin = opt.z_pitch if cause == "pitch" else opt.z_roll
        if it["z"] < zmin:
            soft.append("weak_vs_noise")
        if pp < (opt.min_pp if cause == "pitch" else opt.min_pp_roll):
            soft.append("small_amplitude")
        if it["pp_fit"] < opt.min_fit:
            hard.append("small_fit")
        a0 = max(0, int(round(it["t_on"] * fs)))
        seg2 = fast[cause][a0:a0 + int(0.8 * fs) + 1]                  # the first strong extreme actually seen after the start
        t_peak = it["t_on"]
        if len(seg2):
            mag = np.abs(seg2)
            big = [k for k in find_peaks(mag)[0] if mag[k] >= 0.6 * mag.max()]     # first strong extreme of the ringing
            t_peak = (a0 + (big[0] if big else int(np.argmax(mag)))) / fs
        e = dict(t=float(it["t_on"]), t_peak=float(t_peak), z=float(it["z"]), cause=cause, pp=pp,
                 pp_fit=float(it["pp_fit"]), amp=float(Af), f=b["f"], zeta=b["zeta"], te=b["te"], n0=int(n0), m=int(it["m"]),
                 first_move=("nose up first" if (Af > 0) == b["first_pos"] else "nose down first") if cause == "pitch"
                 else ("right side down first" if (Af > 0) == b["first_pos"] else "left side down first"),
                 pp_other=0.0, other_cause="", tier="normal", note="")
        w0, w1 = max(0, n0 - 1), min(n, n0 + int(1.2 * fs))
        # Parts-of-the-picture test. A real camera rotation is seen by every part of the picture. Left and right
        # halves look at the same depths, so they must agree closely. Sky and road halves look at very different
        # depths: a bump also lifts the camera, which adds apparent motion to the near road only, and a cloudy sky
        # has little texture, so their AMPLITUDES may differ. Their WAVEFORMS must still agree (same shape, same sign).
        pl, pr, pt, pb = (parts[w0:w1, q] - np.median(parts[w0:w1, q]) for q in range(4))
        gx = rate[w0:w1, 0] - np.median(rate[w0:w1, 0])
        if cause == "roll":
            gx = rate[w0:w1, 2] - np.median(rate[w0:w1, 2])
        gg = float(gx @ gx) + 1e-12
        corr = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12))
        e["disagree"] = float(np.sqrt(np.sum((pl - pr) ** 2) / gg)) if cause == "pitch" else \
            float(np.sqrt(np.sum((pl - pr) ** 2) / (float(np.sum((rate[w0:w1, 0] - np.median(rate[w0:w1, 0])) ** 2)) + gg)))
        e["tb_corr"] = corr(pt, pb)
        e["top_gain"] = float(pt @ gx / gg) if cause == "pitch" else 1.0
        if e["disagree"] > opt.max_disagree:
            hard.append("parts_disagree")
        if cause == "pitch" and (e["tb_corr"] < opt.min_tb_corr or e["top_gain"] < opt.min_top_gain):
            hard.append("sky_road_disagree")
        e["ratio"] = float(pp / amb[cause][min(n - 1, n0)])
        if e["ratio"] < opt.min_ratio:
            soft.append("not_above_background")
        e["yaw_rate"] = float(yaw[min(n - 1, n0)])
        if e["yaw_rate"] > opt.max_yaw:
            hard.append("turning")
        # how far may the soft tests be missed? (floor of the low tier)
        low_ok = (not soft) or (opt.low_tier
                                and not ("weak_vs_noise" in soft and it["z"] < zmin - opt.low_dz)
                                and not ("small_amplitude" in soft and pp < opt.min_pp)
                                and not ("not_above_background" in soft
                                         and e["ratio"] < (opt.low_ratio if cause == "pitch" else opt.low_ratio_roll)))
        rz = rival_z(rate[:, 0 if cause == "pitch" else 2], n0, pulses, pscale, fs) if (not hard and low_ok) else 0.0
        e["rival_z"] = float(rz)
        if rz > it["z"]:
            hard.append("manoeuvre_not_jolt")
        q = 0 if cause == "pitch" else 1
        e["texture_ratio"] = float(np.median(se[w0:w1, q]) / seref[q])
        if e["texture_ratio"] > 3.0:
            hard.append("too_little_texture")
        why = hard + soft if (hard or not low_ok) else []
        if not why and soft:                                   # every hard test passed, soft ones narrowly missed
            e["tier"] = "low"
            e["reasons"] = "|".join(soft)
            notes = []
            if "not_above_background" in soft:
                notes.append(f"stands out only {e['ratio']:.1f}x from the usual bounce of the road here")
            if "weak_vs_noise" in soft:
                notes.append(f"only {it['z']:.1f} sigma above this video's noise")
            if "small_amplitude" in soft:
                notes.append(f"{pp:.1f} deg roll swing is below the usual {opt.min_pp_roll:g} deg for roll")
            e["note"] = "; ".join(notes)
        else:
            e["reasons"] = "|".join(why)
        if why and any(abs(r["t"] - e["t"]) <= opt.merge_gap and r["cause"] == e["cause"] for r in rej):
            continue                                       # same rejected bump seen again (display only)
        (rej if why else ev).append(e)
    return sorted(ev, key=lambda d: d["t"]), sorted(rej, key=lambda d: d["t"]), dict(fast=fast)

# ======================================================================================================================
#  3. Video -> camera rotation per frame (with a cache), warnings, outputs
# ======================================================================================================================
import argparse
import csv
import os
import sys
import time

WORK_WIDTH = 640


class Cancelled(Exception):
    """raised when the caller (the GUI) asks to stop"""


def static_overlay_mask(cap, n_total, w, h, sc, stride, samples=48):
    """Pixels that belong to the camera and not to the scene: on-screen text (speed, GPS, time, logo), black bars.
    They have sharp edges that stay PIXEL-FOR-PIXEL identical from frame to frame while the car drives, which no
    scene edge does. Found from ~48 frame pairs spread over the video.  Returns (mask or None, fraction of picture)."""
    lo = int(0.02 * n_total)
    idx = np.linspace(lo, max(lo + 1, n_total - 4 * stride), samples).astype(int)
    same = np.zeros((h, w), np.float32)
    grad = np.zeros((h, w), np.float32)
    k = 0
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok1, f1 = cap.read()
        for _ in range(stride - 1):
            cap.grab()
        ok2, f2 = cap.read()
        if not (ok1 and ok2):
            continue
        g = []
        for f in (f1, f2):
            x = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if sc != 1:
                x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            g.append(x.astype(np.float32))
        same += np.abs(g[0] - g[1]) <= 1.0
        grad += np.hypot(cv2.Scharr(g[0], cv2.CV_32F, 1, 0), cv2.Scharr(g[0], cv2.CV_32F, 0, 1)) / 32.0
        k += 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if k < 12:
        return None, 0.0
    same /= k
    grad /= k
    edge = grad >= 12.0
    st = edge & (same >= 0.9)
    body = np.zeros((h, w), bool)
    body[int(0.08 * h):int(0.90 * h)] = True
    tex = (grad >= 5.0) & body                  # any texture at all: if most of it never changes, the car is stopped
    if tex.sum() > 200 and ((same >= 0.9) & tex).sum() > 0.5 * tex.sum():
        return None, 0.0
    m = cv2.dilate(st.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    frac = float((m & body).sum() / max(body.sum(), 1))
    return (m if frac > 0.002 else None), frac


def fill_stalls(rate, parts, se, fs, max_run=6):
    """Some cameras / encoders repeat the previous picture instead of a new one (a frozen frame). A repeated frame
    measures ZERO rotation, and the rotation that really happened shows up all at once in the next real frame, so a
    smooth jolt gets a notch in it and its start time shifts by up to a second.
    A repeated frame is recognised by two things together: the picture matches the previous one almost perfectly
    (tiny fit error) AND the measured rotation is practically zero.  The rotation of the group [repeated frames +
    the next real frame] is then spread evenly over the group: the total angle is exactly the same (nothing is
    invented, nothing drifts), only the timing is put back.  Runs longer than max_run frames are left alone (a stopped
    car or a long freeze is not repaired).  Returns corrected copies and the number of repeated frames found."""
    rate, parts = rate.copy(), parts.copy()
    s = se[:, 0]
    ok = np.isfinite(s[1:])
    if ok.sum() < 30:
        return rate, parts, 0
    med = np.median(s[1:][ok])
    dup = np.zeros(len(s), bool)
    dup[1:] = (s[1:] < 0.25 * med) & (np.abs(rate[1:]).max(1) * fs < 0.4)
    n, i, filled = len(s), 1, 0
    while i < n:
        if dup[i]:
            j = i
            while j + 1 < n and dup[j + 1]:
                j += 1
            if j - i + 1 <= max_run and j + 1 < n and not dup[j + 1]:
                for arr in (rate, parts):
                    arr[i:j + 2] = arr[i:j + 2].mean(axis=0)
                filled += j - i + 1
            i = j + 1
        else:
            i += 1
    return rate, parts, filled


def even_in_time(R, PT, INFO, SE, ts, fs_header):
    """Variable frame rate (some phone / dashcam apps record frames at uneven spacing, or the header frame rate is not
    the real one).  The angle between frames is still measured correctly, so: add the steps up into the camera
    angle, read that angle off at evenly spaced instants (using the frame time stamps stored in the video), and
    difference again.  Returns the evenly spaced data and its real frame rate."""
    dt = np.diff(ts)
    fs_new = 1.0 / float(np.median(dt))
    tt = ts - ts[0]
    u = np.arange(0.0, tt[-1], 1.0 / fs_new)
    idx = np.clip(np.searchsorted(tt, u, side="left"), 0, len(tt) - 1)
    def resample(X):
        A = np.cumsum(X, axis=0)
        Au = np.stack([np.interp(u, tt, A[:, c]) for c in range(A.shape[1])], 1)
        out = np.zeros_like(Au)
        out[1:] = np.diff(Au, axis=0)
        return out
    return resample(R), resample(PT), INFO[idx], SE[idx], fs_new, tt[idx]


def timing_irregular(ts, fs_header):
    """True when the frame time stamps say the frames are NOT evenly spaced at the header frame rate."""
    if len(ts) < 60 or not np.all(np.isfinite(ts)):
        return False
    dt = np.diff(ts)
    med = float(np.median(dt))
    if med <= 1e-4 or (dt <= 0).mean() > 0.01:
        return False                                                     # no usable time stamps from this backend
    uneven = float((np.abs(dt - med) > 0.3 * med).mean())
    wrong_header = abs(1.0 / med / fs_header - 1.0) > 0.08
    return uneven > 0.03 or wrong_header


def extract_rates(video, fov, max_seconds=None, log=print, cancel=None):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    warn = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps < 5 or fps > 130:
        warn.append(f"the video header gives fps={fps}: assuming 30 fps, so every time below may be off")
        fps = 30.0
    stride = max(1, int(round(fps / 30.0))) if fps > 40 else 1          # 60/120 fps: use every 2nd/4th frame
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if h0 > w0:
        warn.append("portrait video: a dashcam normally films landscape; pitch and roll may not mean what they say")
    sc = WORK_WIDTH / w0
    w, h = WORK_WIDTH, int(round(h0 * sc))
    f = (w / 2) / np.tan(np.radians(fov) / 2)
    G = DirectGyro(w, h, f, expansion=True)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ovl, ofrac = static_overlay_mask(cap, n_total, w, h, sc, stride) if n_total > 200 else (None, 0.0)
    if ovl is not None:
        G.set_mask(~ovl)
        log(f"  ignoring {100 * ofrac:.1f}% of the picture that never moves (on-screen text / logo)")
    prev, R, PT, INFO, SE, bright, contrast, TS = None, [], [], [], [], [], [], []
    n_goal = n_total // stride if n_total > 0 else 0
    if max_seconds and n_goal:
        n_goal = min(n_goal, int(max_seconds * fps / stride))
    t0, n = time.time(), 0
    while True:
        ok, fr = cap.read()
        if not ok or (max_seconds and n * stride / fps > max_seconds):
            break
        if cancel is not None and n % 10 == 0 and cancel():
            cap.release()
            raise Cancelled()
        TS.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if sc != 1:
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        if n % 15 == 0:
            body = g[int(0.1 * h):int(0.8 * h)]
            bright.append(float(body.mean()))
            contrast.append(float(body.std()))
        cur = G.prep(g.astype(np.float32))
        if prev is None:
            R.append([0, 0, 0]); PT.append([0, 0, 0, 0]); INFO.append(0.0); SE.append([np.inf, np.inf])
        else:
            o = G.step(prev, cur)
            R.append(o["w"]); PT.append([o["pl"], o["pr"], o["pt"], o["pb"]]); INFO.append(o["info"]); SE.append(o["se"])
        prev = cur
        n += 1
        for _ in range(stride - 1):
            cap.grab()
        if n % 150 == 0:
            el = time.time() - t0
            if n_goal:
                log(f"  {min(100, 100 * n / n_goal):3.0f}%   {n * stride / fps:5.0f} s of video done "
                    f"({el:.0f} s elapsed, about {max(0, el * (n_goal - n) / n):.0f} s left)")
            else:
                log(f"  {n * stride / fps:6.0f} s of video done ({el:.0f} s elapsed)")
    cap.release()
    if sc > 1.01:
        warn.append(f"low resolution ({w0}x{h0}): small jolts may be missed")
    secs = n * stride / fps
    if secs < 20:
        warn.append(f"only {secs:.0f} s of video: the noise level of the video is learned from it, so results are less reliable")
    if np.median(bright) < 45:
        warn.append("very dark video (night / tunnel): night driving is outside what this method has been tested for")
    if np.median(contrast) < 18:
        warn.append("very low contrast (fog / haze / dirty windscreen): the picture has little to measure, expect missed jolts")
    R, PT, INFO, SE = np.array(R), np.array(PT), np.array(INFO), np.array(SE)
    fs_out, tframe = fps / stride, None
    ts = np.array(TS)
    if timing_irregular(ts, fps / stride):
        try:
            R, PT, INFO, SE, fs_out, tframe = even_in_time(R, PT, INFO, SE, ts, fps / stride)
            warn.append(f"the frames are not evenly spaced in time (variable frame rate / header says {fps / stride:.1f} fps, "
                        f"real about {fs_out:.1f} fps): the camera angle was re-sampled evenly in time using the video's own time stamps")
            log(f"  uneven frame timing found: re-sampled evenly at {fs_out:.1f} frames per second")
        except Exception:
            warn.append("the frame timing of this video is uneven and could not be corrected: times may be off by a fraction of a second")
    return dict(rate=R, parts=PT, info=INFO, se=SE, fps=fs_out, stride=stride,
                fov=fov, bright=float(np.median(bright)), contrast=float(np.median(contrast)),
                tframe=(tframe if tframe is not None else np.zeros(0))), warn


# ----------------------------------------------------------------------------------------------------------------------
def template_rate(bank, e, fs):
    """The fitted jolt as camera rate (deg/s) per frame starting at event frame n0 (for plots)."""
    return e["amp"] * bank[e["m"]]["h"] * fs


def write_events(path, events, rejected):
    cols = ["onset_s", "peak_s", "axis", "size_deg", "first_move", "other_axis_size_deg", "significance_sigma",
            "ring_hz", "damping", "left_right_error", "sky_road_corr", "confidence", "note"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for e in events:
            w.writerow([f"{e['t']:.2f}", f"{e['t_peak']:.2f}", e["cause"], f"{e['pp']:.2f}", e["first_move"],
                        f"{e['pp_other']:.2f}", f"{e['z']:.1f}", f"{e['f']:.2f}", f"{e['zeta']:.2f}",
                        f"{e['disagree']:.2f}", f"{e['tb_corr']:.2f}", e["confidence"], e.get("note", "")])
    with open(path.replace(".csv", "_rejected.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["onset_s", "axis", "size_deg", "significance_sigma", "why_rejected"])
        for e in rejected:
            w.writerow([f"{e['t']:.2f}", e["cause"], f"{e['pp']:.2f}", f"{e['z']:.1f}", e["reasons"]])


def grade(events):
    for e in events:
        if e.get("tier") == "low":
            e["confidence"] = "low"        # real camera swing, every physical test passed, but a soft test was narrowly missed
        else:
            e["confidence"] = "high" if (e["z"] >= 15 and e["pp"] >= 1.5 and e["disagree"] < 0.15) else "medium"


def fig_overview(name, rate, fs, events, rejected, fast, warn):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    t = np.arange(len(rate)) / fs
    fig = Figure(figsize=(15, 8.5))
    FigureCanvasAgg(fig)
    ax = fig.subplots(3, 1, sharex=True)
    ax[0].plot(t, rate[:, 0] * fs, lw=0.6, color="#1f5fa8")
    ax[0].set_ylabel("pitch rate\n(deg/s, + = nose up)")
    ax[1].plot(t, fast["pitch"], lw=0.8, color="#1f5fa8", label="pitch")
    ax[1].plot(t, fast["roll"], lw=0.8, color="#c0652a", label="roll")
    ax[1].set_ylabel("fast angle (deg)\n0.5-8 Hz band")
    ax[1].legend(loc="upper right", ncol=2)
    ax[2].plot(t, rate[:, 2] * fs, lw=0.6, color="#c0652a")
    ax[2].set_ylabel("roll rate\n(deg/s, + = right side down)")
    ax[2].set_xlabel("video time (s)")
    for e in events:
        low = e.get("tier") == "low"
        col = "#e08a00" if low else "#d62728"
        for a in ax:
            a.axvline(e["t"], color=col, lw=1.0, alpha=0.9, ls="--" if low else "-")
        ax[1].annotate(f"{e['pp']:.1f}\u00b0", (e["t"], ax[1].get_ylim()[1]), xytext=(2, -11), textcoords="offset points",
                       fontsize=8, color=col, rotation=90, va="top")
    for e in rejected:
        ax[1].axvline(e["t"], color="#888", lw=0.7, ls=":", alpha=0.8)
    for a in ax:
        a.grid(alpha=0.25)
    n_low = sum(1 for e in events if e.get("tier") == "low")
    head = f"{len(events) - n_low} jolts" + (f" + {n_low} low confidence" if n_low else "")
    ax[0].set_title(f"{name}: {head} (red line = estimated START of each jolt, number = size of the visible swing"
                    + ("; orange dashed = low confidence" if n_low else "") + "; grey dotted = candidates rejected)", fontsize=11)
    if warn:
        fig.text(0.01, 0.003, "WARNING: " + " | ".join(warn)[:230], fontsize=8, color="#b00020")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    return fig


def fig_closeups(rate, fs, events, bank, max_n=18):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    evs = sorted(events, key=lambda e: -e["z"])[:max_n]
    evs = sorted(evs, key=lambda e: e["t"])
    if not evs:
        return None
    cols = 3
    rows = int(np.ceil(len(evs) / cols))
    fig = Figure(figsize=(15, 2.9 * rows))
    FigureCanvasAgg(fig)
    axs = fig.subplots(rows, cols, squeeze=False)
    for ax, e in zip(axs.ravel(), evs):
        ch = 0 if e["cause"] == "pitch" else 2
        n0 = e["n0"]
        a, b = max(0, n0 - int(0.6 * fs)), min(len(rate), n0 + int(2.0 * fs))
        tt = (np.arange(a, b) - 1) / fs - e["t"]          # frame i holds the motion between frame i-1 and i
        ax.plot(tt, rate[a:b, ch] * fs, ".-", color="#1f5fa8" if ch == 0 else "#c0652a", lw=0.8, ms=3, label="measured from the picture")
        fit = template_rate(bank, e, fs)
        ft = (np.arange(n0, n0 + len(fit)) - 1) / fs - e["t"]
        ax.plot(ft, fit, color="#2ca02c", lw=1.6, alpha=0.9, label="fitted jolt shape")
        ax.axvline(0, color="#e08a00" if e.get("tier") == "low" else "#d62728", lw=1.2)
        ax.set_xlim(-0.6, 2.0)
        ax.set_title(f"t={e['t']:.2f} s  {e['cause']} {e['pp']:.1f}\u00b0  {e['first_move']}"
                     + ("   [low confidence]" if e.get("tier") == "low" else ""), fontsize=9,
                     color="#b36b00" if e.get("tier") == "low" else "black")
        ax.grid(alpha=0.25)
        ax.set_xlabel("seconds from the estimated start (red line)", fontsize=8)
        ax.set_ylabel("deg/s", fontsize=8)
    axs.ravel()[0].legend(fontsize=7, loc="upper right")
    for ax in axs.ravel()[len(evs):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def write_annotated(video, out, events, fast, fs, stride, fps, fov, cancel=None, uneven=False):
    cap = cv2.VideoCapture(video)
    t_first = None
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = 0
    span = 6.0
    ymax = max(3.0, float(max(np.abs(fast["pitch"]).max(), np.abs(fast["roll"]).max())) * 0.9)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if cancel is not None and n % 30 == 0 and cancel():
            vw.release()
            cap.release()
            raise Cancelled()
        t = n / fps
        j = min(len(fast["pitch"]) - 1, int(n / stride))
        if uneven:                                                           # uneven frame spacing: use the video's own time stamps
            tc = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            t_first = tc if t_first is None else t_first
            t = tc - t_first
            j = min(len(fast["pitch"]) - 1, max(0, int(round(t * fs))))
        live = [e for e in events if e["t"] <= t <= e["t"] + 1.4]
        if live:
            e = live[-1]
            low = e.get("tier") == "low"
            ccol = (0, 150, 255) if low else (0, 0, 255)                      # BGR: orange / red
            cv2.rectangle(fr, (0, 0), (W - 1, H - 1), ccol, max(3, W // 200))
            msg = (f"POSSIBLE JOLT {e['pp']:.1f} deg (low confidence)" if low else f"JOLT {e['pp']:.1f} deg") \
                + f" - {e['cause']}, {e['first_move']}"
            sc_, th_ = max(0.5, W / 1400), max(1, int(round(W / 640)))
            (tw_, thh_), base_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, sc_, th_)
            x_, y_ = int(0.02 * W), int(0.07 * H) + thh_
            box = fr.copy()                                                  # dark box so the text reads on bright sky too
            cv2.rectangle(box, (x_ - 8, y_ - thh_ - 8), (x_ + tw_ + 8, y_ + base_ + 8), (0, 0, 0), -1)
            fr = cv2.addWeighted(box, 0.65, fr, 0.35, 0)
            cv2.rectangle(fr, (x_ - 8, y_ - thh_ - 8), (x_ - 3, y_ + base_ + 8), ccol, -1)
            cv2.putText(fr, msg, (x_ + 4, y_), cv2.FONT_HERSHEY_SIMPLEX, sc_, (255, 255, 255), th_, cv2.LINE_AA)
        cv2.putText(fr, f"{t:6.2f} s", (int(0.02 * W), H - int(0.30 * H) - 8), cv2.FONT_HERSHEY_SIMPLEX, W / 1600, (255, 255, 255), 2)
        # scrolling strip of the fast pitch / roll angle at the bottom, event starts marked
        sh = int(0.2 * H)
        y0 = H - sh
        strip = fr[y0:H].copy()
        cv2.rectangle(fr, (0, y0), (W, H), (0, 0, 0), -1)
        fr[y0:H] = cv2.addWeighted(strip, 0.25, fr[y0:H], 0.75, 0)
        a, b = max(0, j - int(span * fs * 0.7)), min(len(fast["pitch"]), j + int(span * fs * 0.3))
        for series, col in ((fast["roll"], (60, 140, 230)), (fast["pitch"], (255, 170, 60))):
            xs = ((np.arange(a, b) - (j - span * fs * 0.7)) / (span * fs) * W).astype(int)
            ys = (y0 + sh / 2 - series[a:b] / ymax * sh / 2).astype(int)
            cv2.polylines(fr, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, col, 2)
        for e in events:
            x = int((e["t"] * fs - (j - span * fs * 0.7)) / (span * fs) * W)
            if 0 <= x < W:
                cv2.line(fr, (x, y0), (x, H), (0, 150, 255) if e.get("tier") == "low" else (0, 0, 255), 2)
        cv2.line(fr, (int(W * 0.7), y0), (int(W * 0.7), H), (255, 255, 255), 1)
        fs_ = W / 1900
        cv2.putText(fr, "pitch", (6, y0 + int(26 * fs_ * 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs_ * 2, (255, 170, 60), 2)
        cv2.putText(fr, "roll", (int(110 * fs_ * 2), y0 + int(26 * fs_ * 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs_ * 2, (60, 140, 230), 2)
        cv2.putText(fr, "red line = jolt starts" + ("   orange = low confidence" if any(e.get("tier") == "low" for e in events) else ""),
                    (int(190 * fs_ * 2), y0 + int(26 * fs_ * 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs_ * 2, (80, 80, 255), 2)
        vw.write(fr)
        n += 1
    vw.release()
    cap.release()


def video_id(video):
    """Identity of a video file (path, size, modification time): a saved rotation file is only reused for the SAME file."""
    st = os.stat(video)
    return f"{os.path.abspath(video)}|{st.st_size}|{st.st_mtime_ns}"


def run(video, out=None, fov=100.0, make_video=False, fresh=False, max_seconds=None, min_size=None, sigma=None,
        log=print, cancel=None, include_low=False):
    """The whole job for one video. Returns a dict (events, rejected, warnings, figures, output folder, ...).
    Used by the command line and by the GUI.  `cancel` is an optional function returning True to stop."""
    name = os.path.splitext(os.path.basename(video))[0]
    out = out or os.path.join(os.path.dirname(os.path.abspath(video)), name + "_jolts")
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "camera_rotation.npz")
    vid = video_id(video)
    d, warn = None, []
    if os.path.exists(cache) and not fresh:
        try:
            c = np.load(cache, allow_pickle=True)
            if (abs(float(c["fov"]) - fov) < 1e-6 and float(c["max_seconds"]) == float(max_seconds or 0)
                    and str(c["video_id"]) == vid):
                d = {k: c[k] for k in c.files}
                warn = [str(x) for x in c["warn"]]
                log(f"using the saved camera rotation in {cache}")
        except Exception:
            d = None
    if d is None:
        log("measuring the camera rotation of every frame from the picture ...")
        d, warn = extract_rates(video, fov, max_seconds, log=log, cancel=cancel)
        np.savez(cache, **d, warn=np.array(warn, dtype=object), max_seconds=float(max_seconds or 0), video_id=vid)
    fs = float(d["fps"])
    stride = int(d["stride"])
    opt = Opts()
    opt.low_tier = bool(include_low)
    if min_size:
        opt.min_pp = float(min_size)
    if sigma:
        opt.z_pitch = float(sigma)
    bank = make_bank(fs)
    d["rate"], d["parts"], n_dup = fill_stalls(d["rate"], d["parts"], d["se"], fs)
    if n_dup:
        pct = 100.0 * n_dup / max(len(d["rate"]), 1)
        log(f"  {n_dup} repeated (frozen) camera frames found and corrected ({pct:.1f}% of the frames)")
        if pct > 8:
            warn.append(f"the camera repeats {pct:.0f}% of its frames: jolt start times may be off by a fraction of a second")
    ev, rej, diag = detect(d["rate"], d["parts"], d["se"], fs, opt, bank)
    grade(ev)
    rej = [r for r in rej if r["pp"] >= 0.7]                    # ignore noise-sized crumbs in the rejected list
    write_events(os.path.join(out, "jolts.csv"), ev, rej)
    fo = fig_overview(name, d["rate"], fs, ev, rej, diag["fast"], warn)
    fo.savefig(os.path.join(out, "overview.png"), dpi=110)
    fc = fig_closeups(d["rate"], fs, ev, bank)
    if fc is not None:
        fc.savefig(os.path.join(out, "closeups.png"), dpi=100)
    files = ["jolts.csv", "jolts_rejected.csv", "overview.png"] + (["closeups.png"] if fc is not None else [])
    if make_video:
        log("writing the annotated video ...")
        write_annotated(video, os.path.join(out, "annotated.mp4"), ev, diag["fast"], fs, stride, fs * stride, fov, cancel=cancel,
                        uneven=bool(np.size(d.get("tframe", [])) > 0))
        files.append("annotated.mp4")
    n_low = sum(1 for e in ev if e.get("tier") == "low")
    log(f"\n{name}: {len(ev) - n_low} jolts" + (f" + {n_low} low confidence" if n_low else "")
        + (f" (+{len(rej)} candidates rejected, see jolts_rejected.csv)" if rej else ""))
    for e in ev:
        extra = f" (+ {e['pp_other']:.1f} deg {e['other_cause']})" if e["other_cause"] else ""
        log(f"  starts {e['t']:7.2f} s  peak {e['t_peak']:7.2f} s  {e['cause']:5s} {e['pp']:.1f} deg{extra}  {e['first_move']}  [{e['confidence']}]")
    for w_ in warn:
        log("WARNING: " + w_)
    log(f"files in {out}: " + ", ".join(files))
    return dict(name=name, out=out, events=ev, rejected=rej, warnings=warn, fs=fs, files=files,
                fig_overview=fo, fig_closeups=fc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", help="output folder (default: <video name>_jolts next to the video)")
    ap.add_argument("--fov", type=float, default=100.0,
                    help="horizontal field of view of the camera in degrees (default 100; VIOFO A229 Pro = 112). "
                         "Angles scale with it; timing does not.")
    ap.add_argument("--video", dest="make_video", action="store_true", help="also write an annotated video")
    ap.add_argument("--fresh", action="store_true", help="ignore the cached rotation file and measure again")
    ap.add_argument("--max-seconds", type=float, help="only use the first N seconds")
    ap.add_argument("--min-size", type=float, help="smallest pitch jolt to report, degrees (default 1.0)")
    ap.add_argument("--sigma", type=float, help="smallest significance, in sigma of this video (default 6)")
    ap.add_argument("--low", action="store_true",
                    help="also report borderline bumps of about 1-1.5 degrees, marked 'low' (off by default)")
    a = ap.parse_args()
    run(a.video, a.out, a.fov, a.make_video, a.fresh, a.max_seconds, a.min_size, a.sigma, include_low=a.low)


if __name__ == "__main__":
    main()