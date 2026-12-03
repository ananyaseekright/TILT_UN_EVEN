#!/usr/bin/env python3
"""Run the trained tilt TCN on a video and watch it work live.

The video is processed frame by frame: optical-flow features -> sliding window through the TCN ->
per-frame tilt probability -> peaks = tilt events. The model needs ~1 s of frames after a moment before
it decides about it (its receptive field is +-30 frames), so the probability curve trails the picture by 1 s.

    python3 infer.py                                    # GUI
    python3 infer.py --video V.mp4 --no-gui             # headless, writes <out>/<video>_model_events.csv
"""
import argparse
import csv
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import torch
from scipy.signal import find_peaks

import train_tcn as T

WIN = 90          # frames fed to the TCN each time
RIGHT = 31        # a frame is final once this many frames after it have been seen (receptive field is 30)
HERE = os.path.dirname(os.path.abspath(__file__))


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = T.TCN(ck["cin"]).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck["mu"], ck["sd"]


def small_gray(frame):
    # same two-step downscale the training clips went through (video -> 640 wide clip -> 160x90 flow image)
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.resize(frame, (T.FLOW_W, T.FLOW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), frame


class Engine:
    """Streams a video through the model. `on_step(state)` is called as frames are processed."""

    def __init__(self, model_path, thr=0.5, min_gap=0.5, stride=3, max_seconds=None, realtime=False):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.mu, self.sd = load_model(model_path, self.dev)
        self.thr, self.min_gap, self.stride = thr, min_gap, stride
        self.max_seconds, self.realtime = max_seconds, realtime
        self.stop = threading.Event()

    @torch.no_grad()
    def _run_window(self, feats):
        x = (np.asarray(feats[-WIN:], np.float32) - self.mu) / self.sd
        return torch.sigmoid(self.model(torch.tensor(x[None], dtype=torch.float32, device=self.dev)))[0].cpu().numpy()

    def run(self, video, on_step=None):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.max_seconds:
            total = min(total, int(self.max_seconds * fps))
        dist = max(1, int(self.min_gap * fps))
        feats, prob, prev = [], [], None        # prob[i] is final for frames < len(prob)
        committed = []                          # frame indices of events already announced
        t0 = time.time()
        n = 0
        while n < total and not self.stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            g, shown = small_gray(frame)
            grid = T.flow_grid(prev, g) if prev is not None else np.zeros((T.GR, T.GC, 2), np.float32)
            feats.append(T.expand(grid[None])[0])
            prev = g
            n += 1
            if n >= RIGHT + 30 and n % self.stride == 0:
                p = self._run_window(feats)
                start = n - len(p)                       # absolute frame index of p[0]
                final_to = n - RIGHT                     # frames < final_to now have full right context
                for i in range(max(len(prob), start), final_to):
                    prob.append(float(p[i - start]))
                new = self._peaks(prob, final_to, dist, committed)
            else:
                new = []
            if self.realtime:
                lag = n / fps - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            if on_step:
                on_step(dict(i=n, total=total, fps=fps, frame=shown, prob=prob, new=new, committed=committed,
                             speed=n / max(1e-6, time.time() - t0)))
        cap.release()
        # flush the last frames: the window's right edge is zero-padded
        if feats and len(feats) >= 30 and not self.stop.is_set():
            p = self._run_window(feats)
            start = len(feats) - len(p)
            for i in range(max(len(prob), start), len(feats)):
                prob.append(float(p[i - start]))
        prob = np.array(prob)
        idx = find_peaks(prob, height=self.thr, distance=dist)[0] if len(prob) else np.array([], int)
        return dict(fps=fps, prob=prob, events=[(i / fps, float(prob[i])) for i in idx], frames=n,
                    stopped=self.stop.is_set())

    def _peaks(self, prob, frontier, dist, committed):
        """Announce peaks that can no longer be displaced by a higher neighbour inside `dist` frames."""
        if len(prob) < 3:
            return []
        lo = max(0, (committed[-1] if committed else 0) - dist)
        seg = np.asarray(prob[lo:])
        idx = find_peaks(seg, height=self.thr, distance=dist)[0] + lo
        new = []
        for i in idx:
            if i <= frontier - dist - 1 and all(abs(i - c) >= dist for c in committed):
                committed.append(int(i))
                new.append(int(i))
        return new


def save_events(path, events):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "model_prob"])
        for t, p in events:
            w.writerow([f"{t:.3f}", f"{p:.3f}"])


def compare_with_labels(events_csv, video, events, tmax, tol=0.5):
    """Count how the model's events line up with the labels you made (these clips were used for training)."""
    if not os.path.exists(events_csv):
        return None
    rows = [r for r in csv.DictReader(open(events_csv, newline="")) if r["video"] == os.path.basename(video)]
    mt = [t for t, _ in events]
    out = {}
    for lab in ("tilt", "reject"):
        ts = [float(r["t"]) for r in rows if r["label"] == lab and r["source"] == "auto" and float(r["t"]) <= tmax]
        out[lab] = (sum(any(abs(t - m) <= tol for m in mt) for t in ts), len(ts))
    return out


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #


def gui():
    import base64
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Tilt model - live inference")
    root.geometry("1180x760")
    v = {k: tk.StringVar(value=d) for k, d in dict(
        video="", model=os.path.join(HERE, "Dataset", "model_tcn.pt"),
        labels=os.path.join(HERE, "Dataset", "events.csv"), out=os.path.join(HERE, "model_out"),
        thr="0.5", gap="0.5", stride="3", seconds="").items()}
    realtime = tk.BooleanVar(value=False)
    q = queue.Queue(maxsize=2)
    state = dict(engine=None, worker=None, frame_img=None, labels=[], t_events=[])

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")

    def row(text, key, kind=None, w=46):
        r = ttk.Frame(top)
        r.pack(fill="x", pady=1)
        ttk.Label(r, text=text, width=16).pack(side="left")
        ttk.Entry(r, textvariable=v[key], width=w).pack(side="left", fill="x", expand=bool(kind))
        if kind:
            ttk.Button(r, text="...", width=3, command=lambda: browse(key, kind)).pack(side="left", padx=2)
        return r

    def browse(key, kind):
        p = filedialog.askdirectory() if kind == "dir" else filedialog.askopenfilename()
        if p:
            v[key].set(p)

    row("Video", "video", "file")
    row("Model (.pt)", "model", "file")
    row("Labels (optional)", "labels", "file")
    row("Output folder", "out", "dir")
    r = ttk.Frame(top)
    r.pack(fill="x", pady=2)
    for text, key in (("threshold", "thr"), ("min gap s", "gap"), ("model every N frames", "stride"),
                      ("first N seconds", "seconds")):
        ttk.Label(r, text=text).pack(side="left", padx=(0, 3))
        ttk.Entry(r, textvariable=v[key], width=6).pack(side="left", padx=(0, 10))
    ttk.Checkbutton(r, text="limit to video speed", variable=realtime).pack(side="left")

    ctl = ttk.Frame(root, padding=(8, 0))
    ctl.pack(fill="x")
    start_btn = ttk.Button(ctl, text="Start")
    start_btn.pack(side="left")
    stop_btn = ttk.Button(ctl, text="Stop", state="disabled")
    stop_btn.pack(side="left", padx=4)
    status = ttk.Label(ctl, text="Idle")
    status.pack(side="left", padx=10)

    body = ttk.Frame(root, padding=8)
    body.pack(fill="both", expand=True)
    left = ttk.Frame(body)
    left.pack(side="left", fill="both", expand=True)
    video_lbl = tk.Label(left, bg="black")
    video_lbl.pack()
    plot = tk.Canvas(left, height=170, bg="white", highlightthickness=0)
    plot.pack(fill="x", pady=6)
    right = ttk.Frame(body)
    right.pack(side="left", fill="y", padx=(8, 0))
    ttk.Label(right, text="Detected tilt events", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    box = tk.Listbox(right, width=26, height=22)
    box.pack(fill="y", expand=True)
    summary = ttk.Label(right, wraplength=220, justify="left")
    summary.pack(anchor="w", pady=6)

    SPAN = 20.0   # seconds of probability curve on screen

    def draw(st):
        plot.delete("all")
        W = max(plot.winfo_width(), 600)
        H = 170
        fps = st["fps"]
        now = len(st["prob"]) / fps
        lo = max(0.0, now - SPAN)
        X = lambda t: (t - lo) / SPAN * W
        Y = lambda p: H - 14 - p * (H - 28)
        thr = float(v["thr"].get() or 0.5)
        plot.create_line(0, Y(thr), W, Y(thr), fill="#e8a", dash=(4, 3))
        for t, lab in state["labels"]:         # your labels, for reference
            if lo <= t <= now + SPAN:
                plot.create_line(X(t), H - 12, X(t), H, fill="#2a2" if lab == "tilt" else "#c33", width=3)
        pr = st["prob"]
        i0 = int(lo * fps)
        pts = []
        for k in range(i0, len(pr), 2):
            pts += [X(k / fps), Y(pr[k])]
        if len(pts) >= 4:
            plot.create_line(*pts, fill="#1f77b4", width=2)
        for c in st["committed"]:
            if lo <= c / fps <= now:
                plot.create_oval(X(c / fps) - 5, Y(pr[c]) - 5, X(c / fps) + 5, Y(pr[c]) + 5, fill="#d62728", outline="")
        plot.create_text(6, 8, anchor="w", text="tilt probability (trails the picture by ~1 s)   "
                         "green/red ticks = your tilt/false-positive labels", fill="#555")

    def poll():
        try:
            while True:
                kind, st = q.get_nowait()
                if kind == "step":
                    state["frame_img"] = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", st["frame"])[1].tobytes()))
                    video_lbl.config(image=state["frame_img"])
                    status.config(text=f"frame {st['i']}/{st['total']}  t={st['i'] / st['fps']:.1f}s  "
                                       f"{st['speed']:.0f} fps  events={len(st['committed'])}")
                    for i in st["new"]:
                        box.insert("end", f"t = {i / st['fps']:7.2f} s   p = {st['prob'][i]:.2f}")
                        box.see("end")
                    draw(st)
                elif kind == "done":
                    finish(st)
        except queue.Empty:
            pass
        root.after(30, poll)

    def finish(res):
        start_btn.config(state="normal")
        stop_btn.config(state="disabled")
        box.delete(0, "end")
        for t, p in res["events"]:
            box.insert("end", f"t = {t:7.2f} s   p = {p:.2f}")
        os.makedirs(v["out"].get(), exist_ok=True)
        path = os.path.join(v["out"].get(), os.path.splitext(os.path.basename(v["video"].get()))[0] +
                            "_model_events.csv")
        save_events(path, res["events"])
        msg = f"{'Stopped' if res['stopped'] else 'Done'}: {len(res['events'])} events -> {path}"
        cmp_ = compare_with_labels(v["labels"].get(), v["video"].get(), res["events"], res["frames"] / res["fps"])
        if cmp_:
            msg += (f"\n\nvs your labels (training clips, so optimistic):\nlabelled tilts found: "
                    f"{cmp_['tilt'][0]}/{cmp_['tilt'][1]}\nlabelled false alarms also flagged: "
                    f"{cmp_['reject'][0]}/{cmp_['reject'][1]}")
        summary.config(text=msg)
        status.config(text="Done" if not res["stopped"] else "Stopped")

    def worker(engine, video):
        try:
            res = engine.run(video, lambda s: q.put(("step", s)) if q.empty() else None)
            q.put(("done", res))
        except Exception as e:
            import traceback
            traceback.print_exc()
            q.put(("done", dict(fps=30, prob=np.array([]), events=[], frames=0, stopped=True)))
            root.after(0, lambda: messagebox.showerror("Error", str(e)))

    def start():
        if not os.path.isfile(v["video"].get()):
            return messagebox.showerror("Missing", "Choose a video file")
        if not os.path.isfile(v["model"].get()):
            return messagebox.showerror("Missing", "Model file not found - run train_tcn.py first")
        try:
            sec = float(v["seconds"].get()) if v["seconds"].get().strip() else None
            eng = Engine(v["model"].get(), float(v["thr"].get()), float(v["gap"].get()), int(v["stride"].get()),
                         sec, realtime.get())
        except ValueError:
            return messagebox.showerror("Invalid", "threshold, min gap, stride and seconds must be numbers")
        state["labels"] = []
        if os.path.isfile(v["labels"].get()):
            state["labels"] = [(float(r["t"]), r["label"]) for r in csv.DictReader(open(v["labels"].get(), newline=""))
                               if r["video"] == os.path.basename(v["video"].get()) and r["label"] in ("tilt", "reject")]
        box.delete(0, "end")
        summary.config(text="")
        state["engine"] = eng
        start_btn.config(state="disabled")
        stop_btn.config(state="normal")
        state["worker"] = threading.Thread(target=worker, args=(eng, v["video"].get()), daemon=True)
        state["worker"].start()

    start_btn.config(command=start)
    stop_btn.config(command=lambda: state["engine"] and state["engine"].stop.set())
    root.after(30, poll)
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--model", default=os.path.join(HERE, "Dataset", "model_tcn.pt"))
    ap.add_argument("--labels", default=os.path.join(HERE, "Dataset", "events.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "model_out"))
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-gap", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()
    if not a.no_gui:
        return gui()
    if not a.video:
        sys.exit("--video is required with --no-gui")
    eng = Engine(a.model, a.thr, a.min_gap, a.stride, a.max_seconds)
    last = [0.0]

    def step(s):
        if time.time() - last[0] > 2:
            last[0] = time.time()
            print(f"  frame {s['i']}/{s['total']}  {s['speed']:.0f} fps  events so far {len(s['committed'])}",
                  file=sys.stderr)
    res = eng.run(a.video, step)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, os.path.splitext(os.path.basename(a.video))[0] + "_model_events.csv")
    save_events(path, res["events"])
    print(f"{len(res['events'])} tilt events -> {path}")
    for t, p in res["events"]:
        print(f"  t={t:8.2f}s  p={p:.2f}")
    c = compare_with_labels(a.labels, a.video, res["events"], res["frames"] / res["fps"])
    if c:
        print(f"vs your labels (training clips): tilts found {c['tilt'][0]}/{c['tilt'][1]}, "
              f"false alarms also flagged {c['reject'][0]}/{c['reject'][1]}")


if __name__ == "__main__":
    main()
