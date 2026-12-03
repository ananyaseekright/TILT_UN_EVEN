#!/usr/bin/env python3
"""GUI for building and verifying a tilt dataset.

Main window : choose a folder of videos + an output folder, build the dataset (clips + events.csv).
Verify window: separate from processing - open any dataset folder at any time, play each candidate clip
               and pick its label from the list on the left. Re-open it later to re-verify.

    python3 dataset_gui.py                 # main window
    python3 dataset_gui.py --verify DIR    # straight to the verify window for dataset DIR
"""
import argparse
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

import build_dataset as bd
import tilt_pipeline as tp

# (button text, label, label_cause) - the left-hand list of the verify window
LABELS = [
    ("Tilt - roll", "tilt", "roll"),
    ("Tilt - pitch", "tilt", "pitch"),
    ("Tilt - roll + pitch", "tilt", "both"),
    ("False positive (no tilt)", "reject", ""),
    ("Unsure", "unsure", ""),
    ("Negative (quiet road)", "negative", ""),
]


def label_text(row):
    for text, lab, cause in LABELS:
        if row["label"] == lab and (row["label_cause"] or "") == cause:
            return text
    return row["label"] or "pending"


class QueueWriter:
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(("log", s))

    def flush(self):
        pass


# --------------------------------------------------------------------------- #
# Verify window
# --------------------------------------------------------------------------- #


class VerifyWindow(tk.Toplevel):
    FILTERS = ["pending", "all", "tilt", "reject", "unsure", "negative"]

    def __init__(self, master, dataset):
        super().__init__(master)
        self.ds = dataset
        self.path = os.path.join(dataset, "events.csv")
        self.rows = bd.read_events(self.path)
        meta = os.path.join(dataset, "meta.json")
        self.pre = json.load(open(meta))["pre"] if os.path.exists(meta) else 2.0
        self.title(f"Verify dataset - {dataset}")
        self.geometry("1180x760")
        self.view = []          # indices into self.rows for the current filter
        self.cur = None         # index into self.rows
        self.frames, self.cache, self.fi, self.job = [], {}, 0, None
        self.fps, self.speed = 30.0, tk.DoubleVar(value=1.0)
        self.sig = {}
        self._build()
        self.apply_filter()
        self.protocol("WM_DELETE_WINDOW", self.close)

    # ---- layout ---------------------------------------------------------- #
    def _build(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Label this clip", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        self.lab_btns = []
        for n, (text, _, _) in enumerate(LABELS, 1):
            b = tk.Button(left, text=f"{n}  {text}", anchor="w", width=26, pady=6,
                          command=lambda i=n - 1: self.assign(i))
            b.pack(fill="x", pady=2)
            self.lab_btns.append(b)
            self.bind(str(n), lambda e, i=n - 1: self.assign(i))
        self.cur_label = ttk.Label(left, text="", foreground="#555")
        self.cur_label.pack(anchor="w", pady=(6, 10))

        ttk.Label(left, text="Show candidates").pack(anchor="w")
        self.flt = ttk.Combobox(left, values=self.FILTERS, state="readonly", width=12, takefocus=0)
        self.flt.set("pending")
        self.flt.pack(anchor="w", pady=2)
        self.flt.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())
        self.count = ttk.Label(left, text="")
        self.count.pack(anchor="w")

        cols = ("id", "video", "t", "label")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=14, selectmode="browse")
        for c, w in zip(cols, (40, 120, 55, 130)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="w")
        sb = ttk.Scrollbar(left, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True, pady=6)
        sb.pack(side="left", fill="y", pady=6)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        right = ttk.Frame(self, padding=8)
        right.pack(side="left", fill="both", expand=True)
        self.info = ttk.Label(right, font=("TkDefaultFont", 10, "bold"))
        self.info.pack(anchor="w")
        self.video = tk.Label(right, bg="black")
        self.video.pack(pady=4)
        self.plot = tk.Canvas(right, height=150, bg="white", highlightthickness=0)
        self.plot.pack(fill="x")
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=6)
        ttk.Button(bar, text="< Prev", command=lambda: self.step(-1)).pack(side="left", padx=2)
        ttk.Button(bar, text="Next >", command=lambda: self.step(1)).pack(side="left", padx=2)
        ttk.Button(bar, text="Replay", command=self.replay).pack(side="left", padx=2)
        ttk.Label(bar, text="  speed").pack(side="left")
        for v in (0.25, 0.5, 1.0):
            ttk.Radiobutton(bar, text=f"{v}x", value=v, variable=self.speed).pack(side="left")
        ttk.Label(right, text="Keys: 1-6 label (then auto-next)   Left/Right prev/next   Space replay",
                  foreground="#777").pack(anchor="w")
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Right>", lambda e: self.step(1))
        self.bind("<space>", lambda e: self.replay())

    # ---- list / filter ---------------------------------------------------- #
    def apply_filter(self, keep=None):
        f = self.flt.get()
        self.view = [i for i, r in enumerate(self.rows)
                     if f == "all" or (f == "pending" and not r["label"]) or r["label"] == f]
        self.tree.delete(*self.tree.get_children())
        for i in self.view:
            r = self.rows[i]
            self.tree.insert("", "end", iid=str(i), values=(r["id"], r["video"][:16], r["t"], label_text(r)))
        self.update_count()
        target = keep if keep in self.view else (self.view[0] if self.view else None)
        self.show(target)

    def update_count(self):
        done = sum(1 for r in self.rows if r["label"])
        self.count.config(text=f"{len(self.view)} shown - {done}/{len(self.rows)} labelled")

    def on_select(self, _):
        sel = self.tree.selection()
        if sel and int(sel[0]) != self.cur:
            self.show(int(sel[0]))

    def step(self, d):
        if self.cur is None or self.cur not in self.view:
            return
        j = self.view.index(self.cur) + d
        if 0 <= j < len(self.view):
            self.show(self.view[j])

    # ---- labelling -------------------------------------------------------- #
    def assign(self, k):
        if self.cur is None:
            return
        _, lab, cause = LABELS[k]
        r = self.rows[self.cur]
        r["label"], r["label_cause"] = lab, cause
        bd.write_events(self.path, self.rows)
        self.tree.set(str(self.cur), "label", label_text(r))
        self.update_count()
        self.step(1)
        self.show_label()

    def show_label(self):
        r = self.rows[self.cur] if self.cur is not None else None
        txt = label_text(r) if r else ""
        self.cur_label.config(text=f"Current label: {txt if r and r['label'] else 'none yet'}")
        for n, b in enumerate(self.lab_btns):
            on = bool(r) and r["label"] == LABELS[n][1] and (r["label_cause"] or "") == LABELS[n][2]
            b.config(relief="sunken" if on else "raised", bg="#cfe8cf" if on else self.cget("bg"))

    # ---- playback --------------------------------------------------------- #
    def show(self, idx):
        if self.job:
            self.after_cancel(self.job)
            self.job = None
        self.cur = idx
        self.frames, self.cache = [], {}
        if idx is None:
            self.info.config(text="Nothing to show for this filter.")
            self.video.config(image="")
            self.plot.delete("all")
            self.show_label()
            return
        r = self.rows[idx]
        if str(idx) in self.tree.get_children():
            self.tree.selection_set(str(idx))
            self.tree.see(str(idx))
        self.info.config(text=f"#{r['id']}  {r['video']}  t={r['t']}s   z={r['score']}   detector says: "
                              f"{r['cause'] or '-'}   roll={r['roll_deg']}  pitch={r['pitch_deg']}   "
                              f"tracked={r['ok_frac']}   [{r['source']}]")
        cap = cv2.VideoCapture(os.path.join(self.ds, r["clip"]))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            self.frames.append(fr)
        cap.release()
        self.fi = 0
        self.show_label()
        self.draw_plot(r)
        self.tick()

    def replay(self):
        if self.cur is not None:
            self.show(self.cur)

    def event_frame(self):
        r = self.rows[self.cur]
        start = max(0.0, float(r["t"]) - self.pre)
        return int(round((float(r["t"]) - start) * self.fps)), start

    def tick(self):
        if not self.frames or self.cur is None:
            return
        n = len(self.frames)
        i = self.fi % n
        if i not in self.cache:
            img = self.frames[i].copy()
            ev, _ = self.event_frame()
            if abs(i - ev) < 3:   # red border around the event moment
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 6)
            self.cache[i] = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1].tobytes()))
        self.video.config(image=self.cache[i])
        self.move_playhead(i)
        self.fi += 1
        self.job = self.after(int(1000 / self.fps / self.speed.get()), self.tick)

    def signals(self, video):
        if video not in self.sig:
            p = os.path.join(self.ds, "signals", os.path.splitext(video)[0] + ".csv")
            self.sig[video] = np.loadtxt(p, delimiter=",", skiprows=1)
        return self.sig[video]

    def draw_plot(self, r):
        c = self.plot
        c.update_idletasks()
        self.pw, self.ph = max(c.winfo_width(), 600), 150
        c.delete("all")
        S = self.signals(r["video"])
        t = float(r["t"])
        self.t0 = t - 6
        m = (S[:, 0] > t - 6) & (S[:, 0] < t + 6)
        if not m.any():
            return
        for col, color, name, x in ((3, "#d62728", "roll", 6), (4, "#1f77b4", "pitch", 140)):
            y = S[m, col]
            lim = max(np.abs(y).max(), 1e-3)
            pts = []
            for a, b in zip(S[m, 0], y):
                pts += [(a - self.t0) / 12 * self.pw, self.ph / 2 - b / lim * (self.ph / 2 - 8)]
            c.create_line(*pts, fill=color)
            c.create_text(x, 8, anchor="w", fill=color, text=f"fast {name} (+-{lim:.2f} deg)")
        c.create_line(0, self.ph / 2, self.pw, self.ph / 2, fill="#ddd")
        c.create_line(6 / 12 * self.pw, 0, 6 / 12 * self.pw, self.ph, fill="#888", dash=(3, 3))
        self.head = c.create_line(0, 0, 0, self.ph, fill="black", width=2)

    def move_playhead(self, i):
        if not hasattr(self, "head"):
            return
        _, start = self.event_frame()
        x = (start + i / self.fps - self.t0) / 12 * self.pw
        self.plot.coords(self.head, x, 0, x, self.ph)

    def close(self):
        if self.job:
            self.after_cancel(self.job)
        self.destroy()


# --------------------------------------------------------------------------- #
# Main window: build the dataset
# --------------------------------------------------------------------------- #


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tilt dataset builder")
        self.geometry("820x640")
        self.q, self.v, self.worker = queue.Queue(), {}, None
        self._build()
        self.after(100, self._poll)

    def _row(self, parent, text, name, default, browse=False, width=10):
        r = ttk.Frame(parent)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text=text, width=22, anchor="w").pack(side="left")
        self.v[name] = tk.StringVar(value=default)
        ttk.Entry(r, textvariable=self.v[name], width=44 if browse else width).pack(side="left", fill="x",
                                                                                 expand=browse)
        if browse:
            ttk.Button(r, text="Browse...", command=lambda: self._browse(name)).pack(side="left", padx=4)

    def _browse(self, name):
        p = filedialog.askdirectory()
        if p:
            self.v[name].set(p)

    def _build(self):
        pad = ttk.Frame(self, padding=10)
        pad.pack(fill="both", expand=True)
        box = ttk.LabelFrame(pad, text="1. Build the dataset", padding=8)
        box.pack(fill="x")
        here = os.path.dirname(os.path.abspath(__file__))
        self._row(box, "Folder of videos", "videos", os.path.join(here, "In"), browse=True)
        self._row(box, "Output (dataset) folder", "dataset", os.path.join(here, "dataset"), browse=True)

        o = ttk.LabelFrame(pad, text="Detection options", padding=8)
        o.pack(fill="x", pady=8)
        r1 = ttk.Frame(o)
        r1.pack(fill="x")
        ttk.Label(r1, text="Baseline filter", width=22).pack(side="left")
        self.v["filter"] = tk.StringVar(value="lowpass")
        for t, val in (("Low-pass", "lowpass"), ("Kalman", "kalman")):
            ttk.Radiobutton(r1, text=t, value=val, variable=self.v["filter"]).pack(side="left", padx=4)
        self._row(o, "z-threshold k", "k", "4.0")
        self._row(o, "k roll (blank = k)", "k_roll", "")
        self._row(o, "k pitch (blank = k)", "k_pitch", "")
        self._row(o, "Low-pass cutoff (Hz)", "cutoff", "0.5")
        self._row(o, "Camera FOV (deg)", "fov", "100")
        self._row(o, "Seconds before / after", "pre", "2.0")
        self._row(o, "", "post", "2.0")
        self._row(o, "Quiet clips per video", "negatives", "20")
        self._row(o, "Only first N seconds", "max_seconds", "")
        self.v["redo"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(o, text="Recompute poses even if cached", variable=self.v["redo"]).pack(anchor="w")

        b = ttk.Frame(pad)
        b.pack(fill="x")
        self.run_btn = ttk.Button(b, text="Build dataset", command=self.start)
        self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(b, text="Cancel", command=self.cancel, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.bar = ttk.Progressbar(b, mode="indeterminate", length=160)
        self.bar.pack(side="left", padx=8)
        self.status = ttk.Label(b, text="Idle")
        self.status.pack(side="left")

        self.log = tk.Text(pad, height=9, bg="#111", fg="#ddd")
        self.log.pack(fill="both", expand=True, pady=6)

        v = ttk.LabelFrame(pad, text="2. Verify the dataset (independent of processing; reopen any time)",
                           padding=8)
        v.pack(fill="x")
        self.ver_btn = ttk.Button(v, text="Verify dataset (output folder)", command=self.verify)
        self.ver_btn.pack(side="left")
        ttk.Button(v, text="Open another dataset...", command=lambda: self.verify(ask=True)).pack(side="left",
                                                                                                 padx=6)
        ttk.Button(v, text="Open folder", command=self.open_folder).pack(side="left")

    # ---- actions ---------------------------------------------------------- #
    def _args(self):
        g = lambda n: self.v[n].get().strip()

        def num(n, cast=float, blank=False):
            if not g(n) and blank:
                return None
            try:
                return cast(g(n))
            except ValueError:
                raise ValueError(f"'{n}' must be a number")

        if not os.path.isdir(g("videos")):
            raise ValueError("Folder of videos does not exist")
        if not g("dataset"):
            raise ValueError("Choose an output folder")
        a = argparse.Namespace(
            videos=g("videos"), dataset=g("dataset"), filter=g("filter"), k=num("k"),
            k_roll=num("k_roll", blank=True), k_pitch=num("k_pitch", blank=True), min_gap=0.5,
            cutoff=num("cutoff"), fov=num("fov"), width=640, mask_top=0.30, mask_bottom=0.20, min_inliers=40,
            max_seconds=num("max_seconds", blank=True), pre=num("pre"), post=num("post"), clip_width=640,
            negatives=num("negatives", int), seed=0, redo_poses=self.v["redo"].get())
        return a

    def start(self):
        try:
            args = self._args()
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return
        self.log.delete("1.0", "end")
        tp.CANCEL.clear()
        self.run_btn.config(state="disabled")
        self.ver_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.config(text="Building...")
        self.bar.start(12)
        self.worker = threading.Thread(target=self._work, args=(args,), daemon=True)
        self.worker.start()

    def cancel(self):
        tp.CANCEL.set()
        self.status.config(text="Cancelling...")

    def _work(self, args):
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QueueWriter(self.q)
        try:
            self.q.put(("done", bd.build(args)))
        except tp.Cancelled:
            self.q.put(("cancel", None))
        except Exception as e:
            import traceback
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("error", str(e)))
        finally:
            sys.stdout, sys.stderr = old

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", data)
                    self.log.see("end")
                elif kind == "done":
                    self._finish(f"Done - {data} candidates")
                    if messagebox.askyesno("Dataset ready", f"{data} candidate clips were written.\n"
                                                              "Open the verification window now?"):
                        self.verify()
                elif kind == "cancel":
                    self._finish("Cancelled")
                elif kind == "error":
                    self._finish("Failed")
                    messagebox.showerror("Error", data)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self, text):
        self.bar.stop()
        self.run_btn.config(state="normal")
        self.ver_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status.config(text=text)

    def verify(self, ask=False):
        d = self.v["dataset"].get().strip()
        if ask:
            d = filedialog.askdirectory(title="Choose a dataset folder (contains events.csv)", initialdir=d or None)
            if not d:
                return
        if not os.path.exists(os.path.join(d, "events.csv")):
            messagebox.showerror("No dataset", f"{d}/events.csv not found. Build the dataset first.")
            return
        VerifyWindow(self, d)

    def open_folder(self):
        d = self.v["dataset"].get().strip()
        if os.path.isdir(d):
            subprocess.Popen(["xdg-open", d])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", metavar="DIR", help="open only the verify window for this dataset folder")
    a = ap.parse_args()
    app = App()
    if a.verify:
        app.withdraw()
        w = VerifyWindow(app, a.verify)
        w.protocol("WM_DELETE_WINDOW", app.destroy)
    app.mainloop()


if __name__ == "__main__":
    main()
