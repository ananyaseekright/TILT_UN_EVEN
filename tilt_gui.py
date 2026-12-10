#!/usr/bin/env python3
"""Tkinter GUI for the dashcam jolt detector.

Two methods, chosen at the top of the window:
  New - visual gyroscope + jolt-shape matching (jolt_gyro.py): reports when each jolt STARTED.
  Old - visual odometry + baseline removal + z-score peaks (tilt_pipeline.py): every pipeline option is exposed.
Keep tilt_gui.py, tilt_pipeline.py and jolt_gyro.py in the same folder."""
import argparse
import copy
import csv
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import tilt_pipeline as tp

try:
    import jolt_gyro as jg          # the new method; the GUI still works for the old one without it
except ImportError:
    jg = None

HERE = os.path.dirname(os.path.abspath(__file__))


class QueueWriter:
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(("log", s))

    def flush(self):
        pass


VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".mts", ".MP4", ".AVI", ".MOV", ".MKV", ".MTS")


class PrefixWriter:
    """Batch worker output: line-buffered, each line tagged with its video name."""

    def __init__(self, q, tag):
        self.q, self.tag, self.buf = q, tag, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.q.put(f"[{self.tag}] {line}\n")

    def flush(self):
        pass


_BQ = None   # log queue shared with the batch worker processes


def _batch_init(q):
    global _BQ
    _BQ = q
    import cv2
    cv2.setNumThreads(1)   # one video per process; avoid every process spawning its own thread pool


def _batch_job(args):
    """Runs in a worker process: one whole pipeline run for one video."""
    stem = os.path.splitext(os.path.basename(args.video))[0]
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = PrefixWriter(_BQ, stem)
    try:
        if getattr(args, "method", "old") == "new":
            r = jg.run(args.video, args.out, args.fov, args.make_video, args.fresh, args.max_seconds,
                       args.min_size, args.sigma, log=print)
            return stem, {"new": len(r["events"])}, ""
        res = tp.run(args)
        return stem, {m: len(ev) for m, (ev, _) in res.items()}, ""
    except Exception as e:
        import traceback
        traceback.print_exc()
        return stem, {}, str(e)
    finally:
        sys.stdout, sys.stderr = old


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dashcam Tilt Detector")
        self.geometry("1280x820")
        self.q = queue.Queue()
        self.worker = None
        self.canvases = {}
        self.v = {}   # tk variables by option name
        self._build()
        self.after(100, self._poll)

    # ---- widgets ---------------------------------------------------------- #
    def _var(self, name, default, kind=tk.StringVar):
        self.v[name] = kind(value=default)
        return self.v[name]

    def _row(self, parent, label, name, default, browse=None, width=10, tip=None):
        r = ttk.Frame(parent)
        r.pack(fill="x", pady=1)
        ttk.Label(r, text=label, width=20, anchor="w").pack(side="left")
        e = ttk.Entry(r, textvariable=self._var(name, default), width=width if not browse else 22)
        e.pack(side="left", fill="x", expand=bool(browse))
        if browse:
            ttk.Button(r, text="…", width=3, command=lambda: self._browse(name, browse)).pack(side="left", padx=2)
        if tip:
            Tip(e, tip)
        return r

    def _browse(self, name, kind):
        if kind == "video" and self.v["batch"].get():
            kind = "dir"
        if kind == "video":
            p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.mts *.MP4 *.AVI *.MOV *.MKV *.MTS"), ("All", "*")])
        elif kind == "dir":
            p = filedialog.askdirectory()
        elif kind == "csv":
            p = filedialog.askopenfilename(filetypes=[("CSV/text", "*.csv *.txt"), ("All", "*")])
        else:
            p = filedialog.askopenfilename()
        if p:
            self.v[name].set(p)

    def _build(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=(0, 8, 8, 8))
        right.pack(side="left", fill="both", expand=True)

        # input
        g = ttk.LabelFrame(left, text="Input / output", padding=6)
        g.pack(fill="x")
        self._row(g, "Video", "video", "", "video")
        self._var("batch", False, tk.BooleanVar)
        ttk.Checkbutton(g, text="Batch: 'Video' is a folder, process all its videos in parallel",
                        variable=self.v["batch"]).pack(anchor="w")
        self._row(g, "Parallel workers", "workers", str(min(4, os.cpu_count() or 1)),
                  tip="Batch mode: how many videos are processed at the same time")
        self._row(g, "Output folder", "out", os.path.join(HERE, "out"), "dir")

        # method
        g = ttk.LabelFrame(left, text="Method", padding=6)
        g.pack(fill="x", pady=4)
        self._var("method", "new" if jg is not None else "old")
        ttk.Radiobutton(g, text="New: visual gyroscope + jolt-shape matching (gives the START time)",
                        value="new", variable=self.v["method"], command=self._switch_method,
                        state="normal" if jg is not None else "disabled").pack(anchor="w")
        ttk.Radiobutton(g, text="Old: visual odometry + baseline removal + z-score peaks",
                        value="old", variable=self.v["method"], command=self._switch_method).pack(anchor="w")
        if jg is None:
            ttk.Label(g, text="jolt_gyro.py not found next to tilt_gui.py - the new method is disabled",
                      foreground="#b00020").pack(anchor="w")
        self.opt_box = ttk.Frame(left)          # holds the options of the chosen method
        self.opt_box.pack(fill="x")
        self.new_box = ttk.Frame(self.opt_box)
        self.old_box = ttk.Frame(self.opt_box)

        # options of the NEW method
        g = ttk.LabelFrame(self.new_box, text="New method options", padding=6)
        g.pack(fill="x", pady=4)
        self._row(g, "Horizontal FOV (°)", "n_fov", "100",
                  tip="Camera field of view (VIOFO A229 Pro = 112). Angles scale with it, times do not")
        self._row(g, "Max seconds", "n_maxsec", "", tip="Only process the first N seconds (blank = all)")
        self._row(g, "Smallest pitch jolt (°)", "n_min", "", tip="Blank = 1.0. Smaller jolts are not reported")
        self._row(g, "Significance (sigma)", "n_sigma", "",
                  tip="Blank = 6. How far above this video's own noise a jolt must be; raise to reduce false alarms")
        self._var("n_fresh", False, tk.BooleanVar)
        ttk.Checkbutton(g, text="Measure again (ignore the saved camera rotation)",
                        variable=self.v["n_fresh"]).pack(anchor="w")
        ttk.Label(g, justify="left", foreground="#555",
                  text="The camera turn is measured from every pixel of every frame pair.\n"
                       "Each jolt is found by fitting a physical jolt shape, which also\n"
                       "gives the moment it started. Results: Events tab, plots, and the\n"
                       "files jolts.csv, overview.png, closeups.png in the output folder."
                  ).pack(anchor="w", pady=(4, 0))

        # step 1
        g = ttk.LabelFrame(self.old_box, text="1. Pose extraction (visual odometry)", padding=6)
        g.pack(fill="x", pady=4)
        self._row(g, "Reuse poses.csv", "poses", "", "csv", tip="Skips the slow pose-extraction step")
        self._row(g, "Horizontal FOV (°)", "fov", "100", tip="Dashcam field of view; wrong value scales angles")
        self._row(g, "Focal length (px)", "fx", "", tip="Full-res focal length; overrides FOV if set")
        self._row(g, "Process width (px)", "width", "640")
        self._row(g, "Mask top (0-1)", "mask_top", "0.30", tip="Fraction of image ignored at top (sky)")
        self._row(g, "Mask bottom (0-1)", "mask_bottom", "0.20", tip="Fraction ignored at bottom (hood)")
        self._row(g, "Max seconds", "max_seconds", "", tip="Only process the first N seconds (blank = all)")
        self._row(g, "Min inliers", "min_inliers", "40")

        # step 2
        g = ttk.LabelFrame(self.old_box, text="2. Baseline removal", padding=6)
        g.pack(fill="x", pady=4)
        r = ttk.Frame(g)
        r.pack(fill="x")
        self._var("filter", "lowpass")
        for txt, val in (("Low-pass", "lowpass"), ("Kalman", "kalman"), ("Both", "both")):
            ttk.Radiobutton(r, text=txt, value=val, variable=self.v["filter"]).pack(side="left", padx=4)
        self._row(g, "Cutoff (Hz)", "cutoff", "0.5", tip="Low-pass: slower than this = baseline")
        self._row(g, "Process noise q", "q", "2.0", tip="Kalman: higher follows changes faster (deg/s²)")
        self._row(g, "Measurement noise r", "r", "0.3", tip="Kalman: higher smooths more (deg)")

        # step 3
        g = ttk.LabelFrame(self.old_box, text="3. Event detection", padding=6)
        g.pack(fill="x", pady=4)
        self._row(g, "Z threshold k", "k", "4.0", tip="Robust z-score; raise to reduce false alarms")
        self._row(g, "Roll threshold", "k_roll", "", tip="Blank = use Z threshold k")
        self._row(g, "Pitch threshold", "k_pitch", "", tip="Blank = use Z threshold k")
        self._row(g, "Min gap (s)", "min_gap", "0.5")
        r = ttk.Frame(g)
        r.pack(fill="x")
        ttk.Label(r, text="Use channels", width=20).pack(side="left")
        self._var("use_roll", True, tk.BooleanVar)
        self._var("use_pitch", True, tk.BooleanVar)
        ttk.Checkbutton(r, text="roll", variable=self.v["use_roll"]).pack(side="left")
        ttk.Checkbutton(r, text="pitch", variable=self.v["use_pitch"]).pack(side="left", padx=6)

        # step 4
        g = ttk.LabelFrame(self.old_box, text="4. Validation (optional)", padding=6)
        g.pack(fill="x", pady=4)
        self._row(g, "IMU csv (t,roll,pitch)", "imu", "", "csv")
        self._row(g, "Marked times", "marks", "", "csv", tip="One event time (seconds) per line")
        self._row(g, "Match tolerance (s)", "tol", "0.5")

        g = ttk.LabelFrame(self.old_box, text="Old method output", padding=6)
        g.pack(fill="x", pady=4)
        self._var("save_tracking_video", True, tk.BooleanVar)
        ttk.Checkbutton(g, text="Save 3-panel tracking video (k | k+1 matches | tilt flags)",
                        variable=self.v["save_tracking_video"]).pack(anchor="w")
        self._row(g, "Match lines drawn", "match_lines", "40", tip="Max feature-match lines in the tracking video")

        g = ttk.LabelFrame(left, text="Output", padding=6)
        g.pack(fill="x", pady=4)
        self._var("save_video", True, tk.BooleanVar)
        ttk.Checkbutton(g, text="Save annotated video (needs the video file)",
                        variable=self.v["save_video"]).pack(anchor="w")
        self.open_btn = ttk.Button(g, text="Open output folder", command=self.open_out)
        self.open_btn.pack(anchor="w", pady=(4, 0))

        b = ttk.Frame(left)
        b.pack(fill="x", pady=8)
        self.run_btn = ttk.Button(b, text="Run", command=self.start)
        self.run_btn.pack(side="left", expand=True, fill="x")
        self.stop_btn = ttk.Button(b, text="Cancel", command=self.cancel, state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.status = ttk.Label(left, text="Ready")
        self.status.pack(anchor="w")
        self.bar = ttk.Progressbar(left, mode="indeterminate")
        self.bar.pack(fill="x")

        # right: tabs
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        logf = ttk.Frame(self.nb)
        self.nb.add(logf, text="Log")
        self.log = tk.Text(logf, wrap="none", font=("monospace", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.evf = ttk.Frame(self.nb)
        self.nb.add(self.evf, text="Events")
        self.tree = None
        self._switch_method()

    def _switch_method(self):
        new = self.v["method"].get() == "new"
        self.new_box.pack_forget()
        self.old_box.pack_forget()
        (self.new_box if new else self.old_box).pack(fill="x")

    # ---- run --------------------------------------------------------------- #
    def _args(self):
        a = tp.build_parser().parse_args([])
        g = lambda n: self.v[n].get().strip()

        def num(n, cast=float, allow_blank=False):
            s = g(n)
            if not s:
                if allow_blank:
                    return None
                raise ValueError(f"'{n}' is required")
            try:
                return cast(s)
            except ValueError:
                raise ValueError(f"'{n}' must be a number, got '{s}'")

        batch = self.v["batch"].get()
        a.video = g("video") or None
        a.poses = None if batch else (g("poses") or None)   # poses/IMU/marks belong to a single video
        if not a.video and not a.poses:
            raise ValueError("Choose a video or an existing poses.csv")
        if batch and not os.path.isdir(a.video):
            raise ValueError("Batch mode: choose a folder of videos")
        for p in (None if batch else a.video, a.poses, None if batch else g("imu"), None if batch else g("marks")):
            if p and not os.path.isfile(p):
                raise ValueError(f"File not found: {p}")
        a.out = g("out") or os.path.join(HERE, "out")
        a.fov = num("fov"); a.fx = num("fx", allow_blank=True); a.width = num("width", int)
        a.mask_top = num("mask_top"); a.mask_bottom = num("mask_bottom")
        a.max_seconds = num("max_seconds", allow_blank=True); a.min_inliers = num("min_inliers", int)
        a.filter = g("filter"); a.cutoff = num("cutoff"); a.q = num("q"); a.r = num("r")
        a.k = num("k"); a.min_gap = num("min_gap")
        a.k_roll = num("k_roll", allow_blank=True); a.k_pitch = num("k_pitch", allow_blank=True)
        a.use = [c for c in ("roll", "pitch") if self.v["use_" + c].get()]
        if not a.use:
            raise ValueError("Select at least one channel (roll/pitch)")
        a.save_video = self.v["save_video"].get()
        a.save_tracking_video = self.v["save_tracking_video"].get()
        a.match_lines = num("match_lines", int)
        a.imu = None if batch else (g("imu") or None); a.marks = None if batch else (g("marks") or None)
        a.tol = num("tol")
        a.workers = num("workers", int, allow_blank=True) or 1   # batch mode only
        return a

    def _args_new(self):
        if jg is None:
            raise ValueError("jolt_gyro.py was not found next to tilt_gui.py")
        g = lambda n: self.v[n].get().strip()

        def num(n, allow_blank=False):
            s = g(n)
            if not s:
                if allow_blank:
                    return None
                raise ValueError(f"'{n}' is required")
            try:
                return float(s)
            except ValueError:
                raise ValueError(f"'{n}' must be a number, got '{s}'")

        batch = self.v["batch"].get()
        a = argparse.Namespace(method="new")
        a.video = g("video")
        if not a.video:
            raise ValueError("Choose a video")
        if batch and not os.path.isdir(a.video):
            raise ValueError("Batch mode: choose a folder of videos")
        if not batch and not os.path.isfile(a.video):
            raise ValueError(f"File not found: {a.video}")
        a.out = g("out") or os.path.join(HERE, "out")
        a.fov = num("n_fov")
        a.max_seconds = num("n_maxsec", allow_blank=True)
        a.min_size = num("n_min", allow_blank=True)
        a.sigma = num("n_sigma", allow_blank=True)
        a.fresh = self.v["n_fresh"].get()
        a.make_video = self.v["save_video"].get()
        a.workers = int(num("workers", allow_blank=True) or 1)       # batch mode only
        return a

    def start(self):
        new = self.v["method"].get() == "new"
        try:
            args = self._args_new() if new else self._args()
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return
        self.log.delete("1.0", "end")
        self._clear_results()
        tp.CANCEL.clear()
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.config(text="Running…")
        self.bar.start(12)
        self.nb.select(0)
        target = self._work_batch if self.v["batch"].get() else (self._work_new if new else self._work)
        self.worker = threading.Thread(target=target, args=(args,), daemon=True)
        self.worker.start()

    def open_out(self):
        import subprocess
        d = self.v["out"].get().strip() or HERE
        os.makedirs(d, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(d)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", d])
            else:
                subprocess.Popen(["xdg-open", d])
        except OSError as e:
            messagebox.showerror("Cannot open folder", str(e))

    def cancel(self):
        tp.CANCEL.set()
        self.status.config(text="Cancelling…")

    def _work(self, args):
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QueueWriter(self.q)
        try:
            res = tp.run(args)
            self.q.put(("done", res))
        except tp.Cancelled:
            self.q.put(("cancel", None))
        except Exception as e:   # shown to the user instead of dying silently
            import traceback
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("error", str(e)))
        finally:
            sys.stdout, sys.stderr = old

    def _work_new(self, args):
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QueueWriter(self.q)
        try:
            res = jg.run(args.video, args.out, args.fov, args.make_video, args.fresh, args.max_seconds,
                         args.min_size, args.sigma, log=print, cancel=tp.CANCEL.is_set)
            self.q.put(("done_new", res))
        except jg.Cancelled:
            self.q.put(("cancel", None))
        except Exception as e:
            import traceback
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("error", str(e)))
        finally:
            sys.stdout, sys.stderr = old

    def _work_batch(self, args):
        """Batch mode: one process per video (spawned, so Cancel can terminate them)."""
        stop = threading.Event()
        try:
            vids = sorted(os.path.join(args.video, f) for f in os.listdir(args.video)
                          if f.lower().endswith(VIDEO_EXT))
            if not vids:
                raise ValueError(f"No videos found in {args.video}")
            n = max(1, min(args.workers, len(vids)))
            self.q.put(("log", f"Batch: {len(vids)} videos, {n} at a time. Output: one subfolder per video "
                               f"under {args.out}\n"))
            ctx = mp.get_context("spawn")
            mq = ctx.Queue()

            def pump():   # worker log lines -> GUI log
                while True:
                    try:
                        self.q.put(("log", mq.get(timeout=0.2)))
                    except queue.Empty:
                        if stop.is_set():
                            return
            threading.Thread(target=pump, daemon=True).start()

            jobs = []
            for v in vids:
                a = copy.copy(args)
                a.video, a.out = v, os.path.join(args.out, os.path.splitext(os.path.basename(v))[0])
                jobs.append(a)
            with ctx.Pool(n, initializer=_batch_init, initargs=(mq,)) as pool:
                pend = [pool.apply_async(_batch_job, (a,)) for a in jobs]
                while not all(p.ready() for p in pend):
                    if tp.CANCEL.is_set():
                        pool.terminate()
                        raise tp.Cancelled()
                    self.q.put(("status", f"Batch: {sum(p.ready() for p in pend)}/{len(pend)} videos done"))
                    time.sleep(0.3)
                rows = [p.get() for p in pend]
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "batch_summary.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["video", "method" if getattr(args, "method", "old") == "new" else "filter", "events", "error"])
                for stem, counts, err in rows:
                    for m, c in (counts or {"": ""}).items():
                        w.writerow([stem, m, c, err])
            self.q.put(("batch", rows))
        except tp.Cancelled:
            self.q.put(("cancel", None))
        except Exception as e:
            import traceback
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("error", str(e)))
        finally:
            stop.set()

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", data)
                    self.log.see("end")
                elif kind == "done":
                    self._finish("Done")
                    self._show(data)
                elif kind == "done_new":
                    self._finish("Done")
                    self._show_new(data)
                elif kind == "status":
                    self.status.config(text=data)
                elif kind == "batch":
                    self._finish("Done")
                    self._show_batch(data)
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
        self.stop_btn.config(state="disabled")
        self.status.config(text=text)

    # ---- results ----------------------------------------------------------- #
    def _clear_results(self):
        for tab in list(self.nb.tabs())[2:]:
            self.nb.forget(tab)
        for w in self.evf.winfo_children():
            w.destroy()
        self.canvases.clear()

    def _show_batch(self, rows):
        cols = ("video", "method", "events", "status")
        self.tree = tree = ttk.Treeview(self.evf, columns=cols, show="headings")
        for c, w in zip(cols, (260, 80, 80, 260)):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="w")
        tree.pack(fill="both", expand=True)
        for stem, counts, err in rows:
            if err:
                tree.insert("", "end", values=(stem, "", "", f"failed: {err}"))
            for m, c in counts.items():
                tree.insert("", "end", values=(stem, m, c, "ok"))
        self.nb.select(1)

    def _show_new(self, res):
        cols = ("start (s)", "peak (s)", "axis", "size (°)", "first move", "other axis (°)", "sigma", "confidence")
        self.tree = tree = ttk.Treeview(self.evf, columns=cols, show="headings")
        for c, w in zip(cols, (80, 80, 60, 80, 130, 120, 60, 90)):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(self.evf, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        for e in res["events"]:
            other = f"{e['pp_other']:.2f} {e['other_cause']}" if e["other_cause"] else ""
            tree.insert("", "end", values=(f"{e['t']:.2f}", f"{e['t_peak']:.2f}", e["cause"], f"{e['pp']:.2f}",
                                           e["first_move"], other, f"{e['z']:.0f}", e["confidence"]))
        for title, fig in (("Plot: overview", res["fig_overview"]), ("Plot: close-ups", res["fig_closeups"])):
            if fig is None:
                continue
            f = ttk.Frame(self.nb)
            self.nb.add(f, text=title)
            c = FigureCanvasTkAgg(fig, master=f)
            NavigationToolbar2Tk(c, f).update()
            c.get_tk_widget().pack(fill="both", expand=True)
            c.draw()
            self.canvases[title] = c
        self.nb.select(1)
        self.status.config(text=f"Done: {len(res['events'])} jolts")
        if res["warnings"]:
            messagebox.showwarning("Check this video", "\n\n".join(res["warnings"]))

    def _show(self, results):
        cols = ("filter", "time (s)", "z-score", "roll (°)", "pitch (°)", "cause")
        self.tree = tree = ttk.Treeview(self.evf, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=100, anchor="center")
        sb = ttk.Scrollbar(self.evf, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        for m, (ev, fig) in results.items():
            for e in ev:
                tree.insert("", "end", values=(m, f"{e['t']:.2f}", f"{e['score']:.1f}",
                                               f"{e['roll']:+.2f}", f"{e['pitch']:+.2f}", e["cause"]))
            f = ttk.Frame(self.nb)
            self.nb.add(f, text=f"Plot: {m}")
            c = FigureCanvasTkAgg(fig, master=f)
            NavigationToolbar2Tk(c, f).update()
            c.get_tk_widget().pack(fill="both", expand=True)
            c.draw()
            self.canvases[m] = c
        first = self.nb.tabs()[2] if len(self.nb.tabs()) > 2 else self.nb.tabs()[1]
        self.nb.select(first)


class Tip:
    """Minimal hover tooltip."""

    def __init__(self, w, text):
        self.w, self.text, self.tw = w, text, None
        w.bind("<Enter>", self.show)
        w.bind("<Leave>", self.hide)

    def show(self, _):
        x, y = self.w.winfo_rootx() + 20, self.w.winfo_rooty() + 24
        self.tw = tk.Toplevel(self.w)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tw, text=self.text, background="#ffffe0", relief="solid", borderwidth=1,
                 padx=4).pack()

    def hide(self, _):
        if self.tw:
            self.tw.destroy()
            self.tw = None


if __name__ == "__main__":
    App().mainloop()