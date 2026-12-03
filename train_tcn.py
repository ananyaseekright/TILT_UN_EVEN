#!/usr/bin/env python3
"""Train a small temporal CNN (TCN) on the verified tilt clips.

Input per frame : coarse dense optical-flow grid (6 x 8 cells x (dx, dy)) + 3 global motion cues.
Target per frame: a Gaussian bump at the event frame for clips labelled `tilt`; zeros for `reject` and
                  `negative`. `unsure` and unlabelled clips are ignored.
Evaluation      : block cross-validation (see make_folds) - clips from different folds never overlap.
                  Scores clip-level AUC for tilt vs (reject+negative) and tilt vs reject alone, next to the
                  detector's own z-score as a baseline.
Outputs         : <dataset>/features/*.npy (cache), <dataset>/model_tcn.pt, <dataset>/cv_results.csv

    python3 train_tcn.py Dataset
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

GR, GC = 6, 8                 # flow grid rows x cols
FLOW_W, FLOW_H = 160, 90      # flow is computed at this size
SIGMA = 0.15                  # seconds, width of the target bump
CROP = 90                     # training crop length in frames (3 s at 30 fps)
NEAR = 15                     # frames around the event used to score a clip (0.5 s)


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


def flow_grid(prev, cur):
    f = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = f.shape[:2]
    return f.reshape(GR, h // GR, GC, w // GC, 2).mean(axis=(1, 3))      # (GR, GC, 2)


def video_features(path, start=0, count=None):
    """Per-frame flow grids for frames [start, start+count). Frame 0 of the span has zero flow."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out, prev, n = [], None, 0
    while count is None or n < count:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        out.append(flow_grid(prev, g) if prev is not None else np.zeros((GR, GC, 2), np.float32))
        prev, n = g, n + 1
    cap.release()
    return np.asarray(out, np.float32), fps          # (T, GR, GC, 2)


def expand(grid, flip=False):
    """(T, GR, GC, 2) -> (T, C): flattened grid + global dx, dy and left-right dy difference (roll cue)."""
    g = grid[:, :, ::-1].copy() if flip else grid.copy()
    if flip:
        g[..., 0] *= -1
    gdx, gdy = np.median(g[..., 0], axis=(1, 2)), np.median(g[..., 1], axis=(1, 2))
    lr = g[:, :, GC // 2:, 1].mean(axis=(1, 2)) - g[:, :, :GC // 2, 1].mean(axis=(1, 2))
    return np.concatenate([g.reshape(len(g), -1), gdx[:, None], gdy[:, None], lr[:, None]], axis=1)


def clip_features(ds, row):
    cache = os.path.join(ds, "features", os.path.splitext(os.path.basename(row["clip"]))[0] + ".npy")
    if os.path.exists(cache):
        return np.load(cache)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    g, _ = video_features(os.path.join(ds, row["clip"]))
    np.save(cache, g)
    return g


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


def load_clips(ds, pre):
    rows = list(csv.DictReader(open(os.path.join(ds, "events.csv"), newline="")))
    clips = []
    for r in rows:
        if r["label"] not in ("tilt", "reject", "negative"):
            continue
        g = clip_features(ds, r)
        t = float(r["t"])
        start = max(0.0, t - pre)
        ev = int(round((t - start) * 30.0))
        y = np.zeros(len(g), np.float32)
        if r["label"] == "tilt":
            y = np.exp(-0.5 * ((np.arange(len(g)) - ev) / (SIGMA * 30.0)) ** 2).astype(np.float32)
        clips.append(dict(row=r, grid=g, y=y, ev=min(ev, len(g) - 1), t=t, video=r["video"], label=r["label"],
                          z=float(r["score"])))
    return clips


def make_folds(clips, k):
    """Fold id per clip. Clips of the video that has tilt labels are split into k contiguous time blocks;
    other videos go to a fold by video, so a test fold never contains neighbours of its training clips."""
    for c in clips:
        c["fold"] = None
    vids = sorted({c["video"] for c in clips})
    rich = [v for v in vids if any(c["label"] == "tilt" for c in clips if c["video"] == v)]
    for v in vids:
        cs = sorted((c for c in clips if c["video"] == v), key=lambda c: c["t"])
        if v in rich:
            for i, c in enumerate(cs):
                c["fold"] = min(k - 1, i * k // len(cs))
        else:
            for c in cs:
                c["fold"] = vids.index(v) % k
    return clips


def purge(train, test):
    """Drop training clips whose time span overlaps a test clip of the same video (clips are 4 s long)."""
    keep = []
    for c in train:
        if all(not (c["video"] == d["video"] and abs(c["t"] - d["t"]) < 4.5) for d in test):
            keep.append(c)
    return keep


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


class Block(nn.Module):
    def __init__(self, ch, d, drop):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=d, dilation=d)
        self.n1, self.n2 = nn.GroupNorm(4, ch), nn.GroupNorm(4, ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(torch.relu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return torch.relu(x + h)


class TCN(nn.Module):
    def __init__(self, cin, ch=48, drop=0.3):
        super().__init__()
        self.inp = nn.Conv1d(cin, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, d, drop) for d in (1, 2, 4, 8)])
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):                    # x: (B, T, C)
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).squeeze(1)    # (B, T) logits


def batch(clips, mu, sd, train, rng, dev):
    X, Y = [], []
    for c in clips:
        g, y = c["grid"], c["y"]
        if train:
            flip = rng.random() < 0.5
            s = rng.integers(0, max(1, len(g) - CROP + 1))
            g, y = g[s:s + CROP], y[s:s + CROP]
            x = expand(g, flip) * rng.uniform(0.8, 1.25)
            x = x + rng.normal(0, 0.05, x.shape) * sd
        else:
            x = expand(g)
        X.append((x - mu) / sd)
        Y.append(y)
    n = min(len(x) for x in X)
    return (torch.tensor(np.stack([x[:n] for x in X]), dtype=torch.float32, device=dev),
            torch.tensor(np.stack([y[:n] for y in Y]), dtype=torch.float32, device=dev))


def fit(train, epochs, seed, dev, log=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    allx = np.concatenate([expand(c["grid"]) for c in train])
    mu, sd = allx.mean(0), allx.std(0) + 1e-3
    model = TCN(allx.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(train) + 15) // 16))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0, device=dev))
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        tot = 0.0
        for i in range(0, len(order), 16):
            x, y = batch([train[j] for j in order[i:i + 16]], mu, sd, True, rng, dev)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
        if log and (ep + 1) % 50 == 0:
            print(f"    epoch {ep + 1}/{epochs}  loss {tot / len(train):.4f}", file=log)
    return model, mu, sd


@torch.no_grad()
def score(model, mu, sd, clips, dev):
    model.eval()
    out = []
    for c in clips:
        x, _ = batch([c], mu, sd, False, None, dev)
        p = torch.sigmoid(model(x))[0].cpu().numpy()
        lo, hi = max(0, c["ev"] - NEAR), min(len(p), c["ev"] + NEAR + 1)
        out.append(float(p[lo:hi].max()))
    return np.array(out)


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", default="Dataset")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = a.dataset
    meta = json.load(open(os.path.join(ds, "meta.json"))) if os.path.exists(os.path.join(ds, "meta.json")) else {}
    print("extracting optical-flow features (cached after the first run)...", file=sys.stderr)
    clips = make_folds(load_clips(ds, meta.get("pre", 2.0)), a.folds)
    n = {l: sum(c["label"] == l for c in clips) for l in ("tilt", "reject", "negative")}
    print(f"{len(clips)} labelled clips: {n}")
    if n["tilt"] < 10:
        sys.exit("need at least 10 tilt clips")

    # ---- cross-validation ------------------------------------------------- #
    for c in clips:
        c["net"] = []
    for f in range(a.folds):
        test = [c for c in clips if c["fold"] == f]
        train = purge([c for c in clips if c["fold"] != f], test)
        if not test or not any(c["label"] == "tilt" for c in train):
            continue
        print(f"fold {f}: train {len(train)} clips, test {len(test)} "
              f"({sum(c['label'] == 'tilt' for c in test)} tilt)")
        for s in range(a.seeds):
            m, mu, sd = fit(train, a.epochs, s, dev)
            for c, p in zip(test, score(m, mu, sd, test, dev)):
                c["net"].append(p)
    ev = [c for c in clips if c["net"]]
    y = np.array([c["label"] == "tilt" for c in ev])
    net = np.array([np.mean(c["net"]) for c in ev])
    z = np.array([c["z"] for c in ev])
    isrej = np.array([c["label"] == "reject" for c in ev])
    isneg = np.array([c["label"] == "negative" for c in ev])

    print("\nCross-validated results (clips never seen in training)")
    print(f"  tilt vs reject+negative   net AUC = {auc(y, net):.3f}   detector z AUC = {auc(y, z):.3f}")
    sel = ~isneg
    print(f"  tilt vs reject only       net AUC = {auc(y[sel], net[sel]):.3f}   "
          f"detector z AUC = {auc(y[sel], z[sel]):.3f}   (the hard question: real tilt vs detector's false alarm)")
    sel = ~isrej
    print(f"  tilt vs negative only     net AUC = {auc(y[sel], net[sel]):.3f}")
    with open(os.path.join(ds, "cv_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "video", "t", "label", "detector_z", "net_score"])
        for c, s in zip(ev, net):
            w.writerow([c["row"]["id"], c["video"], c["row"]["t"], c["label"], f"{c['z']:.2f}", f"{s:.4f}"])

    # ---- final model on everything ----------------------------------------- #
    print("\ntraining final model on all labelled clips...")
    m, mu, sd = fit(clips, a.epochs, 0, dev, log=sys.stdout)
    torch.save(dict(state=m.state_dict(), mu=mu, sd=sd, cin=len(mu)), os.path.join(ds, "model_tcn.pt"))
    print(f"saved {os.path.join(ds, 'model_tcn.pt')} and {os.path.join(ds, 'cv_results.csv')}")


if __name__ == "__main__":
    main()
