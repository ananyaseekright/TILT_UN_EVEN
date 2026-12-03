# Dashcam Jolt Detection: Process and High-Level Design

**Aim.** Detect short roll or pitch **jolts** in dashcam video that are caused by **surface irregularities** (potholes, bumps, joints, rough patches), and report when each jolt happened, how strong it was, and whether it was roll or pitch.

**Scope of this document.** The process that the GUI module runs through the pipeline module, its high-level design, the options and their defaults, and the known limits. Section 9 describes the dataset and model extension built on top of it.

---

## 1. System overview

The GUI collects the options and runs the pipeline in a background thread. The pipeline reads the video, runs four steps, and writes its results as files. The GUI shows the log, an events table and one plot per filter.

![System overview](report/figures/01_architecture.png)

| Component | Module | Role |
|---|---|---|
| GUI | GUI module | Tkinter window exposing every option; Run / Cancel; Log, Events and Plot tabs; batch mode |
| Pipeline | Pipeline module | The four processing steps; also usable from the command line |
| Outputs | `out/` (or any folder you choose) | `poses.csv`, `events_<filter>.csv`, a diagnostic plot (PNG), optional videos |

---

## 2. End-to-end data flow

```
video -> [1] camera rotation per frame -> roll, pitch angles
      -> [2] split into slow baseline + fast part
      -> [3] z-score of the fast part -> peaks = jolt events
      -> [4] optional check against IMU / hand-marked times
```

![Data flow](report/figures/02_dataflow.png)

The slow step is step 1. Its result is saved to `poses.csv`, so later runs can reuse it and change only the filter or threshold in seconds.

---

## 3. Step 1: pose extraction (the slow step)

**Goal:** find how much the camera rotated between each pair of frames, then add it up into roll and pitch angles.

![Step 1](report/figures/03_step1_pose.png)

**3.1 Camera model.** A pixel position only becomes an angle if the focal length is known. With a horizontal field of view `FOV` and image width `w`:

`f = (w/2) / tan(FOV/2)`

At 640 px width and 100° FOV, f ≈ 268.5 px. The principal point is taken as the image centre. This gives the camera matrix `K`. The FOV of 100° is an assumption, so all angles scale with it. Lens distortion is not corrected.

**3.2 Frames.** Each frame is shrunk to 640 px wide and turned to grayscale. The top 30% (sky) and bottom 20% (bonnet) are masked, because the sky has no texture and the bonnet moves with the car.

**3.3 Key points.** From frame k, pick up to 600 **Shi-Tomasi corners**: points with strong texture in two directions. Quality 0.01, minimum 8 px apart.

**3.4 Tracking.** Follow each corner into frame k+1 with **pyramidal Lucas-Kanade optical flow** (21×21 window, 3 pyramid levels). Points that are lost are dropped. This is tracking, not descriptor matching, so SIFT or ORB are not involved.

**3.5 Relative motion.** From the tracked point pairs, estimate the **essential matrix** with the 5-point algorithm inside RANSAC (inlier threshold 1 px, 99.9% confidence). RANSAC discards points that move for other reasons, such as other cars. Then `recoverPose` splits the essential matrix into a rotation `R` and a translation direction, and picks the physically valid solution with a cheirality check (points must lie in front of the camera).

**3.6 From rotation to angles.** The rotation `R` is turned into a rotation vector (Rodrigues). Its three parts are the small rotations about the x, y and z axes. Their negatives give:

- pitch = −rv_x (positive is nose up)
- yaw = −rv_y
- roll = −rv_z (positive is right side down)

**3.7 Accumulation.** The per-frame angles are summed over time. The sum **drifts**, because small errors add up. That is acceptable, since only the fast part is used later.

**3.8 Failure cases.**

- If fewer than 40 inliers survive, the frame is marked "tracking lost".
- When the car is almost stopped, there is no translation, so the essential matrix is degenerate and fails.
- A **rotation-only fallback** then fits a homography and extracts the rotation from it. In tests it adds a fake nose-up pitch, so low-speed pitch events may be artefacts. This is a known unresolved problem.

---

## 4. Step 2: baseline removal

**Goal:** the accumulated angle has slow changes (road slope, turns, drift) and quick changes (bumps). Only the quick part is a jolt.

You choose one method, or both:

**Low-pass:** a 2nd-order Butterworth filter at 0.5 Hz, applied forward and backward (`filtfilt`). The result is the **baseline**. It is zero-phase, so it does not lag, but it also looks ahead in time. The **fast signal = raw angle − baseline**.

**Kalman:** a constant-velocity model, `q = 2.0 deg/s²` (how fast the true angle may change) and `r = 0.3°` (measurement noise). A higher `q` follows changes faster, and a higher `r` smooths more. The estimate is the baseline, and again fast = raw − baseline.

Both channels (roll and pitch) are filtered separately.

---

## 5. Step 3: event detection

![Steps 2 and 3](report/figures/04_step23_detection.png)

**5.1 Robust z-score.** For each channel, how unusual is each frame?

`z = |x − median| / (1.4826 · MAD)`

The median and MAD (median absolute deviation) are used instead of mean and standard deviation, so the big spikes themselves do not inflate the scale and hide.

**5.2 Combined score.** For each frame, `score = max(z_roll · k/k_roll, z_pitch · k/k_pitch)`. If you set separate thresholds for roll and pitch, the scaling makes one test at height `k` apply to both.

**5.3 Peaks.** `find_peaks` on the score, with height `k` (default 4) and a minimum distance of 0.5 s. Two peaks closer than that are reduced to the higher one.

**5.4 Cause.** For each event, the channel with the larger scaled z-score is reported as the cause (roll or pitch).

**Not detected on purpose:** a slow sustained inclination (for example a gradual slope). It is absorbed into the baseline, and the peak test finds only spikes.

### A real example

The figure shows 40 s of the first dashcam video with the default settings. Top: the accumulated pitch and its baseline. Middle: the fast part (raw minus baseline). Bottom: the z-score, with the three events above the threshold of 4.

![Real signals](report/figures/07_signals.png)

---

## 6. Step 4: validation (optional)

You can supply an IMU file (time, roll, pitch) or a list of hand-marked times. Detections are matched one-to-one with the reference events within a tolerance (default 0.5 s):

| Quantity | Meaning |
|---|---|
| TP | detection matched to a reference event |
| FP | detection with no match |
| FN | reference event with no detection |
| precision, recall, F1 | TP/(TP+FP), TP/(TP+FN), and their harmonic mean |
| mean offset | average time difference of the matched pairs |

With an IMU, the fast roll and pitch signals are also correlated with the IMU's fast signals.

---

## 7. Options and defaults

### Input and output

| Option | Default | Meaning |
|---|---|---|
| Video | – | The dashcam file (a folder in batch mode) |
| Batch | off | Process every video in the folder, several at once |
| Parallel workers | 4 | How many videos at the same time, in batch mode |
| Reuse poses.csv | – | Skips the slow step 1 |
| Output folder | `out/` | Where results are written |

### Step 1: pose extraction

| Option | Default | Meaning |
|---|---|---|
| Horizontal FOV | 100° | Camera field of view; sets the focal length |
| Focal length (px) | blank | Overrides the FOV if you know it |
| Process width | 640 px | Frames are shrunk to this width |
| Mask top / bottom | 0.30 / 0.20 | Fractions of the image ignored (sky, bonnet) |
| Max seconds | blank | Process only the first N seconds |
| Min inliers | 40 | Fewer good matches counts as "tracking lost" |

### Step 2: baseline removal

| Option | Default | Meaning |
|---|---|---|
| Filter | Low-pass | Low-pass, Kalman, or Both |
| Cutoff | 0.5 Hz | Low-pass: slower than this is baseline |
| Process noise q | 2.0 deg/s² | Kalman: higher follows changes faster |
| Measurement noise r | 0.3° | Kalman: higher smooths more |

### Step 3: event detection

| Option | Default | Meaning |
|---|---|---|
| Z threshold k | 4.0 | Robust z-score needed for an event |
| Roll / pitch threshold | blank (uses k) | Separate thresholds per channel |
| Min gap | 0.5 s | Closer events keep only the stronger one |
| Use channels | roll and pitch | Which channels can trigger an event |

### Step 4: validation and outputs

| Option | Default | Meaning |
|---|---|---|
| IMU csv / Marked times | – | Reference events |
| Match tolerance | 0.5 s | Allowed time difference for a match |
| Save annotated video | on | Video with the jolt overlay |
| Save 3-panel tracking video | on | Frames k and k+1 with match lines, and jolt flags |
| Match lines drawn | 40 | Maximum lines in the tracking video |

---

## 8. Outputs and the GUI

- `poses.csv`: time, roll, pitch, yaw and a tracked flag per frame; reusable
- `events_<filter>.csv`: time, score, roll, pitch, cause
- diagnostic plot (PNG): raw angle, baseline, fast signal, and the score with the threshold line
- `annotated_<filter>.mp4` and `tracking_<filter>.mp4` (optional)
- `batch_summary.csv` (batch mode)

**Threading.** The pipeline runs off the main thread so the window stays responsive. In batch mode, each video runs in its own spawned process, and **Cancel** terminates them.

![GUI and batch](report/figures/05_gui_batch.png)

---

<div style="break-before: page"></div>

## 9. Extension: dataset and trained model

The pipeline's events can be used as **candidates** for building a labelled dataset and training a temporal model.

![Learning branch](report/figures/06_learning_branch.png)

1. `build_dataset.py` cuts a 4 s clip around each event, plus random quiet clips as negatives.
2. `dataset_gui.py` has a verify window where each clip is labelled: jolt (roll, pitch or both), false positive, unsure or negative.
3. `train_tcn.py` computes a coarse dense optical-flow grid per frame and trains a small temporal CNN. It uses no pose maths, so it avoids the low-speed fallback problem.
4. `infer.py` runs the model over a video with a live view and writes the events.

**Result so far.** On the first video, with the data split into contiguous time blocks, the model separates real jolts from the detector's false alarms with a cross-validated AUC of 0.98 (the detector's own z-score gives 0.42 on that question). The labels come from a single video and a single labeller. **On the other cameras tested (sidewalk, wide-angle and rear garage) the model finds almost no events**, because their motion statistics are 20 to 50 times larger. Each camera type needs its own labelled clips.

---

## 10. Known limits

| Limit | Effect |
|---|---|
| Rotation-only fallback bias | Fake nose-up pitch at low speed; some low-speed pitch events may be artefacts. Not fixed. |
| Slow sustained inclination | Absorbed into the baseline and not detected, by design. |
| Assumed camera model | FOV 100° and the sky/bonnet masks suit a forward-facing dashcam; angles are not calibrated, and lens distortion is not corrected. Other mountings need different settings, and a real calibration (focal length, principal point, distortion) would improve the angles. |
| Event timing | The event time is the peak of the smoothed signal, which is often 0.1 to 0.3 s away from the visible jolt, and sometimes much more. |
| Drift | Accumulated angles drift. Compare timing and relative size, not absolute degrees. |
| Learned model | Works on the camera it was trained on only; small training set. |

---

## Glossary

| Term | Meaning |
|---|---|
| Roll / pitch / yaw | Rotation about the forward / sideways / vertical axis of the camera |
| Shi-Tomasi corner | A point with strong texture in two directions; easy to track |
| Lucas-Kanade | A method that follows a small patch from one frame to the next |
| Essential matrix | The relation between two views of the same scene taken by a calibrated camera; contains the rotation and translation direction |
| RANSAC | Fit a model to random small samples and keep the one most points agree with, so outliers are ignored |
| Jolt | The short rotation of the camera, in roll or pitch, caused by a surface irregularity |
| Surface irregularity | A feature or defect of the road surface: pothole, bump, joint, rough patch |
| Baseline | The slow part of a signal |
| MAD | Median absolute deviation, a spread measure that outliers hardly affect |
| TCN | Temporal convolutional network |
