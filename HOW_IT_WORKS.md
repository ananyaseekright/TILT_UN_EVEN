# How the Tilt Detector Works (Explained Simply)

This guide explains, step by step, how our program finds **bumps and tilts** in a dashcam video.
You do not need to know any maths or programming. Every hard word is explained the first time it appears,
and there is a word list (glossary) at the end.

---

## 1. The big idea

Imagine you are sitting in a car holding a camera. The road is bumpy. When a wheel goes over a bump,
the car **leans** for a moment: maybe the nose dips down, or one side tips lower.
Because the camera is stuck to the car, **the whole picture tilts a little too.**

If we can measure *how much the picture tilts in every frame*, we can say
**"at 5.0 seconds, there was a bump!"**

That is the whole project. Everything else is just *how* we measure the tilt and *how* we decide
which tilts are real bumps.

```
 video  →  measure the tilt in every frame  →  remove the slow, normal leaning  →  find the sudden ones  →  check we were right
 (Step 0)            (Step 1)                         (Step 2)                          (Step 3)               (Step 4)
```

---

## 2. Words you need first

| Word | Kid-friendly meaning |
|---|---|
| **Frame** | A video is lots of still pictures shown very fast, like a flip-book. Each picture is a frame. Our video shows **30 frames every second**. |
| **fps** | "Frames per second". 30 fps = 30 pictures every second. |
| **Roll** | Tilting **sideways**, like a ship rocking left and right. We call it positive when the right side goes down. |
| **Pitch** | Tilting **nose up or nose down**, like a seesaw. Positive means nose up. |
| **Yaw** | **Turning** left or right, like steering. We measure it but do not use it to find bumps. |
| **Degrees (°)** | How we measure tilt. A tiny tilt is under 1°. A big tilt is several degrees. A full circle is 360°. |
| **Signal** | A list of numbers over time. For example "the roll in every frame" is a signal. We can draw it as a wiggly line. |
| **Baseline** | The **slow, normal** part of a signal, for example a long curve in the road making the car lean for several seconds. Not a bump. |
| **Fast signal** | What is left after we take the baseline away: the **sudden jerks**. Bumps live here. |
| **Noise** | Little random shakes in the numbers that are not real. Like static on an old radio. |

---

## 3. What goes in and what comes out

**In:** one dashcam video file (for example `In/2026_0701_085853_F.mp4`).

**Out** (saved in an output folder):

| File | What it is |
|---|---|
| `poses.csv` | The roll, pitch and yaw we measured for every frame (a big table of numbers). |
| `events_lowpass.csv` / `events_kalman.csv` | The list of bumps found: time, how strong, which way, and whether pitch or roll caused it. |
| `tilt_lowpass.png` / `tilt_kalman.png` | A picture with graphs of everything, so you can see it. |
| `annotated_*.mp4` (optional) | Your video with numbers, a little graph, and a red **TILT EVENT** warning drawn on top. |
| `tracking_*.mp4` (optional) | A 3-part video: frame *k*, frame *k+1* with lines joining matching points, and the tilt-flagged video. |

---

## 4. Step 1: Measuring the tilt in every frame

This is the clever and hardest part. We only have a video, **no special sensor**, so we have to work out
how the camera moved just by looking at the pictures. This is called **visual odometry**
("odometry" = measuring how far you moved, "visual" = using your eyes/camera).

### 4.1 Think of it like this

Hold your hand in front of your face and tilt your head. The world appears to rotate.
If we can see **how the world moved between two pictures**, we can work out **how the camera must have moved**.

We do this for every pair of neighbouring frames:
frame 1 → frame 2, then frame 2 → frame 3, and so on.

### 4.2 The sub-steps, one by one

**a) Shrink the picture.**
We resize each frame to 640 pixels wide. Smaller pictures are quicker to study and we lose almost nothing.

**b) Hide the parts that do not help.** (called a *mask*)
- The **top 30%** is mostly sky. Sky is plain blue and has nothing to "grab onto".
- The **bottom 20%** shows the car's bonnet (hood) and writing like the speed and date. Those move *with* the car, so they would fool us into thinking nothing moved.

We only look at the middle band, where we can see road, walls and trees.

**c) Find "good spots" (called features).**
A good spot is something easy to recognise again, like the corner of a sign or the edge of a kerb.
The program picks up to 600 of them in every frame. A plain wall has no good spots. A sign does.

**d) Follow the spots to the next frame (called tracking, or optical flow).**
For each spot in frame 1 we ask: *where did you go in frame 2?*
Now we have pairs: "this corner was **here**, and now it is **there**".
In our 3-panel video these pairs are the **lines** drawn between the frames.

**e) Throw out the liars (called RANSAC).**
Some spots do not follow the camera's movement, for example **another car driving past**, or a spot we
tracked wrongly. If we trusted them, our answer would be wrong.

RANSAC is like a classroom vote. The program repeatedly guesses a movement using a few random spots,
then asks every other spot: *"Do you agree with this guess?"* The guess that most spots agree with wins.
The ones that agree are **inliers** (green lines in the video). The ones that disagree are **outliers**
(red lines).

**f) Work out the camera's rotation (called the essential matrix).**
Using the agreeing spots and the camera's **field of view** (how wide it sees, see below), a
maths recipe turns "spots moved like this" into "the camera rotated by this much".
That gives a tiny roll, pitch and yaw for this pair of frames, usually a fraction of a degree.

**g) Add them all up.**
Frame 2 turned 0.1° more than frame 1. Frame 3 turned 0.05° more than frame 2... We keep a running total.
That total, over time, is the roll and pitch signal. It goes into `poses.csv`.

### 4.3 The "field of view" setting

To turn "how far a spot moved on the screen" into degrees, the program needs to know
**how wide the camera sees** (field of view, FOV). Our default guess is **100°**.
Most dashcams are wider (120–140°). If the guess is wrong, **all our tilt numbers are a bit too big or too small**,
so it is best to put in the real value (`--fov` or `--fx`).

### 4.4 What if the car is stopped? (the "fallback")

Here is a problem we found on the real video. When the car is **almost stopped**, for example at a stop sign,
the picture hardly changes. The recipe in step f needs the car to *really move forward*, and it fails.
The program would say **"tracking lost"** and treat that frame as "no rotation". When tracking came
back, the numbers would suddenly jump, making **fake bumps**.

The fix: when the normal recipe fails, we use a simpler one, the **rotation-only fallback**.
It works like spinning on the spot: if the camera is not travelling anywhere, then everything we see only
**turns**, and we can measure that turn directly from how the whole picture shifted (a maths tool called a
*homography*). We only accept it if the turn in one frame is under 5° (a bigger turn is not believable).

On the real 10-minute video this fallback rescued about **6,300 of 18,000 frames** (about a third).

> **Correction (found later):** a check on the real video showed this fallback is **biased**. On frames it handled, the pitch drifts nose-up
> (about +35° in 30 s, against +1.2° from the normal method) and it makes jumpy steps that look like fake bumps. The likely reason is that a slowly
> *moving* car is not a *stationary* camera, and the fallback confuses forward motion with nose-up rotation. So the fallback removes the
> "tracking lost" gaps but adds its own error. Details and proposed fixes: `REAL_EXAMPLE_STEP_BY_STEP.md`, Part 9.

### 4.5 Why we call it "integrating" and why it drifts

Adding up many tiny numbers collects tiny mistakes too, like walking in a straight line with your eyes
closed: you slowly curve off course. This is called **drift**. After 10 minutes our pitch total can be
off by a huge amount (it reached 215° on the real video!). That is fine **for finding bumps**, because a
bump is a quick change, and drift is very slow. But it means **the raw pitch number is not the true tilt of the car.**
This is exactly why Step 2 exists.

---

## 5. Step 2: Separating "slow leaning" from "sudden bumps"

Now we have a wiggly line for roll and one for pitch. It mixes two things:

- **Slow stuff:** a long curve, a hill, drift. This is the **baseline**.
- **Fast stuff:** a pothole, a speed bump. This is what we want.

We make a smooth copy of the line that follows only the slow part. Then:

> **fast signal = original line − slow baseline**

Like taking a wavy ribbon, laying a smooth rope along its middle, and measuring how far the ribbon pokes away from the rope.

You can choose **one of two ways** to build the smooth rope.

### Option A: Low-pass filter ("lowpass")

A low-pass filter **lets slow changes pass and blocks quick ones**, like a tea strainer that lets the water through and keeps the leaves out.

- We use a standard kind called a **Butterworth** filter.
- The **cutoff** decides what counts as "slow". Ours is **0.5 Hz**, so anything that changes in about two seconds or more is baseline.
- We run it **forwards and then backwards** (called `filtfilt`), so the smooth line does not arrive late.
- Best for: finished videos you analyse afterwards (our case).

### Option B: Kalman filter ("kalman")

A Kalman filter is a **smart guesser**. In every frame it does two things:

1. **Predict:** "Roll was 1.0° and rising slowly, so it is probably about 1.1° now."
2. **Check:** it looks at the measurement. If the measurement is close, it trusts it. If the measurement is wildly different, it only half believes it.

It has two dials:
- **q (process noise)**: how fast we think the real tilt can change. Bigger q means it follows changes quickly.
- **r (measurement noise)**: how much we think the measurements shake. Bigger r means it smooths more.

The **surprise** (measurement minus prediction) is large exactly when something sudden happens.
Best for: live video, or data with gaps.

### Which one?

| | Low-pass | Kalman |
|---|---|---|
| Simple to understand | Yes | A bit harder |
| Works on live video | No (needs the whole video) | Yes |
| Handles missing frames | OK | Better |
| In our tests | 8 of 8 bumps, 0 false alarms | 8 of 8 bumps, 1 false alarm |

You can pick `lowpass`, `kalman` or `both` (runs each and compares).

---

## 6. Step 3: Deciding what counts as a bump

We now have a **fast signal** for roll and one for pitch. Most of it is small wobbles (noise).
A bump is a wobble that is **much bigger than usual**. But "bigger than usual" for *this* video, not a fixed number of degrees.

### 6.1 Measuring "how unusual" (the robust z-score)

1. Find the **typical level** (the middle value, called the *median*).
2. Find the **typical wobble size**. We use the **MAD** (median absolute deviation): for each point, how far from the middle? Then take the middle of those distances.
3. For every moment compute **z = (how far from the middle) ÷ (typical wobble size)**.

So **z = 4 means "4 times bigger than a normal wobble"**.

Why median and MAD, not the plain average? Bumps are the outliers (the odd ones out). A normal average gets pulled
around by them and gets fooled. The **median is stubborn**: a few huge bumps do not change it. That is why it is called *robust*.

### 6.2 The threshold (k)

If z is bigger than **k**, the moment is a candidate bump. Our default is **k = 4**.

| k | What happens |
|---|---|
| Small (2–3) | Catches tiny bumps, but also lots of false alarms |
| 4 | Our starting point |
| Large (6+) | Only the big jolts |

On the real 10-minute video: k=4 gave 97 events, k=6 gave 22, k=8 gave 7.

You can set **different thresholds for roll and pitch** (`--k-roll`, `--k-pitch`), because the two signals have different amounts of noise.
Left blank, both use `k`.

### 6.3 Picking one moment per bump

One bump makes a hill-shaped rise in the score, with many frames above the threshold.
We want to report **just the top of the hill** (a *peak*). We use a standard tool (`find_peaks`) and add a rule:
**two events must be at least 0.5 seconds apart** (`--min-gap`). If two peaks are closer, only the bigger one is kept.

### 6.4 Roll or pitch? (the "cause")

For each event we compare the roll score and the pitch score, and label the event by the **bigger one**:

- `cause=pitch`: the nose dipped or lifted (high pitch).
- `cause=roll`: the car leaned sideways.

---

## 7. Step 4: Checking that we are right (validation)

Finding bumps is no use if we cannot tell whether they are **real**. So the program can compare its answer to something we trust.
There are two things you may give it:

1. **IMU data.** Many dashcams have a tiny tilt sensor inside (accelerometer and gyroscope). That is real, measured tilt. We run the same detection on it and compare.
2. **Marked times.** A person watches the video and writes down the times of bumps they saw.

Matching rule: our event counts as correct if it is within **0.5 seconds** of a real one (`--tol`).
Each real bump can be matched only once.

We count:

| Name | Meaning |
|---|---|
| **TP** (true positive) | We said "bump" and there was one. Good. |
| **FP** (false positive) | We said "bump" but there was none. A false alarm. |
| **FN** (false negative) | There was a bump and we missed it. |
| **Precision** | Of all the bumps we announced, how many were real? (TP ÷ (TP+FP)) |
| **Recall** | Of all the real bumps, how many did we find? (TP ÷ (TP+FN)) |
| **F1** | One score mixing precision and recall. 1.0 is perfect. |

We also compare the *shape* of our fast signal and the IMU's with a **correlation** number: +1 means they move together exactly.

---

## 8. Step 5: The pictures and videos

### The graph (`tilt_*.png`)
Three stacked graphs, all sharing the same time axis:
1. The raw roll/pitch and the baseline.
2. The fast signal (baseline removed).
3. The z-score. The **red dashed line is k**. Anything above it is an event. Red vertical lines mark events; green dotted lines mark times a person marked.

### The annotated video (`annotated_*.mp4`)
Your video with:
- a text line: time, roll, pitch, z-score,
- a small scrolling graph (last 3 seconds) of roll (orange) and pitch (green),
- a red border and **TILT EVENT (PITCH)** or **(ROLL)** for about 0.4 seconds around each event,
- an orange "tracking lost" note on frames where we could not measure anything.

### The 3-panel tracking video (`tracking_*.mp4`)
- **Left:** frame *k*.
- **Middle:** frame *k+1*, with lines joining each spot to where it came from. Green = agreed (inlier), red = rejected. The title shows how many spots were tracked, accepted and rejected.
- **Right:** the tilt-flagged video as above.
- The darker bands at the top and bottom show the parts we ignore (sky, bonnet).

Because the car moves forward only a little between two frames, the spots barely move, so the lines look almost straight and flat. That is normal.

---

## 9. The whole process in one picture

```
 ┌────────────┐
 │ dashcam    │  30 pictures every second
 │ video      │
 └─────┬──────┘
       ▼
 STEP 1  Measure tilt in each frame
       │  shrink → ignore sky & bonnet → find good spots → follow them to the next frame
       │  → drop liars (RANSAC) → work out camera rotation → (fallback if car is stopped)
       │  → add up the tiny rotations
       ▼   roll(t), pitch(t)   saved in poses.csv
 STEP 2  Remove the slow leaning         ← you choose: Low-pass  or  Kalman
       ▼   fast roll(t), fast pitch(t)
 STEP 3  Find the sudden ones
       │  z-score (how unusual?) → above k? → keep the top of each hill → label roll/pitch
       ▼   list of events   saved in events_*.csv
 STEP 4  Check against IMU / marked times (optional)
       ▼   precision, recall, F1
 STEP 5  Draw graphs and videos
```

---

## 10. How to run it

**With the window (GUI):**
```
python3 tilt_gui.py
```
Choose the video, tick the options, press **Run**. Hover over a box to see a hint.

**From the command line:**
```
python3 tilt_pipeline.py In/2026_0701_085853_F.mp4 --out out --filter both
```
Useful extras:
```
--fov 120                  the camera's real field of view
--k 5                      be stricter
--k-roll 4 --k-pitch 6     different strictness for each
--save-video               also write the annotated video
--save-tracking-video      also write the 3-panel tracking video
--imu imu.csv --marks marks.txt   check against real data
--poses out/poses.csv      skip Step 1 (it is the slow part) and just try different filters
```

---

## 11. Default settings at a glance

| Setting | Default | What it does |
|---|---|---|
| Field of view | 100° | How wide the camera sees |
| Processing width | 640 px | Picture size we study |
| Ignore top / bottom | 30% / 20% | Skip sky and bonnet |
| Minimum good matches | 40 | Fewer than this and we give up on that frame |
| Low-pass cutoff | 0.5 Hz | What counts as "slow" |
| Kalman q / r | 2.0 / 0.3 | How fast it follows / how much it smooths |
| Threshold k | 4 | How unusual a wobble must be |
| Minimum gap | 0.5 s | Two events must be at least this far apart |
| Match tolerance | 0.5 s | How close to a real bump counts as right |

---

## 12. What this program cannot do (honest limits)

1. **It cannot find slow, steady tilts.** If the nose stays pointing up for several seconds (a hill, braking), the baseline filter treats it as "normal slow leaning" and removes it. It only finds sudden changes.
2. **The raw angle drifts.** Do not read the raw pitch as the true tilt of the car. Only the *quick changes* are trustworthy.
3. **Wrong field of view = wrong size.** Tilt numbers are scaled by the FOV guess.
4. **Stopped or slow car.** The fallback rescues those frames but is **biased** (it adds a nose-up drift and fake jumps, see the correction in 4.4). On our real video, many of the pitch events probably come from such stretches, so do not trust them until the fallback is fixed or the events are checked against real data.
5. **Fast shaking and blur.** Very sharp jolts blur the picture, and tracking can fail right when the bump happens.
6. **Rolling shutter.** Many cameras read the picture line by line, not all at once, so a sudden jolt can bend the picture slightly.
7. **Moving cars and people** can confuse the tracker. RANSAC removes most of them, but not always.
8. **Testing so far.** On a computer-made test video (with bumps we planted), it found **8 out of 8** with no false alarms. On the real video we have **no ground truth yet**, so we cannot say how many of the real events are true bumps.

---

## 13. Glossary (A to Z)

- **Baseline:** the slow, smooth part of a signal.
- **Correlation:** a number from −1 to +1 saying how closely two wiggly lines move together.
- **Cutoff:** the speed that divides "slow" from "fast" in a low-pass filter.
- **Drift:** small mistakes adding up over time until the total is far off.
- **Essential matrix:** a maths object that links how spots moved to how the camera moved.
- **Feature:** an easily recognised spot (corner, edge) in a picture.
- **FOV (field of view):** how wide the camera sees, in degrees.
- **fps:** frames per second.
- **Frame:** one still picture from a video.
- **Homography:** a maths object describing how a whole flat picture shifted. We use it for the stopped-car fallback.
- **IMU:** a small sensor that measures tilt and shaking.
- **Inlier / outlier:** a spot that agrees / disagrees with the camera's movement.
- **Kalman filter:** a smart "predict, then check" smoother.
- **MAD:** median absolute deviation, a stubborn measure of typical wobble size.
- **Mask:** the part of the picture we choose to look at (and the part we ignore).
- **Median:** the middle value when numbers are lined up in order.
- **Noise:** random small shakes in numbers that are not real.
- **Optical flow:** following spots from one frame to the next.
- **Peak:** the top of a hill in a graph.
- **Pitch:** nose up / nose down tilt.
- **RANSAC:** the "vote" method that throws out spots that disagree.
- **Robust:** hard to fool by a few extreme values.
- **Roll:** sideways tilt.
- **Signal:** numbers over time, drawn as a wiggly line.
- **Threshold:** a line; above it counts, below it does not.
- **Visual odometry:** working out how a camera moved just from its pictures.
- **Yaw:** turning left or right.
- **z-score:** how many "typical wobbles" away from normal something is.
