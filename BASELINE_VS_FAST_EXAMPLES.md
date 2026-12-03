# Baseline vs Fast Tilt: Worked Examples With Maths

This page shows, with real numbers and timestamps, **what the "baseline" is, what the "fast tilt" is,
and how the program tells a bump from a slow lean.** Every calculation can be done by hand with a calculator.

> **One sentence to remember:**
> `raw angle = baseline (slow, smooth part) + fast tilt (sudden part)`
> so `fast tilt = raw angle − baseline`. The program looks for bumps **only in the fast tilt.**

Angles are in degrees (°). Roll > 0 means the right side is down. Pitch > 0 means the nose is up.

---

## Part 1: A tiny example you can do by hand

Pretend we measured roll every 0.2 seconds. The car is slowly leaning more and more, by exactly **1° per second**
(like going round a long curve). At **t = 0.8 s** a wheel hits a small bump that adds an extra **+1.8°** for just that moment.

| time t (s) | 0.0 | 0.2 | 0.4 | 0.6 | **0.8** | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|---|---|---|---|
| slow lean (1°/s × t) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
| bump added | 0 | 0 | 0 | 0 | **+1.8** | 0 | 0 | 0 | 0 |
| **raw roll (what we measure)** | 0.0 | 0.2 | 0.4 | 0.6 | **2.6** | 1.0 | 1.2 | 1.4 | 1.6 |

We can only see the last row. The program must pull the first two rows apart again.

### 1a. Build the baseline with a moving average

The simplest "smooth line" is a **moving average**: at each time, average the 5 nearest raw values (2 before, itself, 2 after).
(The real program uses a Butterworth filter, see Part 3, but the idea is the same.)

At **t = 0.8 s**: the five values are 0.4, 0.6, 2.6, 1.0, 1.2

```
baseline(0.8) = (0.4 + 0.6 + 2.6 + 1.0 + 1.2) / 5 = 5.8 / 5 = 1.16
fast(0.8)     = raw − baseline = 2.6 − 1.16 = +1.44
```

At **t = 0.6 s**: values 0.2, 0.4, 0.6, 2.6, 1.0

```
baseline(0.6) = 4.8 / 5 = 0.96
fast(0.6)     = 0.6 − 0.96 = −0.36
```

Doing the same for every time we can (the edges lack neighbours):

| time t (s) | 0.4 | 0.6 | **0.8** | 1.0 | 1.2 |
|---|---|---|---|---|---|
| raw | 0.4 | 0.6 | **2.6** | 1.0 | 1.2 |
| baseline | 0.76 | 0.96 | **1.16** | 1.36 | 1.56 |
| **fast = raw − baseline** | −0.36 | −0.36 | **+1.44** | −0.36 | −0.36 |

### 1b. What we learn

- The **slow lean** (a straight line) went **completely into the baseline**: the average of a straight line is the same straight line, so it cancels out of the fast signal. Nothing is left from it.
- The **bump** stays in the fast signal as a big spike: **+1.44** (most of the real +1.8).
- A little of the bump "leaked" into the baseline (it raised the average a bit), which is why the neighbours show a small **−0.36**. That is normal. The rule is: spike × (1 − 1/5) = 1.8 × 0.8 = 1.44, and each of the 4 neighbours gets −1.8 / 5 = −0.36.

So **bump = big jump in the fast signal. Slow lean = nothing in the fast signal.**

---

## Part 2: Is +1.44 big enough? The z-score by hand

A fast value of 1.44 only means something compared to the **normal wobble** of the rest of the drive.
Here is a short made-up list of fast values, one per 0.2 s from t = 10.0 s:

| t (s) | 10.0 | 10.2 | 10.4 | 10.6 | 10.8 | 11.0 | **11.2** | 11.4 | 11.6 |
|---|---|---|---|---|---|---|---|---|---|
| fast tilt (°) | −0.1 | 0.2 | −0.2 | 0.1 | 0.0 | −0.1 | **1.5** | 0.2 | −0.3 |

### Robust z-score (what the program uses)

1. Line the numbers up in order: −0.3, −0.2, −0.1, −0.1, **0.0**, 0.1, 0.2, 0.2, 1.5 → the middle one (**median**) is **0.0**.
2. Distance of each value from the median (ignore the minus signs), in order: 0.0, 0.1, 0.1, 0.1, **0.2**, 0.2, 0.2, 0.3, 1.5 → the middle of these (**MAD**) is **0.2**.
3. Typical wobble size: `σ = 1.4826 × MAD = 1.4826 × 0.2 = 0.2965 ≈ 0.30°`
   (the factor 1.4826 just makes MAD comparable to the usual "standard deviation".)
4. z-score of the spike at 11.2 s:

```
z = (1.5 − 0.0) / 0.30 = 5.06
```

With the threshold **k = 4**: 5.06 > 4, so **t = 11.2 s is flagged as a bump.**

### Why not just use the ordinary average and standard deviation?

Try it: mean = 1.3 / 9 = 0.144, and the standard deviation = 0.506 (the big spike itself makes the "normal wobble" look huge):

```
z_ordinary = (1.5 − 0.144) / 0.506 = 2.68   →  below 4, the bump is MISSED
```

The spike **fooled** the ordinary method into thinking big wobbles are normal. The median and MAD are not fooled
by one or two extreme values, which is why the program uses them.

---

## Part 3: The real filters in numbers

### 3a. Low-pass filter, the intuition (first-order version)

The real program uses a *2nd-order Butterworth* filter with **cutoff 0.5 Hz**, run forwards and backwards.
The easiest way to feel what it does is the one-line version "move the baseline a small step toward each new measurement":

```
baseline_new = α × raw + (1 − α) × baseline_old
α = dt / (RC + dt),   RC = 1 / (2π × cutoff)
```

With 30 frames per second (dt = 1/30 = 0.0333 s) and cutoff 0.5 Hz:

```
RC = 1 / (2π × 0.5) = 0.318 s
α  = 0.0333 / (0.318 + 0.0333) = 0.0948      (about 9.5%)
```

So each frame the baseline only moves **9.5% of the way** toward the newest number.
Suppose the baseline is 0° and one frame suddenly reads 1.6°:

```
baseline_new = 0.0948 × 1.6 + 0.9052 × 0 = 0.15
fast         = 1.6 − 0.15 = 1.45         ← the sudden jerk is almost entirely kept as "fast"
```

But if the reading **stays** at 1.6° for a few seconds, the baseline keeps creeping toward 1.6 (9.5% of the gap, every frame)
and after about 1 second it has nearly caught up. The fast signal falls back to ≈ 0.
**That is how a slow or lasting change disappears into the baseline.**

### 3b. Kalman filter, one step by hand

The Kalman filter guesses the angle, then corrects the guess by the measurement. Our settings are
`q = 2.0` (how fast the angle may change) and `r = 0.3` (how noisy a measurement is).

One illustrative step (starting guess: angle 0°, not changing; starting uncertainty 0.1):

```
Predicted angle = 0.00
Measurement     = 0.50
Surprise (residual) = 0.50 − 0.00 = 0.50

Uncertainty of the surprise  S = 0.19         (about 0.1 from the guess + r² = 0.09 from the measurement)
Trust in the measurement     K = 0.527        (the "Kalman gain": about 53%)

New angle estimate (baseline) = 0.00 + 0.527 × 0.50 = 0.263
fast tilt = measurement − baseline = 0.50 − 0.263 = 0.237
```

- **Higher r** (noisy measurements): K gets smaller, the baseline moves less, and the baseline is smoother.
- **Higher q** (the angle may change quickly): K gets bigger, the baseline follows the measurement more closely, and less is left as fast tilt.

---

## Part 4: Real examples from your video

These numbers were computed by the program on `In/2026_0701_085853_F.mp4` (output folder `out_fixed`,
low-pass filter, cutoff 0.5 Hz).
Whole-drive noise level of the fast pitch signal: **median = 0.0017°, σ = 1.4826 × MAD = 0.3102°**.

> **About the big raw numbers.** The raw pitch here reads hundreds of degrees (for example 482°).
> That is **not** the real tilt of the car. It is the running total of tiny rotations, which has **drifted** over minutes
> (see `HOW_IT_WORKS.md`, section 4.5). Only the changes matter, and the baseline soaks up the drift.

### Example A: a sudden event around 313 s

| time (s) | raw pitch (°) | baseline (°) | fast = raw − baseline (°) | z = \|fast − 0.0017\| / 0.3102 | event? |
|---|---|---|---|---|---|
| 311.00 | 482.691 | 483.120 | −0.429 | 1.4 | no |
| 311.50 | 482.935 | 482.702 | +0.233 | 0.7 | no |
| 312.00 | 482.499 | 482.019 | +0.480 | 1.5 | no |
| 312.50 | 481.929 | 481.986 | −0.057 | 0.2 | no |
| 312.90 | 482.113 | 484.196 | −2.083 | 6.7 | above 4 |
| 312.97 | 482.082 | 484.866 | −2.784 | 9.0 | above 4 |
| **313.03** | **482.043** | **485.625** | **−3.582** | **11.6** | **yes, the peak** |
| 313.10 | 484.798 | 486.466 | −1.668 | 5.4 | above 4 |
| 313.30 | 489.807 | 489.312 | +0.494 | 1.6 | no |
| 313.50 | 494.075 | 492.222 | +1.853 | 6.0 | above 4 |
| **313.70** | **497.708** | **494.696** | **+3.012** | **9.7** | **yes, the peak** |
| 314.00 | 497.250 | 497.048 | +0.202 | 0.6 | no |
| 315.00 | 497.388 | 497.731 | −0.343 | 1.1 | no |
| 316.00 | 497.719 | 497.720 | −0.001 | 0.0 | no |

Check the peak by hand:

```
fast(313.03) = 482.043 − 485.625 = −3.582
z            = |−3.582 − 0.0017| / 0.3102 = 3.584 / 0.3102 = 11.55 ≈ 11.6   →  11.6 > 4, event!
```

What the table shows:
- Before 312.5 s the fast signal is small (z below 2). The car is just wobbling normally.
- At 313.03 s and again at 313.70 s there are two peaks in a row, one in each direction. The program reports both (they are more than 0.5 s apart).
- By 314 s the baseline has caught up with the raw value and the fast signal is back near 0. **That is the baseline doing its job.**

> **A warning about this one.** The raw pitch goes from about **482°** before the event to about **497.7°** after it and *stays* there.
> A real bump normally goes up and back down, so this is a lasting **step**. We checked: the frames right after 313.03 s were handled by the
> rotation-only fallback, which turned out to be biased (see `REAL_EXAMPLE_STEP_BY_STEP.md`, Part 9). The tracked points moved only about 1 px
> where a real +1.84° pitch would move them about 8.6 px. So **this event is most likely a measurement artefact, not a real bump.**
> The baseline/fast/z-score maths in this page is still correct; the input angles on fallback frames are what is unreliable.

### Example B: a slow change that the program deliberately ignores (390 to 400 s)

| time (s) | raw pitch (°) | baseline (°) | fast (°) | z |
|---|---|---|---|---|
| 390.00 | 739.084 | 739.436 | −0.352 | 1.1 |
| 392.00 | 752.389 | 753.250 | −0.861 | 2.8 |
| 394.00 | 762.462 | 762.281 | +0.181 | 0.6 |
| 396.00 | 764.109 | 764.013 | +0.096 | 0.3 |
| 398.00 | 766.099 | 765.743 | +0.356 | 1.1 |
| 400.00 | 767.078 | 767.178 | −0.100 | 0.3 |

In 10 seconds the **raw pitch changes by about 28°** (739 → 767), but the **fast tilt never goes above 0.9°** (z never above 2.8).
So this stretch gives **no events.** The 28° change is all in the baseline.

Is that a good thing or a bad thing? It depends what the 28° is:
- If it is mostly **drift**, or a slow turn or hill, then ignoring it is correct.
- If part of it is a **real, slow pitch tilt** (the effect you noticed: tilt without a sharp peak), then the program **misses it by design**,
  because anything slower than about 2 seconds is called "baseline".

---

## Part 5: Putting it all together (side by side)

| | **Baseline** | **Fast tilt** |
|---|---|---|
| Meaning | The slow, smooth part of the angle | The sudden, quick part of the angle |
| Looks like | A gentle curve that follows the road | Sharp spikes and wiggles around zero |
| Caused by | Long curves, hills, braking, **drift** | Bumps, potholes, speed humps, shaking |
| Time scale | Longer than about 2 s (cutoff 0.5 Hz) | Shorter than about 2 s |
| How we get it | Low-pass filter or Kalman filter | `raw − baseline` |
| Example (Part 4A) | 482° → 497°, creeping up over a few seconds | −3.58° at 313.03 s, +3.01° at 313.70 s |
| Does the program look for events here? | **No** | **Yes** (z-score above k) |
| What it can miss | Real tilt that is slow and steady | Bumps smaller than about 4σ |

### The whole calculation chain for one moment (t = 313.03 s)

```
1. Measure:        raw pitch                   = 482.043°
2. Smooth:         baseline (low-pass 0.5 Hz)  = 485.625°
3. Subtract:       fast = 482.043 − 485.625    = −3.582°
4. Noise level:    σ = 1.4826 × MAD            = 0.3102°
5. Score:          z = |−3.582 − 0.0017| / 0.3102 = 11.6
6. Compare:        11.6 > k (= 4)              → candidate
7. Peak test:      highest in its neighbourhood, ≥ 0.5 s from other events → EVENT
8. Cause label:    pitch score (11.6) > roll score  → cause = pitch
```

---

## Part 6: Try it yourself

1. Open `out_fixed/tilt_lowpass.png`. The top graph shows raw and baseline. The middle graph shows the fast tilt. The bottom graph shows the z-score, and the red dashed line is `k`.
2. Look at the time 313 s on all three graphs. You should see the baseline lagging behind the raw line, a big spike in the middle graph, and the z-score crossing the red line.
3. In `tilt_gui.py` change **Cutoff (Hz)**: a **lower** cutoff (such as 0.1) makes the baseline stiffer, so more of the slow change stays in the fast signal. A **higher** cutoff (such as 2) lets the baseline follow quickly, so bumps shrink in the fast signal.
4. Change **Z threshold k** and watch how many events appear (on this video: k = 4 gave 97, k = 6 gave 22, k = 8 gave 7).
