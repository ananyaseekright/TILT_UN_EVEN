# One Real Moment, Followed Through Every Step (Low-Pass Filter)

We take **one real moment** from your video, **t = 313.03 s (frame 9391)**, and follow it all the way from
*two pictures* to *"this is a pitch event with z = 11.55"*. Every number below was produced by the program
on `In/2026_0701_085853_F.mp4` (low-pass filter, cutoff 0.5 Hz, default settings). You can re-check each calculation with a calculator.

```
 two frames ─▶ matched points ─▶ rotation matrix R ─▶ rotation vector ─▶ small angle steps
   (Part 2)       (Part 2)           (Part 2)            (Part 3)           (Part 3)
                                                                                │
                                                      running total ◀───────────┘
                                                       = RAW angle  (Part 4)
                                                            │
                          Butterworth low-pass filter (forward + backward)  (Part 5)
                                                            │
                                                         BASELINE
                                                            │
                                     FAST = RAW − BASELINE  (Part 6)
                                                            │
                           z = |FAST − median| / (1.4826 × MAD)  (Part 7)
                                                            │
                              z above k=4 and a peak?  →  EVENT, cause = pitch/roll  (Part 8)
```

---

## Part 1: The setup numbers

| Item | Value | How it comes about |
|---|---|---|
| Video size | 1920 × 1080, 30 frames per second | from the file |
| Processing size | **640 × 360** (scale 0.3333) | we shrink to 640 wide for speed |
| Field of view (FOV) | 100° (our default guess) | setting `--fov` |
| Focal length `f` | **268.51 pixels** | `f = (640/2) / tan(100°/2) = 320 / 1.19175 = 268.51` |
| Picture centre | (320, 180) | half of 640 and 360 |
| Rows we look at | **108 to 288** of 360 | ignore top 30% (sky) and bottom 20% (bonnet) |

The camera matrix we use is

```
      ┌ 268.51    0     320 ┐
 K =  │   0     268.51  180 │
      └   0       0      1  ┘
```

`f` is the link between **pixels on the screen** and **degrees in the real world**:
a turn of θ degrees moves the picture by about `f × tan(θ)` pixels. We use this in Part 9 to check ourselves.

---

## Part 2: From two pictures to a rotation matrix

Frame numbers: `i = round(313.03 × 30) = 9391`, so the pair is **frame 9390 → frame 9391**
(times 313.000 s → 313.033 s).

1. **Find good spots** in frame 9390 (inside the rows we keep): **283** corners.
2. **Follow them** into frame 9391 (optical flow): **275** were found again.
   The median distance they moved is only **1.02 px**. The car is rolling slowly.
3. **RANSAC "vote"** with the essential-matrix method: only **40** points survive all the checks.
   (We insist on at least 40, so this pair only just passes. That already tells us the car is hardly moving.)
4. The method returns the camera's rotation between the two frames, as a 3×3 **rotation matrix**:

```
      ┌  0.999996  −0.000145   0.002917 ┐
 R =  │  0.000144   1.000000   0.000279 │
      └ −0.002917  −0.000278   0.999996 ┘
```

An almost-identity matrix (ones on the diagonal, tiny numbers elsewhere) means *a very small rotation*.
The tiny numbers off the diagonal contain the angles.

---

## Part 3: From the matrix to roll and pitch steps

### 3a. Reading the angles out of the matrix (rotation vector)

For small rotations the three angles (in **radians**) can be read straight from the off-diagonal pairs:

```
rv_x = (R[3,2] − R[2,3]) / 2 = (−0.000278 − 0.000279) / 2 = −0.000279   ← turning about the sideways axis (pitch)
rv_y = (R[1,3] − R[3,1]) / 2 = ( 0.002917 + 0.002917) / 2 = +0.002917   ← turning about the vertical axis   (yaw)
rv_z = (R[2,1] − R[1,2]) / 2 = ( 0.000144 + 0.000145) / 2 = +0.000144   ← turning about the forward axis    (roll)
```

(The program uses OpenCV's `Rodrigues` function, which does the exact version of this.)

Radians to degrees: multiply by 180/π = 57.2958:

```
rv_x = −0.000279 × 57.2958 = −0.0160°
rv_y = +0.002917 × 57.2958 = +0.1671°
rv_z = +0.000144 × 57.2958 = +0.0083°
```

### 3b. Flip the sign

The matrix `R` says how the **points** moved. We want how the **camera** moved, which is the opposite (the inverse rotation, `Rᵀ`). So we negate:

| Angle | Formula | Result for this pair |
|---|---|---|
| **pitch step** (nose up is +) | `−rv_x` | **+0.0160°** |
| yaw step (not used for bumps) | `−rv_y` | −0.1671° |
| **roll step** (right side down is +) | `−rv_z` | **−0.0083°** |

These match what is stored in `poses.csv` for frame 9391: `d_pitch = +0.0160`, `d_roll = −0.0083`.

---

## Part 4: The RAW angle is a running total

The program starts with roll = pitch = 0 at frame 0 and **adds the step of every frame pair**:

```
raw[n] = raw[n−1] + step[n]
```

Real rows from `poses.csv`:

| frame | time (s) | roll step | raw roll (°) | pitch step | raw pitch (°) |
|---|---|---|---|---|---|
| 9387 | 312.900 | +0.0783 | −28.0766 | −0.0691 | 482.1131 |
| 9388 | 312.933 | −0.0975 | −28.1742 | +0.0218 | 482.1350 |
| 9389 | 312.967 | +0.0581 | −28.1161 | −0.0525 | 482.0825 |
| 9390 | 313.000 | −0.0553 | −28.1713 | −0.0553 | 482.0271 |
| **9391** | **313.033** | **−0.0083** | **−28.1796** | **+0.0160** | **482.0431** |

Check the last row:

```
raw pitch = 482.0271 + 0.0160  = 482.0431
raw roll  = −28.1713 + (−0.0083) = −28.1796
```

So **raw pitch 482.0431° is the sum of 9391 tiny steps.** It is *not* "the car is tilted 482°". Small mistakes in each step add up
(**drift**), which is why the raw number is so large. Only how it *changes* is meaningful. That is the job of the next steps.

---

## Part 5: The BASELINE (low-pass filter, 0.5 Hz)

We use a 2nd-order **Butterworth** low-pass filter. Its settings come from the cutoff and the frame rate:

```
Wn = cutoff / (fps / 2) = 0.5 / 15 = 0.03333
b = [0.002551, 0.005101, 0.002551]
a = [1.000000, −1.852146, 0.862349]
```

(They sum to the same total, so a steady value passes through unchanged: gain = Σb/Σa = 1.0000.)

### 5a. Forward pass (one step, by hand)

Each new filtered value `y` is made from the three latest raw values `x` and the two previous filtered values:

```
y[n] = b0·x[n] + b1·x[n−1] + b2·x[n−2] − a1·y[n−1] − a2·y[n−2]
```

At n = 9391 (using real values from the data):

```
x[n]   = 482.0431    x[n−1] = 482.0271    x[n−2] = 482.0825
y[n−1] = 482.0794    y[n−2] = 482.0816

0.002551 × 482.0431 =    1.22947
0.005101 × 482.0271 =    2.45885
0.002551 × 482.0825 =    1.22957
−(−1.852146) × 482.0794 = +892.88161
−( 0.862349) × 482.0816 = −415.72241
                          ─────────
y[n]                    =  482.0771
```

The forward pass gives **482.0771**, almost the raw value. A forward-only filter only knows the past, and so far the pitch has not moved.
It also reacts **late** to any change.

### 5b. Backward pass

To remove that lateness the program runs the same filter again on the **time-reversed** data (from the end of the video toward the start).
This second pass *knows the future*. Just after 313.03 s the raw pitch climbs from 482° to about 497°. The backward pass sees that rise coming,
so at 313.033 s it pulls the baseline up:

```
baseline(313.033 s) = 485.6255°
```

(Doing forward + backward by hand on all the data gives 485.6255, and the program's own function `filtfilt` also gives 485.6255.)

> **Why the baseline already rises before the jump:** forward-and-backward ("zero-phase") filtering has no time shift,
> so the smooth line starts bending *before* the sudden change. This is why the fast signal at 313.03 s is **negative**
> (raw is below the baseline) although the pitch has not jumped yet.

The roll goes through exactly the same filter: baseline roll = −28.7563°.

---

## Part 6: The FAST tilt

```
fast = raw − baseline

pitch:  482.0431 − 485.6255 = −3.5824°
roll:  −28.1796 − (−28.7563) = +0.5768°
```

---

## Part 7: The z-score ("how unusual is that?")

We need the normal wobble size of each channel, measured over **all 18,000 frames** of the video:

| | median of fast | MAD (median of \|fast − median\|) | σ = 1.4826 × MAD |
|---|---|---|---|
| pitch | 0.00170° | 0.20924° | **0.31022°** |
| roll | 0.00125° | 0.12147° | **0.18010°** |

```
z_pitch = |−3.5824 − 0.00170| / 0.31022 = 3.5841 / 0.31022 = 11.55
z_roll  = | 0.5768 − 0.00125| / 0.18010 = 0.5756 / 0.18010 =  3.20
```

So in terms of normal wobble, the pitch value is **11.6 times** normal, and the roll value is only **3.2 times** normal.

---

## Part 8: Is it an event? Which kind?

```
score = max(z_roll, z_pitch) = max(3.20, 11.55) = 11.55
```

1. **Threshold:** `11.55 > k = 4`, so the moment is a candidate.
2. **Peak test:** the scores of the frames around it are

   | frame | 9388 | 9389 | 9390 | **9391** | 9392 | 9393 | 9394 |
   |---|---|---|---|---|---|---|---|
   | score | 7.69 | 8.98 | 10.35 | **11.55** | 9.93 | 5.38 | 6.87 |

   Frame 9391 is the highest, and no other event is within 0.5 s (15 frames). So it is the top of the hill.
3. **Cause:** the pitch score is larger than the roll score, so `cause = pitch`.

The program writes: `t = 313.03 s, z = 11.6, roll = +0.58, pitch = −3.58, cause = pitch`.
The next event, 0.67 s later, is `t = 313.70 s, z = 9.7, cause = pitch`.

---

## Part 9: Does this number match the picture? (a sanity check)

We can test an angle against the pixels. If the camera really pitched by θ degrees in one frame, the points on the screen should shift
by about `f × tan(θ)` pixels vertically.

Look at the very next frames. The pair **frame 9392 → 9393** (313.067 s → 313.100 s) gives a pitch step of **+1.84°**.
That should shift the picture by

```
f × tan(1.84°) = 268.51 × 0.0321 = 8.6 pixels
```

But the points we tracked in that pair moved a **median of only 1.0 px** (average vertical shift −0.5 px). The picture hardly moved,
yet the program claims a pitch of 1.84°. **These two do not agree.**

Why? This pair did not use the normal method (essential matrix). Because the car was nearly stopped, the normal method failed
and the program used the **rotation-only fallback** that I added to stop "tracking lost". So I measured it across a whole stretch of the video:

### Test: 300 s to 330 s (899 frame pairs, 51% of them used the fallback)

| Method used | Frames | Mean pitch step per frame | Spread (std) | Total pitch added over 30 s |
|---|---|---|---|---|
| Normal (essential matrix) | 440 | +0.003° | 0.114° | **+1.2°** |
| Rotation-only fallback | 459 | +0.075° | 0.277° | **+34.6°** |

- The normal method adds up to almost nothing, as it should: a real road does not tilt the car 30° in 30 seconds.
- The fallback adds a steady **extra nose-up** of about +35° in 30 s, and its steps are about 2.4 times as jumpy.
  That is both a **drift** and a source of **fake sudden steps** (like the +1.84° one).

**Our best explanation (not yet proven):** when the car creeps forward over a flat road, the picture changes in a way that looks partly like
a rotation about the sideways axis. The fallback's maths cannot tell "moving forward" apart from "tipping the nose", so it records a small nose-up
rotation for every frame. It would be harmless for a truly stationary camera, but the car is moving slowly, not stopped.

### What this means for the example above

- The **calculation chain itself** (Parts 2 to 8) is done correctly and reproduces the program's numbers exactly.
- But the **input** to that chain is unreliable on frames the fallback handled. The 482° → 497° step around 313 s is built from fallback steps
  (+0.91°, +1.84°, +0.79° in the frames right after 313.033 s). So **the events at 313.03 s and 313.70 s are most likely artefacts, not real bumps.**
- The huge raw pitch numbers (hundreds of degrees) come mainly from this fallback bias.
- Many of the 82 pitch events found at `k = 4` on this video may be affected in the same way. I cannot say how many without further checking.

This also means my earlier statement that the fallback "fixed" the lost-tracking problem was too optimistic: it removed the *lost* frames but
introduced a different error on those frames.

### Options to fix it (not applied yet)

1. **Do not add any rotation on frames the normal method cannot solve** (treat them as "no rotation"). That removes the bias but brings back the
   gaps at stops, so bumps at a standstill would be missed.
2. **Measure rotation only from far-away points** (the upper part of the view: buildings, poles, trees). Far points barely move when the car creeps forward,
   so what moves them is almost purely rotation.
3. **Use a better method for the slow case:** estimate the full 3D motion with a scale prior (for example the road plane and camera height), or an IMU if the camera records one.

---

## Part 10: The whole chain for this moment, in one table

| Step | Input | Calculation | Result |
|---|---|---|---|
| 1. Pair | frames 9390 and 9391 | 283 corners, 275 tracked, 40 votes agree | matched points |
| 2. Rotation | matched points, K | essential matrix | `R` (almost identity) |
| 3. Angles | `R` | off-diagonal pairs ÷ 2, × 57.2958, change sign | pitch step +0.0160°, roll step −0.0083° |
| 4. Raw | 9390 earlier steps | running total | pitch 482.0431°, roll −28.1796° |
| 5. Baseline | raw signal | Butterworth 0.5 Hz, forward and backward | pitch 485.6255°, roll −28.7563° |
| 6. Fast | raw, baseline | subtract | pitch −3.5824°, roll +0.5768° |
| 7. z-score | fast, σ | `abs(fast − median) / σ` | pitch 11.55, roll 3.20 |
| 8. Event | z-scores | max, above 4, local peak | **event at 313.03 s, cause pitch** |
| 9. Sanity check | next pair | `f·tan(1.84°) = 8.6 px` vs 1.0 px measured | **mismatch: fallback frames are unreliable** |

*Note: the matching step uses a random vote, so a rerun can change the last decimal place of a step. The numbers above are from one run
and agree with the stored `poses.csv`.*
