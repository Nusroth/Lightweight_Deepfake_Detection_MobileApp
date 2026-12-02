# Multi-stream extension (notebook 07) — results

Stream classifiers: logreg; frames per video for forensic streams: 16; QUICK=True (training videos per class for streams: 1000).
Protocol: streams fitted on source train, fusion weights + threshold on source validation, target test evaluated once. ΔAUC uses a paired bootstrap on the same test videos.

## Celeb-DF strict (in-domain)

| Variant | AUC [95% CI] | Bal. acc | ΔAUC vs CNN [95% CI] |
|---|---|---|---|
| RGB CNN (existing R01) | 0.997 [0.994, 0.999] | 0.974 | — |
| High-pass only | 0.664 [0.612, 0.713] | 0.623 | -0.333 [-0.385, -0.285] |
| Noise + FFT only | 0.713 [0.664, 0.757] | 0.619 | -0.285 [-0.333, -0.240] |
| Temporal only | 0.615 [0.567, 0.668] | 0.578 | -0.382 [-0.430, -0.329] |
| All forensic only | 0.797 [0.752, 0.838] | 0.722 | -0.200 [-0.245, -0.160] |
| Optical flow only | 0.752 [0.707, 0.795] | 0.685 | -0.245 [-0.289, -0.202] |
| CNN + High-pass (stacked) | 0.997 [0.994, 0.999] | 0.977 | -0.000 [-0.000, +0.000] |
| CNN + High-pass (equal weight) | 0.967 [0.952, 0.979] | 0.886 | -0.030 [-0.044, -0.019] |
| CNN + Noise + FFT (stacked) | 0.997 [0.994, 0.999] | 0.977 | +0.000 [-0.000, +0.000] |
| CNN + Noise + FFT (equal weight) | 0.974 [0.962, 0.985] | 0.934 | -0.023 [-0.034, -0.013] |
| CNN + Temporal (stacked) | 0.997 [0.994, 0.999] | 0.977 | +0.000 [+0.000, +0.000] |
| CNN + Temporal (equal weight) | 0.959 [0.940, 0.975] | 0.923 | -0.038 [-0.056, -0.023] |
| CNN + Optical flow (stacked) | 0.997 [0.994, 0.999] | 0.977 | +0.000 [-0.000, +0.000] |
| CNN + Optical flow (equal weight) | 0.969 [0.954, 0.982] | 0.930 | -0.028 [-0.042, -0.016] |
| CNN + all forensic (stacked) | 0.997 [0.994, 0.999] | 0.977 | +0.000 [-0.000, +0.000] |
| CNN + all forensic (equal weight) | 0.885 [0.854, 0.913] | 0.809 | -0.112 [-0.142, -0.086] |
| CNN + all forensic + flow (stacked) | 0.997 [0.994, 0.999] | 0.977 | +0.000 [-0.000, +0.000] |
| CNN + all forensic + flow (equal weight) | 0.893 [0.863, 0.920] | 0.815 | -0.104 [-0.133, -0.078] |

## FF++ → Celeb-DF (cross-dataset)

| Variant | AUC [95% CI] | Bal. acc | ΔAUC vs CNN [95% CI] |
|---|---|---|---|
| RGB CNN (existing R01) | 0.787 [0.744, 0.826] | 0.707 | — |
| High-pass only | 0.600 [0.546, 0.649] | 0.570 | -0.187 [-0.241, -0.139] |
| Noise + FFT only | 0.657 [0.603, 0.704] | 0.589 | -0.130 [-0.183, -0.078] |
| Temporal only | 0.595 [0.542, 0.647] | 0.509 | -0.192 [-0.252, -0.134] |
| All forensic only | 0.630 [0.579, 0.677] | 0.587 | -0.157 [-0.208, -0.108] |
| Optical flow only | 0.690 [0.638, 0.737] | 0.628 | -0.097 [-0.163, -0.030] |
| CNN + High-pass (stacked) | 0.786 [0.743, 0.824] | 0.703 | -0.001 [-0.002, +0.000] |
| CNN + High-pass (equal weight) | 0.692 [0.641, 0.740] | 0.652 | -0.095 [-0.130, -0.062] |
| CNN + Noise + FFT (stacked) | 0.785 [0.742, 0.823] | 0.706 | -0.002 [-0.006, +0.002] |
| CNN + Noise + FFT (equal weight) | 0.752 [0.706, 0.794] | 0.671 | -0.035 [-0.064, -0.006] |
| CNN + Temporal (stacked) | 0.787 [0.744, 0.826] | 0.700 | +0.000 [-0.000, +0.000] |
| CNN + Temporal (equal weight) | 0.746 [0.700, 0.790] | 0.644 | -0.041 [-0.069, -0.013] |
| CNN + Optical flow (stacked) | 0.791 [0.748, 0.829] | 0.707 | +0.004 [+0.002, +0.006] |
| CNN + Optical flow (equal weight) | 0.777 [0.732, 0.817] | 0.714 | -0.010 [-0.062, +0.042] |
| CNN + all forensic (stacked) | 0.787 [0.744, 0.826] | 0.703 | +0.000 [-0.001, +0.001] |
| CNN + all forensic (equal weight) | 0.681 [0.630, 0.728] | 0.640 | -0.106 [-0.148, -0.067] |
| CNN + all forensic (re-weighted on target val*) | 0.786 [0.742, 0.825] | 0.698 | -0.001 [-0.006, +0.003] |
| CNN + all forensic + flow (stacked) | 0.790 [0.748, 0.829] | 0.703 | +0.004 [+0.002, +0.006] |
| CNN + all forensic + flow (equal weight) | 0.765 [0.719, 0.806] | 0.695 | -0.022 [-0.065, +0.023] |
| CNN + all forensic + flow (re-weighted on target val*) | 0.802 [0.760, 0.840] | 0.707 | +0.015 [+0.007, +0.023] |

## FF++ (in-domain)

| Variant | AUC [95% CI] | Bal. acc | ΔAUC vs CNN [95% CI] |
|---|---|---|---|
| RGB CNN (existing R01) | 0.985 [0.976, 0.992] | 0.953 | — |
| High-pass only | 0.681 [0.630, 0.728] | 0.616 | -0.304 [-0.354, -0.258] |
| Noise + FFT only | 0.696 [0.646, 0.744] | 0.628 | -0.289 [-0.338, -0.242] |
| Temporal only | 0.651 [0.603, 0.700] | 0.607 | -0.334 [-0.382, -0.286] |
| All forensic only | 0.724 [0.679, 0.768] | 0.632 | -0.261 [-0.304, -0.217] |
| CNN + High-pass (stacked) | 0.985 [0.977, 0.992] | 0.952 | +0.000 [-0.000, +0.000] |
| CNN + High-pass (equal weight) | 0.949 [0.930, 0.965] | 0.870 | -0.036 [-0.052, -0.022] |
| CNN + Noise + FFT (stacked) | 0.985 [0.977, 0.992] | 0.954 | +0.001 [-0.000, +0.002] |
| CNN + Noise + FFT (equal weight) | 0.945 [0.924, 0.963] | 0.894 | -0.040 [-0.057, -0.025] |
| CNN + Temporal (stacked) | 0.985 [0.977, 0.992] | 0.949 | +0.000 [-0.000, +0.000] |
| CNN + Temporal (equal weight) | 0.959 [0.944, 0.972] | 0.901 | -0.026 [-0.039, -0.014] |
| CNN + all forensic (stacked) | 0.985 [0.977, 0.992] | 0.951 | +0.000 [-0.000, +0.000] |
| CNN + all forensic (equal weight) | 0.882 [0.854, 0.909] | 0.773 | -0.103 [-0.129, -0.077] |

\* re-weighted on target validation uses labelled target videos: a diagnostic of how much transferable
signal the streams carry, not a zero-shot result.
