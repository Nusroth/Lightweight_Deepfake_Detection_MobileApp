# Notebook 08 — R01 recipe + self-blended fakes (SBI) vs R01

Same config, seed and augmentation as each source dataset's R01; 2 self-blended copies of every training real video added as fakes (lossless PNG, training split only). Model selection on validation AUC; temperature and threshold from validation; test scored once. ΔAUC = paired bootstrap on the same videos.

## S01_ffpp_sbi  (best epoch 12, T=1.038, threshold=0.5900)

| Evaluation | Condition | AUC R01 | AUC SBI | ΔAUC [95% CI] | Bal. acc R01 → SBI |
|---|---|---|---|---|---|
| in-domain (ffpp test) | clean (all frames) | 0.9848 | 0.9847 | -0.0001 [-0.0046, +0.0047] | 0.953 → 0.951 |
| cross-dataset (ffpp → celeb test) | clean (all frames) | 0.7869 | 0.8079 | +0.0210 [-0.0063, +0.0496] | 0.707 → 0.726 |
| in-domain (ffpp test) | Clean (16 fr) | 0.9845 | 0.9850 | +0.0005 [-0.0041, +0.0053] | 0.952 → 0.949 |
| in-domain (ffpp test) | WhatsApp-like (½ res + q50) (16 fr) | 0.9596 | 0.9585 | -0.0011 [-0.0098, +0.0078] | 0.892 → 0.868 |
| in-domain (ffpp test) | JPEG q30 (16 fr) | 0.9435 | 0.9370 | -0.0065 [-0.0186, +0.0056] | 0.795 → 0.804 |
| in-domain (ffpp test) | Quarter resolution (16 fr) | 0.9373 | 0.9413 | +0.0040 [-0.0087, +0.0176] | 0.839 → 0.856 |
| in-domain (ffpp test) | Blur σ=2 (16 fr) | 0.9235 | 0.9157 | -0.0078 [-0.0282, +0.0134] | 0.662 → 0.635 |
| cross-dataset (ffpp → celeb test) | Clean (16 fr) | 0.7874 | 0.8059 | +0.0185 [-0.0081, +0.0468] | 0.707 → 0.716 |
| cross-dataset (ffpp → celeb test) | WhatsApp-like (½ res + q50) (16 fr) | 0.7577 | 0.7735 | +0.0157 [-0.0158, +0.0473] | 0.608 → 0.649 |
| cross-dataset (ffpp → celeb test) | JPEG q30 (16 fr) | 0.7045 | 0.7326 | +0.0281 [-0.0070, +0.0634] | 0.531 → 0.578 |
| cross-dataset (ffpp → celeb test) | Quarter resolution (16 fr) | 0.7802 | 0.8079 | +0.0278 [-0.0012, +0.0570] | 0.703 → 0.736 |
| cross-dataset (ffpp → celeb test) | Blur σ=2 (16 fr) | 0.7083 | 0.7748 | +0.0665 [+0.0340, +0.1003] | 0.644 → 0.618 |

**Decision (rule fixed in Cell 2): keep R01 in the app (report SBI as a tested alternative)**

## S02_celeb_sbi  (best epoch 11, T=0.823, threshold=0.7800)

| Evaluation | Condition | AUC R01 | AUC SBI | ΔAUC [95% CI] | Bal. acc R01 → SBI |
|---|---|---|---|---|---|
| in-domain (celeb test) | clean (all frames) | 0.9971 | 0.9936 | -0.0035 [-0.0069, -0.0006] | 0.974 → 0.962 |
| cross-dataset (celeb → ffpp test) | clean (all frames) | 0.6231 | 0.7972 | +0.1741 [+0.1214, +0.2274] | 0.538 → 0.646 |
| in-domain (celeb test) | Clean (16 fr) | 0.9966 | 0.9932 | -0.0034 [-0.0068, -0.0006] | 0.972 → 0.952 |
| in-domain (celeb test) | WhatsApp-like (½ res + q50) (16 fr) | 0.9947 | 0.9900 | -0.0047 [-0.0094, -0.0007] | 0.957 → 0.926 |
| in-domain (celeb test) | JPEG q30 (16 fr) | 0.9917 | 0.9783 | -0.0134 [-0.0223, -0.0057] | 0.957 → 0.858 |
| in-domain (celeb test) | Quarter resolution (16 fr) | 0.9919 | 0.9792 | -0.0126 [-0.0210, -0.0053] | 0.951 → 0.936 |
| in-domain (celeb test) | Blur σ=2 (16 fr) | 0.9891 | 0.9648 | -0.0243 [-0.0387, -0.0123] | 0.949 → 0.837 |
| cross-dataset (celeb → ffpp test) | Clean (16 fr) | 0.6248 | 0.7965 | +0.1717 [+0.1202, +0.2255] | 0.538 → 0.646 |
| cross-dataset (celeb → ffpp test) | WhatsApp-like (½ res + q50) (16 fr) | 0.6193 | 0.7192 | +0.0999 [+0.0479, +0.1541] | 0.540 → 0.568 |
| cross-dataset (celeb → ffpp test) | JPEG q30 (16 fr) | 0.6105 | 0.6720 | +0.0615 [+0.0076, +0.1153] | 0.535 → 0.546 |
| cross-dataset (celeb → ffpp test) | Quarter resolution (16 fr) | 0.6263 | 0.7638 | +0.1375 [+0.0816, +0.1929] | 0.540 → 0.687 |
| cross-dataset (celeb → ffpp test) | Blur σ=2 (16 fr) | 0.6030 | 0.7470 | +0.1440 [+0.0882, +0.1995] | 0.552 → 0.637 |

**Decision (rule fixed in Cell 2): ADOPT for the app**
