# Notebook 09 — robustness, frame count, aggregation and stability

## Robustness (app setting: 16 frames, each model's validation threshold)

| Protocol | Condition | AUC [95% CI] | ΔAUC vs clean [95% CI] | Bal. acc | Verdicts changed |
|---|---|---|---|---|---|
| Celeb-DF strict (in-domain) | Clean | 0.997 [0.993, 0.999] | +0.000 [+0.000, +0.000] | 0.972 | 0.0% |
| Celeb-DF strict (in-domain) | JPEG q70 | 0.996 [0.992, 0.998] | -0.001 [-0.002, -0.000] | 0.962 | 0.8% |
| Celeb-DF strict (in-domain) | JPEG q50 | 0.995 [0.991, 0.998] | -0.002 [-0.003, -0.000] | 0.949 | 2.1% |
| Celeb-DF strict (in-domain) | JPEG q30 † | 0.992 [0.985, 0.997] | -0.005 [-0.010, -0.002] | 0.957 | 2.7% |
| Celeb-DF strict (in-domain) | Half resolution | 0.997 [0.994, 0.999] | +0.000 [-0.000, +0.001] | 0.969 | 1.0% |
| Celeb-DF strict (in-domain) | Quarter resolution † | 0.992 [0.985, 0.997] | -0.005 [-0.009, -0.002] | 0.951 | 2.9% |
| Celeb-DF strict (in-domain) | Blur σ=1 | 0.996 [0.993, 0.999] | -0.000 [-0.001, +0.000] | 0.967 | 0.6% |
| Celeb-DF strict (in-domain) | Blur σ=2 † | 0.989 [0.982, 0.995] | -0.008 [-0.012, -0.003] | 0.949 | 3.1% |
| Celeb-DF strict (in-domain) | Noise σ=5 | 0.992 [0.986, 0.997] | -0.005 [-0.009, -0.002] | 0.953 | 1.7% |
| Celeb-DF strict (in-domain) | Noise σ=10 † | 0.984 [0.976, 0.992] | -0.012 [-0.019, -0.006] | 0.938 | 4.2% |
| Celeb-DF strict (in-domain) | Under-exposed † | 0.991 [0.984, 0.997] | -0.006 [-0.012, -0.000] | 0.918 | 11.0% |
| Celeb-DF strict (in-domain) | WhatsApp-like (½ res + q50) | 0.995 [0.991, 0.998] | -0.002 [-0.004, -0.000] | 0.957 | 1.5% |
| FF++ (in-domain) | Clean | 0.984 [0.976, 0.991] | +0.000 [+0.000, +0.000] | 0.952 | 0.0% |
| FF++ (in-domain) | JPEG q70 | 0.977 [0.966, 0.986] | -0.008 [-0.012, -0.004] | 0.924 | 5.9% |
| FF++ (in-domain) | JPEG q50 | 0.967 [0.954, 0.979] | -0.017 [-0.024, -0.011] | 0.904 | 11.9% |
| FF++ (in-domain) | JPEG q30 † | 0.943 [0.925, 0.960] | -0.041 [-0.056, -0.028] | 0.795 | 30.1% |
| FF++ (in-domain) | Half resolution | 0.981 [0.971, 0.988] | -0.004 [-0.007, -0.002] | 0.942 | 2.6% |
| FF++ (in-domain) | Quarter resolution † | 0.937 [0.917, 0.955] | -0.047 [-0.063, -0.033] | 0.839 | 7.9% |
| FF++ (in-domain) | Blur σ=1 | 0.976 [0.966, 0.985] | -0.008 [-0.013, -0.004] | 0.926 | 2.3% |
| FF++ (in-domain) | Blur σ=2 † | 0.923 [0.900, 0.944] | -0.061 [-0.081, -0.044] | 0.662 | 14.4% |
| FF++ (in-domain) | Noise σ=5 | 0.963 [0.949, 0.976] | -0.021 [-0.032, -0.012] | 0.896 | 6.0% |
| FF++ (in-domain) | Noise σ=10 † | 0.905 [0.880, 0.930] | -0.079 [-0.102, -0.057] | 0.822 | 15.7% |
| FF++ (in-domain) | Under-exposed † | 0.968 [0.955, 0.979] | -0.016 [-0.026, -0.008] | 0.902 | 5.4% |
| FF++ (in-domain) | WhatsApp-like (½ res + q50) | 0.960 [0.945, 0.973] | -0.025 [-0.035, -0.016] | 0.892 | 13.9% |
| FF++ → Celeb-DF (cross-dataset) | Clean | 0.787 [0.745, 0.828] | +0.000 [+0.000, +0.000] | 0.707 | 0.0% |
| FF++ → Celeb-DF (cross-dataset) | JPEG q70 | 0.771 [0.727, 0.812] | -0.017 [-0.029, -0.004] | 0.653 | 17.2% |
| FF++ → Celeb-DF (cross-dataset) | JPEG q50 | 0.757 [0.712, 0.801] | -0.031 [-0.049, -0.013] | 0.611 | 28.4% |
| FF++ → Celeb-DF (cross-dataset) | JPEG q30 † | 0.704 [0.658, 0.750] | -0.083 [-0.111, -0.057] | 0.531 | 43.2% |
| FF++ → Celeb-DF (cross-dataset) | Half resolution | 0.785 [0.743, 0.826] | -0.003 [-0.010, +0.005] | 0.689 | 9.7% |
| FF++ → Celeb-DF (cross-dataset) | Quarter resolution † | 0.780 [0.736, 0.824] | -0.007 [-0.028, +0.014] | 0.703 | 13.7% |
| FF++ → Celeb-DF (cross-dataset) | Blur σ=1 | 0.777 [0.736, 0.820] | -0.010 [-0.021, +0.001] | 0.712 | 7.3% |
| FF++ → Celeb-DF (cross-dataset) | Blur σ=2 † | 0.708 [0.662, 0.757] | -0.079 [-0.107, -0.048] | 0.644 | 29.2% |
| FF++ → Celeb-DF (cross-dataset) | Noise σ=5 | 0.783 [0.739, 0.825] | -0.004 [-0.030, +0.022] | 0.715 | 16.4% |
| FF++ → Celeb-DF (cross-dataset) | Noise σ=10 † | 0.720 [0.672, 0.768] | -0.067 [-0.101, -0.031] | 0.691 | 20.7% |
| FF++ → Celeb-DF (cross-dataset) | Under-exposed † | 0.721 [0.670, 0.770] | -0.067 [-0.100, -0.035] | 0.678 | 24.3% |
| FF++ → Celeb-DF (cross-dataset) | WhatsApp-like (½ res + q50) | 0.758 [0.712, 0.802] | -0.030 [-0.049, -0.011] | 0.608 | 29.2% |

† harsher than the training augmentation.

## Frames per video × averaging rule (test AUC)

| model | frames | mean | median | trimmed10 | trimmed20 |
|---|---|---|---|---|---|
| celeb_strict_R01 | 1 | 0.972 | 0.972 | 0.972 | 0.972 |
| celeb_strict_R01 | 2 | 0.99 | 0.99 | 0.9787 | 0.9787 |
| celeb_strict_R01 | 4 | 0.9947 | 0.9946 | 0.9938 | 0.9938 |
| celeb_strict_R01 | 8 | 0.9962 | 0.9954 | 0.9962 | 0.9962 |
| celeb_strict_R01 | 16 | 0.9966 | 0.9925 | 0.9967 | 0.9964 |
| celeb_strict_R01 | 32 | 0.9971 | 0.9968 | 0.997 | 0.997 |
| ffpp_R01 | 1 | 0.9709 | 0.9709 | 0.9709 | 0.9709 |
| ffpp_R01 | 2 | 0.9805 | 0.9805 | 0.9771 | 0.9771 |
| ffpp_R01 | 4 | 0.9843 | 0.9833 | 0.9839 | 0.9839 |
| ffpp_R01 | 8 | 0.9827 | 0.9823 | 0.9829 | 0.9822 |
| ffpp_R01 | 16 | 0.9845 | 0.9844 | 0.9848 | 0.985 |
| ffpp_R01 | 32 | 0.9848 | 0.9853 | 0.9851 | 0.9852 |

## Random frame sampling — % of test videos whose verdict flips across runs

| Model | Frames | Flip rate | AUC mean ± sd |
|---|---|---|---|
| celeb_strict_R01 | 4 | 8.5% | 0.9953 ± 0.0014 |
| celeb_strict_R01 | 8 | 6.4% | 0.9964 ± 0.0007 |
| celeb_strict_R01 | 16 | 3.9% | 0.9969 ± 0.0003 |
| celeb_strict_R01 | 32 | 0.0% | 0.9971 ± 0.0000 |
| ffpp_R01 | 4 | 13.4% | 0.9816 ± 0.0016 |
| ffpp_R01 | 8 | 7.7% | 0.9834 ± 0.0010 |
| ffpp_R01 | 16 | 3.9% | 0.9845 ± 0.0005 |
| ffpp_R01 | 32 | 0.0% | 0.9848 ± 0.0000 |

App V2 samples fixed frame indices, so its verdict is identical on every run.

## Quality gating (rule chosen on validation)

| Model | Variant | Rule | Coverage | AUC | Bal. acc |
|---|---|---|---|---|---|
| celeb_strict_R01 | no gating | `{"det": 0.0, "px": 0.0, "sharp": 2.38}` | 100.0% | 0.9966 | 0.9716 |
| celeb_strict_R01 | gated (rule from val) | `{"det": 0.0, "px": 0.0, "sharp": 2.38}` | 100.0% | 0.9966 | 0.9716 |
| ffpp_R01 | no gating | `{"det": 0.0, "px": 0.0, "sharp": 1.82}` | 100.0% | 0.9845 | 0.9518 |
| ffpp_R01 | gated (rule from val) | `{"det": 0.9, "px": 0.0, "sharp": 1.82}` | 92.3% | 0.9846 | 0.9555 |