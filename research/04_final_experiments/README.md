# deepfake_final_experiments — defense-week experiments

Your existing project (`deepfake_lightweight_v2/`) is only read; each notebook fingerprints it first and checks it
is unchanged at the end.

| Notebook | Question | Runtime | Outputs |
|---|---|---|---|
| `09_Robustness_and_Stability.ipynb` | How do the two app models hold up under WhatsApp-style compression, low resolution, blur, noise, dark video? How many frames / which average? How unstable are verdicts with random frame picking (old app)? Does quality gating help? | ~40–50 min, GPU helpful | `09_robustness/SUMMARY.md`, `tables/`, `figures/` |
| `08_SBI_Generalization.ipynb` | Does training with self-blended fakes (SBI) improve generalization to unseen datasets without hurting in-domain accuracy? | ~2 h per run (2 runs), GPU, resumable | `08_sbi/SUMMARY.md`, `tables/decision.csv`, `figures/` |

**Order:** start 09 now (short). Start 08 before sleeping; if time is short set `RUN_ORDER = ["S01_ffpp_sbi"]`
(FF++ → Celeb-DF is the generalization headline).

**Adoption rule for 08 (fixed before training):** a run replaces R01 in the app only if its cross-dataset ΔAUC CI is
above 0, in-domain AUC drops ≤ 0.005 and WhatsApp-like AUC drops ≤ 0.01. Otherwise it is reported as a tested
alternative.

Disk: 08 writes ~20 GB of crops and self-blended PNGs to the Colab runtime (not to Drive).
