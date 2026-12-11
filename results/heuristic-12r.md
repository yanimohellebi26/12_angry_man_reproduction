## Heuristic baseline, 12 deliberation rounds (200 runs, seeds 0-199)

- Runs: 200 (backend: heuristic)
- Verdicts: 0 not guilty, 1 guilty, 199 hung
- Mean not-guilty votes per round: [1.0, 1.04, 1.255, 1.65, 2.56, 3.63, 4.605, 4.98, 5.08, 5.12, 5.13, 5.075, 5.03] (film, per formal vote: [1, 2, 4, 6, 9, 11, 12])
- Mean switches to not guilty per round: [0.04, 0.215, 0.405, 0.935, 1.095, 1.05, 0.585, 0.39, 0.315, 0.32, 0.235, 0.21] (film: [1, 2, 2, 3, 2, 1])
- Mean switches back to guilty per round: [0.0, 0.0, 0.01, 0.025, 0.025, 0.075, 0.21, 0.29, 0.275, 0.31, 0.29, 0.255] (film: none)
- DTW distance to the film trajectory: 20.5 ± 6.322 (0 = same trajectory)
- Spearman, switching order vs film: 0.751 (defined in 199/200 runs)
- Runs reaching 6 not-guilty votes: 55%
- Rounds Juror 8 holds out in the minority: 9.83 (film: 3 formal votes)
- Pivotal arguments found (share of runs): knife 100%, train_noise 100%, old_man_timing 100%, eyesight 100%, alibi_stress 100%, threat_figure_of_speech 100%, wound_angle 100%
- Failed turns: 0.0%
