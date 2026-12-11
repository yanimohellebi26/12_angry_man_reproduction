## Heuristic baseline, 3 deliberation rounds (200 runs, seeds 0-199)

- Runs: 200 (backend: heuristic)
- Verdicts: 0 not guilty, 0 guilty, 200 hung
- Mean not-guilty votes per round: [1.0, 1.04, 1.255, 1.65] (film, per formal vote: [1, 2, 4, 6, 9, 11, 12])
- Mean switches to not guilty per round: [0.04, 0.215, 0.405] (film: [1, 2, 2, 3, 2, 1])
- Mean switches back to guilty per round: [0.0, 0.0, 0.01] (film: none)
- DTW distance to the film trajectory: 34.26 ± 4.205 (0 = same trajectory)
- Spearman, switching order vs film: 0.651 (defined in 102/200 runs)
- Runs reaching 6 not-guilty votes: 0%
- Rounds Juror 8 holds out in the minority: 3.995 (film: 3 formal votes)
- Pivotal arguments found (share of runs): knife 59%, train_noise 50%, old_man_timing 54%, eyesight 55%, alibi_stress 57%, threat_figure_of_speech 59%, wound_angle 60%
- Failed turns: 0.0%
