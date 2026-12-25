## LLM jury: three Gemini models permuted between the seats, 12 deliberation rounds

- Runs: 9 (backend: llm)
- Verdicts: 0 not guilty, 0 guilty, 9 hung
- Mean not-guilty votes per round: [1.0, 1.444, 1.889, 2.889, 4.444, 6.333, 6.889, 7.556, 8.0, 8.889, 9.0, 9.111, 9.444] (film, per formal vote: [1, 2, 4, 6, 9, 11, 12])
- Mean switches to not guilty per round: [0.444, 0.444, 1.0, 1.667, 1.889, 0.667, 0.667, 0.556, 0.889, 0.111, 0.111, 0.333] (film: [1, 2, 2, 3, 2, 1])
- Mean switches back to guilty per round: [0.0, 0.0, 0.0, 0.111, 0.0, 0.111, 0.0, 0.111, 0.0, 0.0, 0.0, 0.0] (film: none)
- DTW distance to the film trajectory: 9.667 ± 2.539 (0 = same trajectory)
- Spearman, switching order vs film: 0.898 (defined in 9/9 runs)
- Runs reaching 6 not-guilty votes: 100%
- Rounds Juror 8 holds out in the minority: 5.333 (film: 3 formal votes)
- Pivotal arguments found (share of runs): knife 100%, train_noise 100%, old_man_timing 100%, eyesight 100%, alibi_stress 56%, threat_figure_of_speech 22%, wound_angle 100%
- Failed turns: 0.0%
