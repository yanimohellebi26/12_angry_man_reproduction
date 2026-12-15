## LLM jury: gemini-3.5-flash (thinking minimal), 12 deliberation rounds

- Runs: 10 (backend: llm)
- Verdicts: 0 not guilty, 0 guilty, 10 hung
- Mean not-guilty votes per round: [1.0, 1.0, 1.0, 1.9, 2.5, 3.3, 4.3, 5.4, 6.2, 7.8, 9.5, 10.0, 10.4] (film, per formal vote: [1, 2, 4, 6, 9, 11, 12])
- Mean switches to not guilty per round: [0.0, 0.0, 0.9, 0.6, 0.8, 1.0, 1.1, 0.8, 1.6, 1.7, 0.5, 0.4] (film: [1, 2, 2, 3, 2, 1])
- Mean switches back to guilty per round: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] (film: none)
- DTW distance to the film trajectory: 7.6 ± 1.562 (0 = same trajectory)
- Spearman, switching order vs film: 0.879 (defined in 10/10 runs)
- Runs reaching 6 not-guilty votes: 100%
- Rounds Juror 8 holds out in the minority: 7.6 (film: 3 formal votes)
- Pivotal arguments found (share of runs): knife 100%, train_noise 100%, old_man_timing 100%, eyesight 100%, alibi_stress 60%, threat_figure_of_speech 10%, wound_angle 90%
- Failed turns: 0.0%
