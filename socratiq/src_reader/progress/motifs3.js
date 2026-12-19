// Agentic systems. Each motif sits inside the shared chapter frame.
export const motifs3 = {
  '01_introduction'({c, paper, gold, ink, sky, shape, line, disc}) {
    line('M0 -10V-23', paper, 4);
    disc(c, 0, -23, 5, gold, ink, 3);
    shape('M-16 -12H16Q25 -12 25 -3V12Q25 21 16 21H-16Q-25 21 -25 12V-3Q-25 -12 -16 -12Z', sky);
    shape('M-11 -3H11A8 8 0 0 1 11 13H-11A8 8 0 0 1 -11 -3Z', ink);
    for (const x of [-8, 8]) disc(c, x, 5, 4, gold);
  },
  '02_foundation_model'({gold, paper, sky, shape}) {
    shape('M-26 11H26V23H-26Z', sky);
    shape('M-19 -5H19V7H-19Z', paper);
    shape('M0 -28L14 -9H-14Z', gold);
  },
  '03_test_time_compute'({c, ink, gold, paper, sky, line, disc, shape}) {
    line('M-6 -27H6M0 -27V-20', gold, 6);
    disc(c, 0, 4, 23, paper, ink, 3);
    disc(c, 0, 4, 17, sky, ink, 2);
    shape('M3 -12L-10 6H-2L-6 20L11 0H2Z', gold);
  },
  '04_context_engineering'({paper, gold, ink, sky, shape, line, detail}) {
    shape('M-25 -19H25V19H-25Z', paper);
    line('M-25 -8H25');
    if (detail) line('M-19 -13H-16M-11 -13H-8', ink, 3);
    shape('M-16 -2H-5V12H-16Z', sky);
    shape('M3 -2H16V12H3Z', gold);
  },
  '05_kv_cache'({paper, sky, gold, shape, line}) {
    for (const y of [-21, -5, 11]) {
      shape(`M-24 ${y}h45v12h-45Z`, y < 0 ? paper : sky);
      line(`M-18 ${y + 6}h6m7 0h6`);
    }
    shape('M15 -5L5 11H13L9 26L28 5H19L25 -5Z', gold);
  },
  '06_long_term_memory'({paper, gold, sky, shape, line}) {
    shape('M-21 -14H21V21H-21Z', sky);
    shape('M-25 -22H25V-10H-25Z', gold);
    shape('M-12 -2H12V10H-12Z', paper);
    line('M-5 4H5');
  },
  '07_tool_calling'({c, ink, sky, gold, shape, disc}) {
    shape('M3 -5Q0 -22 17 -24L10 -14L16 -8L26 -14Q26 3 10 3L-10 23Q-23 27 -22 13Z', gold);
    disc(c, -14, 16, 4, sky, ink, 2);
  },
  '08_sandboxes'({paper, sky, gold, shape, line}) {
    shape('M-25 -11L0 -25L25 -11V12L0 26L-25 12Z', sky);
    shape('M-25 -11L0 -25L25 -11L0 2Z', gold);
    shape('M0 2L25 -11V12L0 26Z', paper);
    line('M-12 -18L13 -5V4');
  },
  '09_security'({c, paper, ink, gold, shape, line, disc}) {
    line('M-14 0V-11A14 14 0 0 1 14 -11V0', ink, 11);
    line('M-14 0V-11A14 14 0 0 1 14 -11V0', paper, 6);
    shape('M-21 -5H21V22H-21Z', gold);
    disc(c, 0, 6, 6, ink);
    line('M0 8V15', ink, 5);
  },
  '10_agent_harness'({c, sky, paper, ink, gold, shape, line, disc}) {
    line('M-17 -19L0 1L17 -19M-17 19L0 1L17 19', paper, 7);
    for (const x of [-17, 17]) {
      for (const y of [-19, 19]) disc(c, x, y, 5, sky, ink, 2);
    }
    shape('M-11 -10H11V12H-11Z', gold);
    line('M-4 1H4', ink, 5);
  },
  '11_durable_execution'({c, sky, gold, paper, ink, line, shape, disc}) {
    line('M-15 23V-24', ink, 9);
    line('M-15 23V-24', paper, 4);
    shape('M-15 -21L24 -7L-15 8Z', gold);
    disc(c, -15, -24, 5, sky, ink, 2);
    line('M-24 23H-5', paper, 5);
  },
  '12_failure_recovery'({gold, paper, shape, line}) {
    shape('M-22 5L5 -22Q12 -29 21 -20Q30 -11 22 -4L-4 22Q-12 29 -21 20Q-30 11 -22 5Z', paper);
    shape('M-10 0L0 -10L10 0L0 10Z', gold);
    line('M-16 9L-9 16M9 -16L16 -9');
  },
  '13_evaluation'({gold, paper, ink, col, shape, line}) {
    shape('M-19 -22H19V24H-19Z', paper);
    shape('M-9 -27H9V-16H-9Z', gold);
    line('M-11 3L-3 11L11 -6', col, 6);
  },
  '14_agent_operations'({paper, sky, gold, shape, line, ink}) {
    shape('M-25 -18H25V15H-25Z', sky);
    line('M0 15V23M-12 23H12', paper, 5);
    line('M-19 2H-10L-4 -9L3 9L10 -2H19', ink, 6);
    line('M-19 2H-10L-4 -9L3 9L10 -2H19', gold, 3);
  },
  '15_trajectory_curation'({c, paper, sky, ink, gold, disc, line}) {
    line('M-17 17H10A9 9 0 0 0 10 -1H-10A9 9 0 0 1 -10 -19H17', paper, 5);
    disc(c, -17, 17, 7, sky, ink, 3);
    disc(c, 17, -19, 7, gold, ink, 3);
    disc(c, 0, -1, 5, gold, ink, 2);
  },
  '16_fine_tuning'({c, sky, ink, gold, paper, line, disc}) {
    for (const [x, y] of [[-17, 8], [0, -12], [17, 3]]) {
      line(`M${x} -22V22`, paper, 5);
      disc(c, x, y, 7, x ? sky : gold, ink, 3);
    }
  },
  '17_rlvr'({paper, gold, ink, shape, line}) {
    line('M-12 -17H-24Q-24 -3 -11 -2M12 -17H24Q24 -3 11 -2', paper, 6);
    shape('M-16 -22H16V-6C16 2 7 8 3 9V16H12V23H-12V16H-3V9C-7 8 -16 2 -16 -6Z', gold);
    line('M-8 -9L-2 -3L7 -14', ink, 4);
  },
  '18_multi_agent'({c, ink, sky, paper, gold, line, disc}) {
    line('M-18 11L0 -18L18 11Z', paper, 5);
    for (const [x, y] of [[-18, 11], [0, -18], [18, 11]]) {
      disc(c, x, y, 10, x ? sky : gold, ink, 3);
      disc(c, x - 3, y, 2, ink);
      disc(c, x + 3, y, 2, ink);
    }
  },
  '19_agent_economics'({c, paper, gold, ink, shape, line, disc}) {
    for (const y of [9, -2, -13]) {
      shape(`M-25 ${y}h31v11h-31Z`, paper);
    }
    disc(c, 10, 3, 17, gold, ink, 3);
    line('M10 -6L17 3L10 12L3 3Z', ink, 3);
  },
  '20_conclusion'({c, gold, ink, sky, paper, disc, line, shape}) {
    disc(c, 0, 0, 24, sky, ink, 3);
    line('M-23 0H23M0 -23Q-22 0 0 23M0 -23Q22 0 0 23', ink, 3);
    shape('M0 -27L7 -7L27 0L7 7L0 27L-7 7L-27 0L-7 -7Z', gold);
    disc(c, 0, 0, 5, paper, ink, 2);
  },
};
