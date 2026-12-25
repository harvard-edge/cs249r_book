// Physical AI. Use a distinct silhouette for each part of the control loop.
export const motifs4 = {
  '01_boundary'({c, ink, paper, gold, sky, line, shape, disc}) {
    line('M0 -26V-12M0 12V26', paper, 5);
    shape('M-19 -5H9V-14L26 0L9 14V5H-19Z', gold);
    disc(c, -20, 0, 8, sky, ink, 3);
  },
  '02_body'({c, ink, paper, gold, sky, line, shape, disc}) {
    shape('M-25 22L-19 -14L-13 -18L12 -11L10 -1L-10 -6L-9 22Z', gold);
    shape('M-27 22V15H-4V22Z', paper);
    disc(c, -14, -12, 8, sky, ink, 3);
    line('M10 -5L21 -5L26 2M10 -5L10 6L17 10', ink, 8);
    line('M10 -5L21 -5L26 2M10 -5L10 6L17 10', paper, 3);
  },
  '03_brain'({c, ink, paper, gold, sky, line, shape, disc}) {
    line('M0 -18V-24M-26 -6V7M26 -6V7', paper, 5);
    disc(c, 0, -24, 5, gold, ink, 3);
    shape('M-22 -16H22V17H-22Z', sky);
    shape('M-16 -9H16V5H-16Z', ink);
    for (const x of [-8, 8]) disc(c, x, -2, 4, gold);
    line('M-5 11H5', ink);
  },
  '04_nervous'({ink, paper, gold, line}) {
    const signal = 'M-28 2H-16L-7 -21L3 22L12 -7L17 2H28';
    line(signal, ink, 11);
    line(signal, gold, 6);
    line('M-23 14H-12M14 -18H21', paper, 3);
  },
  '05_data'({c, ink, paper, gold, sky, line, disc}) {
    const motion = 'M-7 -6L-16 3L-24 -1M-7 -6L6 -13L14 -6M-7 -6L2 6L-12 9L-15 19M2 6L20 18';
    line(motion, ink, 10);
    line(motion, paper, 5);
    disc(c, -10, -19, 7, gold, ink, 3);
    for (const [x, y] of [[-7,-6],[2,6],[-12,9]]) disc(c, x, y, 4, sky, ink, 2);
  },
  '06_training'({c, ink, paper, gold, sky, line, disc}) {
    line('M-16 -22V22M0 -26V26M16 -22V22', ink, 8);
    line('M-16 -22V22M0 -26V26M16 -22V22', paper, 4);
    for (const [x, y] of [[-16,9],[0,-12],[16,4]]) disc(c, x, y, 7, x ? sky : gold, ink, 3);
  },
  '07_evaluation'({c, ink, paper, gold, sky, shape, disc}) {
    shape('M0 -24A24 24 0 1 1 -24 0H-13A13 13 0 1 0 0 -13Z', paper);
    shape('M-29 0H-7L-18 -15Z', gold);
    disc(c, 0, 0, 6, sky, ink, 3);
  },
  '08_perception'({c, ink, paper, gold, sky, line, shape, disc}) {
    shape('M-29 0Q0 -38 29 0Q0 38 -29 0Z', paper);
    disc(c, 0, 0, 13, sky, ink, 3);
    disc(c, 0, 0, 7, ink);
    disc(c, 3, -4, 3, paper);
    line('M-25 -14V-21H-17M25 -14V-21H17M-25 14V21H-17M25 14V21H17', gold, 4);
  },
  '09_memory'({c, ink, paper, gold, sky, line, shape, disc}) {
    shape('M-26 -10L-10 -16L10 -10L26 -16V15L10 21L-10 15L-26 21Z', paper);
    line('M-10 -16V15M10 -10V21', ink, 3);
    shape('M0 11Q-13 -5 -13 -12A13 13 0 1 1 13 -12Q13 -5 0 11Z', gold);
    disc(c, 0, -12, 5, sky, ink, 3);
  },
  '10_intent'({c, ink, paper, gold, sky, line, shape, disc}) {
    line('M0 -12V21M-13 -6H13', ink, 11);
    line('M0 -12V21M-13 -6H13', paper, 6);
    disc(c, 0, -19, 8, gold, ink, 3);
    disc(c, 0, -19, 3, sky, ink, 2);
    shape('M-26 2L-13 7L-17 10Q0 25 17 10L13 7L26 2L24 17L20 15Q0 37 -20 15L-24 17Z', gold);
  },
  '11_planning'({c, ink, paper, gold, sky, line, shape, disc}) {
    line('M-20 14H9Q25 14 25 2T9 -10H-4Q-19 -10 -19 -22', paper, 6);
    disc(c, -19, -20, 7, sky, ink, 3);
    shape('M-26 14L-12 3V25Z', gold);
  },
  '12_enforcement'({ink, paper, gold, line, shape}) {
    shape('M-27 -10H27V5H-27Z', gold);
    line('M-19 2L-13 -7M-4 2L2 -7M11 2L17 -7', ink, 5);
    shape('M-22 5H-11V21H-22Z', paper);
    shape('M11 5H22V21H11Z', paper);
    line('M0 -17V-26M-13 -16L-18 -21M13 -16L18 -21', gold, 4);
  },
  '13_placement'({c, ink, paper, gold, sky, shape, disc}) {
    disc(c, 0, 0, 26, sky, ink, 3);
    shape('M-16 16L-7 -7L16 -16L7 7Z', paper);
    shape('M-7 -7L16 -16L7 7Z', gold);
    disc(c, 0, 0, 4, ink);
  },
  '14_intervention'({c, ink, paper, gold, sky, line, shape, disc}) {
    shape('M-24 20V5H24V20Z', sky);
    line('M0 4L12 -16', ink, 12);
    line('M0 4L12 -16', paper, 6);
    disc(c, 12, -16, 10, gold, ink, 3);
    line('M-15 12H-7M7 12H15', ink);
  },
  '15_verification'({c, ink, paper, gold, sky, line, shape, disc}) {
    line('M5 6L20 21', ink, 15);
    line('M5 6L20 21', gold, 8);
    disc(c, -5, -5, 20, paper, ink, 3);
    line('M-15 -10L5 0M-15 0L5 -10M-11 -15L-6 -10L1 -15', ink, 3);
    shape('M-12 -5A7 9 0 1 0 2 -5A7 9 0 1 0 -12 -5Z', sky);
  },
  '16_release'({c, ink, paper, gold, sky, shape, disc}) {
    shape('M-15 0L-24 12L-21 23L0 9L21 23L24 12L15 0Z', sky);
    shape('M0 -29Q-18 -15 -11 13H11Q18 -15 0 -29Z', paper);
    disc(c, 0, -7, 6, sky, ink, 3);
    shape('M-7 14Q-9 22 0 30Q9 22 7 14Z', gold);
  },
  '17_responsibility'({paper, gold, shape}) {
    shape('M0 8L-14 -7C-25 -23 -5 -30 0 -18C5 -30 25 -23 14 -7Z', gold);
    shape('M-27 3L-13 5L-4 11L4 11L22 1Q29 0 26 8L9 22H-10L-23 17Z', paper);
  },
  '18_frontier'({paper, gold, sky, line, shape}) {
    line('M1 0V-26', paper, 4);
    shape('M1 -28L20 -21L1 -13Z', gold);
    shape('M-27 17L-13 -7L-6 2L1 -8L13 9L20 2L29 17Z', sky);
    shape('M-15 17L1 -8L17 17Z', paper);
  },
};
