// Volume I. Keep each silhouette legible on the small chapter shelf.
export const motifs1 = {
  '01_introduction'({c, disc, ink, paper, gold, sky, shape}) {
    disc(c, 0, 0, 26, paper, ink, 3);
    shape('M-15 15L-7 -7L15 -15L7 7Z', sky);
    shape('M-7 -7L15 -15L7 7Z', gold);
    disc(c, 0, 0, 3, ink);
  },

  '02_system_paradigms'({shape, line, paper, sky, ink, gold}) {
    line('M0 -6V10', paper, 5);
    shape('M-16 -4H16A8 8 0 0 0 15 -19A12 12 0 0 0 -6 -23A11 11 0 0 0 -16 -4Z', sky);
    shape('M-7 5H7Q10 5 10 8V23Q10 26 7 26H-7Q-10 26 -10 23V8Q-10 5 -7 5Z', gold);
    line('M-2 21H2', ink, 3);
  },

  '03_ml_lifecycle'({line, shape, gold, sky, spark}) {
    line('M-22 -2A22 22 0 0 1 18 -13', sky, 7);
    shape('M8 -9L22 -23L25 -5Z', gold);
    line('M22 2A22 22 0 0 1 -18 13', sky, 7);
    shape('M-8 9L-22 23L-25 5Z', gold);
    spark(0, 0, 11);
  },

  '04_data_engineering'({shape, line, sky, ink, paper, gold}) {
    shape('M-26 -16L-26 11Q-11 21 4 11V-16Z', sky);
    shape('M-26 -16C-26 -25 4 -25 4 -16C4 -7 -26 -7 -26 -16Z', paper);
    line('M-26 -4Q-14 3 2 -3', ink, 3);
    shape('M-8 4H13V-5L28 9L13 23V14H-8Z', gold);
  },

  '05_nn_computation'({c, line, disc, ink, paper, gold}) {
    line('M-24 -15L3 0M-26 0H3M-24 15L3 0M15 0H27M22 -5L27 0L22 5', paper, 4);
    disc(c, 2, 0, 16, gold, ink, 3);
    line('M8 -8H-4L3 0L-4 8H8', ink, 3);
  },

  '06_nn_architectures'({c, line, disc, ink, paper, sky, gold}) {
    for (const y of [-15, 15]) {
      line(`M-19 ${y}L0 -20M-19 ${y}L0 0M-19 ${y}L0 20`, paper, 3);
      disc(c, -19, y, 6, sky, ink, 2);
    }
    for (const y of [-20, 0, 20]) {
      line(`M0 ${y}L21 0`, paper, 3);
      disc(c, 0, y, 6, gold, ink, 2);
    }
    disc(c, 21, 0, 7, paper, ink, 2);
  },

  '07_frameworks'({line, ink, gold, paper}) {
    line('M-12 -17L-27 0L-12 17M12 -17L27 0L12 17', ink, 11);
    line('M-12 -17L-27 0L-12 17M12 -17L27 0L12 17', paper, 5);
    line('M6 -23L-6 23', gold, 6);
  },

  '08_training'({c, disc, ink, paper, gold, line}) {
    line('M-25 -14C-12 30 12 30 25 -14', paper, 6);
    disc(c, -10, -6, 9, gold, ink, 3);
    line('M-2 -20L10 -8M10 -17V-8H1', gold, 4);
  },

  '09_data_selection'({c, disc, ink, sky, gold, paper, shape}) {
    for (const x of [-15, 0, 15]) disc(c, x, -18, 6, x ? sky : gold, ink, 2);
    shape('M-26 -6H26L7 11V21L-7 26V11Z', paper);
  },

  '10_model_compression'({shape, sky, gold}) {
    shape('M-25 -9H-18V-17L-5 0L-18 17V9H-25Z', sky);
    shape('M25 -9H18V-17L5 0L18 17V9H25Z', sky);
    shape('M-4 -24H4V24H-4Z', gold);
  },

  '11_hw_acceleration'({shape, line, ink, gold, sky}) {
    for (const i of [-12, 0, 12]) {
      line(`M-26 ${i}H26M${i} -26V26`, gold, 5);
    }
    shape('M-20 -20H20V20H-20Z', sky);
    shape('M-13 -13H13V13H-13Z', gold);
    line('M-13 0H13M0 -13V13', ink, 3);
  },

  '12_benchmarking'({c, disc, line, shape, ink, paper, gold}) {
    shape('M-27 12A27 27 0 0 1 27 12V15H-27Z', paper);
    line('M-19 2L-15 4M-12 -7L-9 -3M0 -9V-5M20 2L16 4', ink, 3);
    shape('M-4 5L22 -19L5 11Z', gold);
    disc(c, 0, 9, 6, gold, ink, 3);
  },

  '13_model_serving'({c, disc, line, shape, ink, paper, sky, gold}) {
    for (const y of [-16, 0, 16]) {
      line(`M-22 ${y}H-12L4 0H12`, paper, 4);
      disc(c, -22, y, 5, sky, ink, 2);
    }
    shape('M6 -15H27V15H6Z', gold);
    line('M12 -7H21M12 0H21M12 7H21', ink, 3);
  },

  '14_ml_ops'({line, shape, ink, paper, gold}) {
    shape('M-21 -17H21A3 3 0 0 1 24 -14V9A3 3 0 0 1 21 12H-21A3 3 0 0 1 -24 9V-14A3 3 0 0 1 -21 -17Z', paper);
    line('M-15 21H15M0 15V21', gold, 5);
    line('M-19 -2H-10L-7 -8L-2 6L4 -11L8 -2H19', ink, 4);
  },

  '15_responsible_engr'({c, disc, line, shape, ink, paper, gold}) {
    line('M0 -20V20M-11 20H11M-19 -11H19', gold, 5);
    for (const x of [-17, 17]) {
      line(`M${x - 10} 7L${x} -11L${x + 10} 7`, paper, 3);
      shape(`M${x - 11} 7h22a11 10 0 0 1 -22 0Z`, gold);
    }
    disc(c, 0, -11, 5, paper, ink, 2);
  },

  '16_conclusion'({shape, ink, gold, sky, paper, line}) {
    line('M-3 -27V-4', ink, 6);
    shape('M-3 -27L20 -19L-3 -11Z', gold);
    shape('M-26 17L-3 -10L7 3L14 -4L26 17Z', sky);
    shape('M-15 4L-3 -10L7 3L-1 1L-5 6L-8 2Z', paper);
  },
};
