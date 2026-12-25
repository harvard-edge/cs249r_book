// Volume II · Scaling Machine Learning Systems. Keys follow the rendered chapters.
export const motifs2 = {
  '01_introduction'({c, line, disc, ink, paper, gold, sky}) {
    disc(c, 0, 0, 20, sky, ink, 3);
    line('M-18 -7Q-2 9 18 -7M-15 11Q0 5 15 11M0 -19Q-15 0 0 19Q15 0 0 -19', ink, 2);
    line('M-18 0C-55 47 57 -13 18 -11', paper, 4);
    disc(c, 23, -10, 6, gold, ink, 2);
  },

  '02_compute_infrastructure'({c, shape, line, disc, ink, paper, gold}) {
    for (const y of [-19, -5, 9]) {
      shape(`M-22 ${y}h44v12h-44Z`, y === -19 ? gold : paper);
      disc(c, -14, y + 6, 3, ink);
      line(`M0 ${y + 6}h13`, ink, 3);
    }
  },

  '03_network_fabrics'({c, line, disc, ink, paper, gold, sky}) {
    for (const x of [-14, 14]) {
      line(`M-19 14L${x} -15L19 14M${x} -15L0 16`, paper, 3);
    }
    for (const x of [-14, 14]) disc(c, x, -15, 8, gold, ink, 3);
    for (const x of [-19, 0, 19]) disc(c, x, 14, 7, sky, ink, 3);
  },

  '04_data_storage'({shape, line, ink, paper, gold}) {
    shape('M-21 -16V16C-21 28 21 28 21 16V-16Z', paper);
    shape('M-21 -16C-21 -27 21 -27 21 -16S-21 -5 -21 -16Z', gold);
    line('M-21 -6C-21 6 21 6 21 -6M-21 5C-21 17 21 17 21 5', ink, 3);
  },

  '05_collective_communication'({c, line, disc, spark, ink, paper, gold, sky}) {
    c.save();
    line('M-22 0L0 -22L22 0L0 22Z', paper, 5);
    for (let i = 0; i < 4; i++) {
      disc(c, 0, -22, 8, i % 2 ? gold : sky, ink, 3);
      c.rotate(Math.PI / 2);
    }
    c.restore();
    spark(0, 0, 11);
  },

  '06_distributed_training'({shape, gold, paper}) {
    shape('M-20 17V-4H-26L-14 -19L-2 -4H-8V17Z', paper);
    shape('M2 17V-10H-5L10 -26L25 -10H18V17Z', gold);
  },

  '07_fault_tolerance'({c, line, disc, ink, paper, gold, col}) {
    disc(c, 0, 0, 25, paper, ink, 3);
    c.save();
    for (let i = 0; i < 4; i++) {
      line('M0 -19H0.1', gold, 12);
      c.rotate(Math.PI / 2);
    }
    c.restore();
    disc(c, 0, 0, 12, col, ink, 3);
    line('M-6 0L-2 5L7 -5', paper, 3);
  },

  '08_fleet_orchestration'({shape, paper, gold, sky}) {
    shape('M-20 -22H20V22H-20Z', paper);
    shape('M-15 -17H1V-3H-15Z', gold);
    shape('M5 -17H15V-3H5Z', sky);
    shape('M-15 1H-5V17H-15Z', sky);
    shape('M-1 1H15V7H-1ZM-1 11H15V17H-1Z', gold);
  },

  '09_performance_engineering'({c, shape, line, disc, paper, ink, gold}) {
    shape('M-26 13V6A26 26 0 0 1 26 6V13Z', paper);
    line('M-18 1L-14 3M-11 -9L-8 -5M0 -13V-9M18 1L14 3', ink, 3);
    shape('M-4 7L16 -11L4 11Z', gold);
    disc(c, 0, 8, 6, gold, ink, 3);
  },

  '10_inference'({shape, line, ink, paper, gold, sky}) {
    for (const x of [-17, 0, 17]) {
      shape(`M${x - 6} -20h12v11h-12Z`, sky);
    }
    line('M-17 -5V0H17V-5M0 -5V10', paper, 4);
    shape('M-15 9H15V23H-15Z', gold);
    line('M-7 16H7', ink, 3);
  },

  '11_edge_intelligence'({shape, line, paper, gold, sky}) {
    shape('M-14 -22H2A4 4 0 0 1 6 -18V18A4 4 0 0 1 2 22H-14A4 4 0 0 1 -18 18V-18A4 4 0 0 1 -14 -22Z', gold);
    shape('M-13 -15H1V12H-13Z', sky);
    line('M12 -8A9 9 0 0 1 12 8M17 -14A16 16 0 0 1 17 14', paper, 4);
  },

  '12_ops_scale'({shape, line, ink, paper, gold}) {
    shape('M-24 -18H24V13H-24Z', paper);
    line('M-17 1H-10L-5 -10L3 7L9 -3H17', ink, 4);
    shape('M-5 13H5V19H13V23H-13V19H-5Z', gold);
  },

  '13_security_privacy'({c, shape, line, disc, ink, paper, gold}) {
    shape('M-15 0V-10A15 15 0 0 1 15 -10V0H7V-10A7 7 0 0 0 -7 -10V0Z', paper);
    shape('M-18 -5H18V21H-18Z', gold);
    disc(c, 0, 6, 5, ink);
    line('M0 7V15', ink, 5);
  },

  '14_robust_ai'({shape, line, ink, gold, sky}) {
    shape('M-23 -15H23V16H-23Z', sky);
    line('M-23 -5H23M-23 6H23M0 -15V-5M-12 -5V6M12 -5V6M0 6V16', ink, 3);
    shape('M0 -26L-12 -11H-5V0H5V-11H12Z', gold);
  },

  '15_sustainable_ai'({shape, line, ink, gold}) {
    shape('M-17 17C-21 -8 0 -22 21 -21C22 0 8 22 -17 17Z', gold);
    line('M-20 20L11 -11M-6 6H4M1 -1V-10', ink, 4);
  },

  '16_responsible_ai'({c, line, disc, shape, paper, gold, ink}) {
    line('M0 -17V21M-12 21H12M-18 -12H18', paper, 4);
    disc(c, 0, -13, 6, gold, ink, 2);
    for (const x of [-17, 17]) {
      line(`M${x - 9} 5l9 -17 9 17`, paper, 2);
      shape(`M${x - 10} 5h20a10 10 0 0 1 -20 0Z`, gold);
    }
  },

  '17_conclusion'({c, disc, shape, ink, gold, paper, sky}) {
    disc(c, 0, 0, 25, paper, ink, 3);
    disc(c, 0, 0, 19, sky, ink, 2);
    shape('M14 -18L7 6L-7 -6Z', gold);
    shape('M-14 18L7 6L-7 -6Z', paper);
    disc(c, 0, 0, 5, ink);
  },
};
