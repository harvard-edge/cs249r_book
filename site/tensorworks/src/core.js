// Rates are game units, not hardware measurements. Each work unit needs
// storage, preprocessing and compute, plus any stages specific to the order.
const parts = {
  data: {
    name: "Storage",
    cost: 95,
    power: 1,
    rate: 10,
    level: 1,
    desc: "Reads the training data. Place beside a CPU to speed up decoding.",
  },
  cpu: {
    name: "CPU",
    cost: 110,
    power: 2,
    rate: 7,
    level: 1,
    desc: "Decodes batches. Gains 25% beside storage.",
  },
  gpu: {
    name: "GPU",
    cost: 170,
    power: 4,
    rate: 5,
    level: 1,
    desc: "Processes batches. Gains 25% beside a CPU.",
  },
  power: {
    name: "Generator",
    cost: 100,
    power: -12,
    rate: 0,
    level: 1,
    desc: "Adds 12 power. Overloaded buildings share the available supply.",
  },
  net: {
    name: "Switch",
    cost: 180,
    power: 2,
    rate: 16,
    level: 3,
    desc: "Adds 16 slots/s. GPUs up to 2 steps away use a fast link. Others need double the transfer slots.",
  },
  agent: {
    name: "Agent",
    cost: 230,
    power: 3,
    rate: 12,
    level: 4,
    desc: "Schedules work. Each agent tier reserves one GPU batch per second for planning.",
  },
  bot: {
    name: "Robotics",
    cost: 260,
    power: 4,
    rate: 11,
    level: 5,
    desc: "Assembles robots. Gains 25% beside an agent.",
  },
};
const chapters = [
  {
    name: "Garage startup",
    title: "Lights on",
    units: 75,
    pace: 5,
    prize: 250,
    brief:
      "A photo studio needs its first training run. Place a GPU next to the CPU.",
  },
  {
    name: "The Machine",
    title: "Two shifts",
    units: 250,
    pace: 10,
    prize: 340,
    brief:
      "Tap your GPU to preview an upgrade, or build another. Keep an eye on power.",
  },
  {
    name: "AI Factory",
    title: "Join the racks",
    units: 480,
    pace: 14,
    prize: 420,
    brief:
      "Place a switch within 2 tiles of your GPUs. Cables connect automatically.",
  },
  {
    name: "Agency",
    title: "After hours",
    units: 620,
    pace: 15,
    prize: 520,
    brief:
      "Automate the night crew. Tap an agent to change how it schedules the factory. Each tier reserves a GPU slot.",
  },
  {
    name: "Robotics",
    title: "First steps",
    units: 780,
    pace: 17,
    prize: 620,
    brief:
      "Place arms beside agents for a boost. Tap an arm to choose onboard or remote control.",
  },
  {
    name: "Autonomous valley",
    title: "Fleet launch",
    units: 1250,
    pace: 24,
    prize: 900,
    brief:
      "Ship a fleet. Its high-resolution cameras double the load on storage and the network.",
  },
  {
    name: "Archives",
    title: "Midnight archive",
    units: 800,
    pace: 24,
    prize: 950,
    brief:
      "Replay camera feeds. Each batch needs four reads. Try caching at an agent or expand storage.",
    load: { data: 4 },
  },
  {
    name: "Radio towers",
    title: "Signal storm",
    units: 900,
    pace: 24,
    prize: 1000,
    brief:
      "Back to two reads. Each batch now needs two tool calls. Can your CPU handle grouping them?",
    load: { agent: 2 },
  },
  {
    name: "Winter pass",
    title: "Frost crossing",
    units: 1000,
    pace: 24,
    prize: 1100,
    brief:
      "One tool call again. Winter tires double arm work. Can the network handle remote control?",
    load: { bot: 2 },
  },
];
function order(level) {
  if (level <= chapters.length) return chapters[level - 1];
  const n = level - chapters.length;
  const base = chapters[5 + ((n - 1) % 4)];
  return { ...base, name: "Encore " + n, title: base.title };
}
function fresh() {
  return {
    level: 1,
    cash: 260,
    built: [
      { i: 1, j: 1, k: "data", rank: 1 },
      { i: 2, j: 1, k: "cpu", rank: 1 },
    ],
    shipped: 0,
    seconds: 0,
    peak: 0,
    boost: 0,
    bonus: 0,
    prize: false,
    challenge: "standard",
    elapsed: 0,
    peakDraw: 0,
    planner: "steady",
    control: "local",
  };
}
const neighbor = { cpu: "data", gpu: "cpu", bot: "agent" };
function adjacent(b, list) {
  return list.some(
    (m) =>
      m.k === neighbor[b.k] && Math.abs(m.i - b.i) + Math.abs(m.j - b.j) === 1,
  );
}
const distance = (a, b) => Math.abs(a.i - b.i) + Math.abs(a.j - b.j);
function workshop(s) {
  const caps = { data: 0, cpu: 0, gpu: 0, net: 0, agent: 0, bot: 0 };
  let supply = 9,
    used = 0,
    agents = 0;
  const switches = s.built.filter((b) => b.k === "net");
  let remote = 0,
    remoteCapacity = 0;
  const sites = s.built.map((b) => {
    const p = parts[b.k],
      draw = p.power * b.rank,
      linked = adjacent(b, s.built);
    if (draw < 0) supply -= draw;
    else used += draw;
    const capacity = p.rate * b.rank * (linked ? 1.25 : 1);
    if (b.k === "agent") agents += b.rank;
    if (p.rate) caps[b.k] += capacity;
    const far =
      b.k === "gpu" &&
      s.level >= 3 &&
      !switches.some((n) => distance(b, n) <= 2);
    if (far) {
      remote++;
      remoteCapacity += capacity;
    }
    return { capacity, linked, draw, far };
  });
  const power = used > supply ? supply / used : 1;
  const need = { data: s.level >= 6 ? 2 : 1, cpu: 1, gpu: 1 };
  // Assign work in proportion to rack compute. A remote transfer crosses
  // two modeled links, so it consumes twice the shared switch budget.
  if (s.level >= 3)
    need.net =
      (s.level >= 6 ? 2 : 1) * (1 + remoteCapacity / Math.max(1, caps.gpu));
  if (s.level >= 4) need.agent = 1;
  if (s.level >= 5) need.bot = 1;
  Object.assign(need, order(s.level).load);
  // Fleet policies trade a bottleneck in one shared resource for another.
  // Cache planning leaves fewer GPU slots but avoids repeated reads.
  if (agents && s.planner === "cache") {
    need.data *= 0.5;
    need.gpu += 0.25;
  }
  // Batching tool requests amortizes scheduling, but adds CPU work.
  if (agents && s.planner === "batch") {
    need.agent *= 0.5;
    need.cpu += 0.5;
  }
  // Offloading the controller frees arm capacity and adds network traffic.
  if (caps.bot && s.control === "remote") {
    need.bot *= 0.5;
    need.net += 0.5;
  }
  caps.gpu = Math.max(0, caps.gpu - agents);
  const speeds = Object.entries(need).map(([k, n]) => [k, caps[k] / n]);
  speeds.sort((a, b) => a[1] - b[1]);
  const [limit, maximum] = speeds[0];
  const rate = maximum * power;
  return {
    remote,
    supply,
    used,
    sites,
    power,
    need,
    caps,
    speeds,
    rate,
    limit,
    maximum,
    agents,
  };
}
// Optional contracts reward either fast commissioning or a smaller power envelope.
function target(s) {
  const g = order(s.level);
  const deadline = Math.ceil((g.units / g.pace) * 1.22 + 10);
  const budget = [0, 9, 15, 22, 27, 41, 53][s.level] || 60;
  if (s.challenge === "rush")
    return {
      name: "Rush",
      deadline,
      ok: s.elapsed <= deadline,
      label: Math.max(0, Math.ceil(deadline - s.elapsed)) + "s left",
    };
  if (s.challenge === "green")
    return {
      name: "Low power",
      budget,
      ok: s.peakDraw <= budget,
      label: s.peakDraw + " / " + budget + " peak",
    };
  return { name: "Standard", ok: false, label: "" };
}
function step(s, dt, line) {
  if (s.prize) return;
  s.seconds += dt;
  s.elapsed += dt;
  const n = line.rate * dt;
  s.peak = Math.max(s.peak, line.rate);
  if (n > 0) s.peakDraw = Math.max(s.peakDraw, line.used);
  const delivered = Math.min(n, order(s.level).units - s.shipped);
  s.cash += (delivered + Math.min(delivered, s.boost * line.rate)) * 0.93;
  s.boost = Math.max(0, s.boost - dt);
  const goal = order(s.level);
  s.shipped = Math.min(s.shipped + n, goal.units);
  if (s.shipped >= goal.units && line.rate >= goal.pace) s.prize = true;
}
const upgradeCost = (b) =>
  Math.ceil(parts[b.k].cost * (b.rank === 1 ? 0.85 : 1.15));
const invested = (b) =>
  parts[b.k].cost +
  (b.rank > 1 ? upgradeCost({ ...b, rank: 1 }) : 0) +
  (b.rank > 2 ? upgradeCost({ ...b, rank: 2 }) : 0);
