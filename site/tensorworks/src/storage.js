// Capture copies so that later upgrades cannot rewrite earlier decisions.
function snapshot(s, line) {
  return {
    power: line.used,
    supply: line.supply,
    planner: s.planner,
    control: s.control,
    layout: s.built.map((b) => ({ ...b })),
    limits: line.speeds.filter(([, v]) => v === line.maximum).map(([k]) => k),
    speeds: line.speeds.map(([k, v]) => [k, v]),
  };
}

function restoreLayout(layout, level) {
  if (!Array.isArray(layout) || level < 1) return null;
  const width = level < 3 ? 5 : 9;
  const height = level < 3 ? 5 : 8;
  const occupied = new Set();
  const built = [];
  if (layout.length > width * height) return null;
  for (const item of layout) {
    const { i, j, k, rank } = item ?? {};
    if (
      typeof k !== "string" ||
      !Object.hasOwn(parts, k) ||
      parts[k].level > level ||
      ![1, 2, 3].includes(rank) ||
      !Number.isInteger(i) ||
      i < 0 ||
      i >= width ||
      !Number.isInteger(j) ||
      j < 0 ||
      j >= height ||
      occupied.has(i + width * j)
    )
      return null;
    occupied.add(i + width * j);
    built.push({ i, j, k, rank });
  }

  return built;
}

// Derive stage limits and power again from the saved decisions. The reported
// capacities in storage may be stale or may have been edited independently.
function restoreObservation(record, level) {
  if (
    !["steady", "batch", "cache"].includes(record?.planner) ||
    !["local", "remote"].includes(record?.control)
  )
    return null;
  const built = restoreLayout(record.layout, level);
  if (!built) return null;
  const state = {
    level,
    built,
    planner: record.planner,
    control: record.control,
  };
  const line = workshop(state);
  return {
    view: snapshot(state, line),
    rate: Number(line.rate.toFixed(2)),
    limit: line.limit,
  };
}

// Only copy recognized fields. Saves from the workshop-only game have no journal.
function restore(rawString) {
  const initial = { ...fresh(), stamps: [], finals: {}, history: [] };
  let saved;
  try {
    saved = JSON.parse(rawString);
  } catch {
    return initial;
  }

  const amount = (n) =>
    Number.isFinite(n) && n >= 0 && n <= Number.MAX_SAFE_INTEGER;
  const level = saved?.level;
  if (
    !Number.isInteger(level) ||
    level < 1 ||
    level > Number.MAX_SAFE_INTEGER / 250 ||
    !amount(saved.cash)
  )
    return initial;

  const built = restoreLayout(saved.built, level);
  if (!built) return initial;

  // Every machine is fully refundable. Even after liquidating everything,
  // an intact save can always buy the entry tier of every required stage.
  const capital = built.reduce(
    (cash, item) => cash + invested(item),
    saved.cash,
  );
  const minimum = Object.values(parts)
    .filter((part) => part.rate && part.level <= level)
    .reduce((sum, part) => sum + part.cost, 0);
  if (capital < minimum) return initial;

  const result = { ...initial, level, cash: saved.cash, built };
  for (const field of [
    "seconds",
    "peak",
    "elapsed",
    "peakDraw",
    "shipped",
    "bonus",
    "boost",
  ]) {
    if (amount(saved[field])) result[field] = saved[field];
  }
  const contract = order(level);
  result.shipped = Math.min(contract.units, result.shipped);
  result.bonus = Math.min(10, result.bonus);
  result.boost = Math.min(15, result.boost);
  if (["rush", "green"].includes(saved.challenge))
    result.challenge = saved.challenge;
  if (["batch", "cache"].includes(saved.planner))
    result.planner = saved.planner;
  if (saved.control === "remote") result.control = saved.control;
  result.prize =
    saved.prize === true &&
    result.shipped === contract.units &&
    workshop(result).rate >= contract.pace;

  if (Array.isArray(saved.stamps)) {
    const earned = new Set(saved.stamps);
    result.stamps = catalog
      .filter((item) => item.game && earned.has(item.id))
      .map((item) => item.id);
  }
  for (const id of result.stamps) {
    const record = finalDecision(saved.finals?.[id]);
    if (record) result.finals[id] = record;
  }
  const plain = (text) =>
    typeof text === "string" &&
    text.length <= 100 &&
    !/[<>&"'`\x00-\x1f]/.test(text);
  if (Array.isArray(saved.history)) {
    for (const entry of saved.history.slice(-25)) {
      if (
        !entry ||
        !Number.isInteger(entry.level) ||
        entry.level < 1 ||
        entry.level > level
      )
        continue;
      const { action, before, after, limit, previous } = entry;
      if (
        plain(action) &&
        plain(limit) &&
        plain(previous) &&
        amount(before) &&
        amount(after)
      ) {
        const item = {
          level: entry.level,
          action,
          before,
          after,
          limit,
          previous,
        };
        const priorLevel =
          action === "New contract" ? entry.level - 1 : entry.level;
        const from = restoreObservation(entry.from, priorLevel);
        const to = restoreObservation(entry.to, entry.level);
        if (from && to) {
          item.from = from.view;
          item.to = to.view;
          item.before = from.rate;
          item.after = to.rate;
          item.previous = from.limit;
          item.limit = to.limit;
        }
        result.history.push(item);
      }
    }
  }
  return result;
}

function finalDecision(value) {
  if (
    Array.isArray(value) &&
    value.length <= 32 &&
    value.every(
      (x) =>
        x === null ||
        Number.isFinite(x) ||
        (typeof x === "string" && /^[a-z]+$/.test(x) && x.length <= 16),
    )
  )
    return value;
  if (Number.isFinite(value?.gap) && Number.isInteger(value?.cores))
    return { gap: value.gap, cores: value.cores };
  return null;
}
