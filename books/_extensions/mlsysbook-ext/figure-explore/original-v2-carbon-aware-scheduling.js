(() => {
'use strict';
const NAME = 'original-v2-carbon-aware-scheduling', NS = 'http://www.w3.org/2000/svg';
const svg = (tag, a = {}, t) => {
  const n = document.createElementNS(NS, tag);
  Object.entries(a).forEach(([k, v]) => n.setAttribute(k, v));
  if (t !== undefined) n.textContent = t;
  return n;
};
window.MLSysFigureLessons = window.MLSysFigureLessons || {};
window.MLSysFigureLessons[NAME] = async (root, context) => {
  let visualCameraIndex = 0;
  if (!context.verifiedArtwork || !window.MLSysOriginalPlayer) throw Error('Verified carbon source/player required');
  root.classList.add(NAME);
  const art = context.verifiedArtwork.cloneNode(true);
  if (art.getAttribute('viewBox') !== '0 -8 560 284') throw Error('Carbon geometry changed');
  art.classList.add(NAME + '-art');
  art.setAttribute('role', 'img');
  art.setAttribute('aria-label', 'Original schematic grid, checkpointed waiting job, headroom, deadline, and net-carbon charges');
  const rs = [...art.querySelectorAll('rect')], ts = [...art.querySelectorAll('text')];
  const job = rs.find(n => +n.getAttribute('x') === 260 && +n.getAttribute('y') === 144);
  const jobText = ts.find(n => +n.getAttribute('x') === 330 && +n.getAttribute('y') === 160);
  const capacity = rs.find(n => +n.getAttribute('x') === 220 && +n.getAttribute('y') === 178);
  const capText = ts.find(n => +n.getAttribute('x') === 370 && +n.getAttribute('y') === 193);
  const deadline = art.querySelector('line[x1="460"][y1="14"]');
  const deadlineText = ts.find(n => n.textContent === 'deadline');
  const slack = rs.find(n => +n.getAttribute('x') === 400 && +n.getAttribute('y') === 144);
  const slackText = ts.find(n => n.textContent === 'slack');
  const waitNodes = [...art.querySelectorAll('line[x1="110"][y1="156"],text[x="183"][y="150"],rect[x="100"][y="178"],rect[x="144"][y="181"],text[x="160"][y="193"]')];
  const eqText = ts.find(n => +n.getAttribute('x') === 300 && +n.getAttribute('y') === 248);
  if ([job, jobText, capacity, capText, deadline, deadlineText, slack, slackText, eqText].some(n => !n)) throw Error('Carbon source mapping changed');
  deadlineText.classList.add(NAME + '-deadline');
  jobText.classList.add(NAME + '-job');
  slackText.classList.add(NAME + '-slack');
  const capLabel = capText.cloneNode(true), jobLabel = jobText.cloneNode(true);
  const progress = svg('rect', { x: 261, y: 145, width: 0, height: 22, rx: 2, fill: '#86efac', 'data-motion-object': 'true' });
  job.after(progress);
  const overlay = svg('g', { 'aria-hidden': 'true' });
  const focusGuard = svg('rect', { x: 24, y: 12, width: 512, height: 244, fill: 'none', stroke: 'none', 'data-mlsys-focus': '' });
  art.append(overlay, focusGuard);

  const settings = document.createElement('div');
  settings.className = NAME + '-settings';
  function select(label, values) {
    const l = document.createElement('label'), s = document.createElement('select');
    l.append(document.createTextNode(label + ' '), s);
    for (const [v, t] of values) {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = t;
      s.append(o);
    }
    settings.append(l);
    return s;
  }
  const scenario = select('Schedule', [
    ['source', 'Original feasible case'],
    ['capacity', 'No run-window headroom'],
    ['deadline', 'Earlier deadline']
  ]);
  scenario.dataset.carbonScenario = '';
  const overhead = select('Shift overhead', [
    ['unknown', 'Not quantified'],
    ['smaller', 'Below avoided emissions'],
    ['equal', 'Equal to avoided emissions'],
    ['larger', 'Above avoided emissions']
  ]);
  overhead.dataset.carbonOverhead = '';
  const live = document.createElement('p');
  live.className = NAME + '-live';
  const ledger = document.createElement('p');
  ledger.className = NAME + '-proof';
  // A narrow timeline can fit the schedule or its single-line equation at reading
  // size. Let the original equation wrap beneath the timeline at the comparison steps.
  const accounting = document.createElement('div');
  accounting.className = NAME + '-accounting';
  accounting.dataset.mlsysKeep = '';
  const formula = document.createElement('p');
  for (const node of eqText.childNodes) {
    if (node.nodeType === Node.TEXT_NODE) {
      // Wrap between complete terms so a line never splits the integrand.
      formula.append(node.textContent.replaceAll(' ', '\u00a0').replaceAll('\u00a0+', ' +').replaceAll('=\u00a0', '= '));
    } else {
      const sub = document.createElement('sub');
      sub.textContent = node.textContent;
      formula.append(sub);
    }
  }
  const finish = document.createElement('strong');
  const carbonVerdict = document.createElement('p');
  accounting.append(finish, formula, carbonVerdict);
  let stageNode, now = 0, observer;

  const steps = [
    ['Inspect the original forecast', 'A training job is running when the scheduler sees a lower-carbon window in the forecast. Can the job pause through the peak and still finish before its deadline?'],
    ['Checkpoint and wait', 'The scheduler checkpoints the running job. The dashed arrow follows the wait through the high-carbon hours. The hatching below marks the period when cluster capacity is busy.'],
    ['Check headroom and deadline', 'At the start of the low-carbon window, the scheduler checks all 3 temporal scheduling constraints together: low CO2,grid(t), available cluster headroom N(t) in the Capacity lane, and enough time to finish T_job before the red dashed deadline.'],
    ['Admit the job or hold it', 'If both cluster headroom N(t) and deadline slack are satisfied (the original feasible case), the scheduler restores the checkpoint to admit the job; if the comparison control removes headroom or pulls the deadline earlier, admission is blocked.'],
    ['Execute the admitted run', 'When admitted, the green job block runs for duration T_job inside the low-carbon window where headroom N(t) is available, finishing with dashed slack before the deadline.'],
    ['Charge the shift’s overheads', 'Over the run, the equation integrates the product of grid carbon intensity and the facility power attributable to the job’s execution. It then adds checkpoint, idle-wait, and migration emissions separately.'],
    ['Judge the conditional result', 'A feasible shift reduces net carbon only when the avoided execution emissions exceed the combined emissions from checkpointing, idle waiting, and migration.']
  ].map(([label, description]) => ({ label, description }));

  function camera(i) {
    visualCameraIndex = i;
    root.dataset.visualCameraIndex = String(i);
    if (!stageNode) return;
    const overview = i >= 5 && stageNode.clientWidth < 520;
    stageNode.classList.toggle(NAME + '-overview', overview);
    art.setAttribute('viewBox', overview ? '0 -8 560 240' : '0 -8 560 284');
    if (overview || stageNode.clientWidth >= 560) {
      stageNode.scrollLeft = 0;
      return;
    }
    stageNode.scrollLeft = Math.max(0, (i < 2 ? 195 : i === 6 ? 280 : 380) * art.getBoundingClientRect().width / 560 - stageNode.clientWidth / 2);
  }

  function state(i) {
    const feasible = scenario.value === 'source', admitted = i >= 3 && feasible, done = i >= 4 && feasible;
    return {
      scenario: scenario.value,
      checkpoint: i >= 1,
      checked: i >= 2,
      feasible,
      admitted,
      blocked: i >= 3 && !feasible,
      done,
      charged: i >= 5,
      relation: overhead.value,
      benefit: i < 6 || !feasible ? 'not-established' : overhead.value === 'smaller' ? 'conditional-saving' : overhead.value === 'equal' ? 'break-even' : overhead.value === 'larger' ? 'conditional-increase' : 'not-established'
    };
  }

  function apply(i) {
    overlay.replaceChildren();
    const s = state(i);
    root.dataset.animationProgress = '0';
    live.style.opacity = '1';
    const earlier = scenario.value === 'deadline';
    deadline.setAttribute('x1', earlier ? 360 : 460);
    deadline.setAttribute('x2', earlier ? 360 : 460);
    deadlineText.setAttribute('x', earlier ? 366 : 466);
    slack.style.visibility = earlier ? 'hidden' : 'visible';
    slackText.style.visibility = earlier ? 'hidden' : 'visible';
    waitNodes.forEach(n => { n.style.opacity = i >= 1 ? '1' : '.18'; });
    [capacity, capText, deadline, deadlineText, slack, slackText].forEach(n => { n.style.opacity = i >= 2 ? '1' : '.18'; });
    eqText.style.opacity = i >= 5 ? '1' : '.15';
    if (i === 1) overlay.append(svg('rect', { x: 96, y: 138, width: 164, height: 66, rx: 4, fill: 'none', stroke: '#d97706', 'stroke-width': 2.2 }));
    if (i === 5) {
      // Frame the three overhead terms where the browser's font places them.
      const at = eqText.textContent.indexOf('CO', eqText.textContent.indexOf('dt +'));
      const end = eqText.getNumberOfChars() - 1;
      const from = end > at ? eqText.getStartPositionOfChar(at).x : 290;
      const to = end > at ? eqText.getEndPositionOfChar(end).x : 484;
      overlay.append(svg('rect', { x: from - 3, y: 235, width: to - from + 6, height: 21, rx: 3, fill: '#fef3c7', 'fill-opacity': .35, stroke: '#d97706', 'stroke-width': 2 }));
    }
    if (i === 6) {
      const ok = s.feasible && s.benefit === 'conditional-saving', bad = !s.feasible || s.benefit === 'conditional-increase';
      const verdict = !s.feasible ? '✕ Infeasible schedule: constraint violated' : s.benefit === 'conditional-saving' ? 'Avoided emissions exceed overheads · shift saves carbon' : s.benefit === 'break-even' ? 'Avoided emissions equal overheads · break-even' : s.benefit === 'conditional-increase' ? 'Overheads exceed avoided emissions · shift emits more' : '? Conditional: net savings require avoided > overheads';
      carbonVerdict.textContent = verdict;
      overlay.append(
        svg('rect', { x: 100, y: 258, width: 360, height: 17, rx: 3, fill: ok ? '#dcfce7' : bad ? '#fee2e2' : '#fef3c7', stroke: ok ? '#16a34a' : bad ? '#dc2626' : '#d97706', 'stroke-width': 1.5 }),
        svg('text', { x: 280, y: 270, 'text-anchor': 'middle', 'font-size': 9.5, 'font-weight': 700, fill: ok ? '#14532d' : bad ? '#991b1b' : '#92400e' }, verdict)
      );
    }
    finish.textContent = s.done ? 'The job finishes before its deadline.' : s.scenario === 'deadline' ? 'The proposed run would miss its deadline.' : 'The cluster lacks headroom for the proposed run.';
    carbonVerdict.hidden = i !== 6;
    capacity.setAttribute('fill', scenario.value === 'capacity' ? '#f1f5f9' : '#EAF1F8');
    capacity.setAttribute('stroke', scenario.value === 'capacity' ? '#dc2626' : '#1F407A');
    capText.replaceChildren(...[...capLabel.childNodes].map(n => n.cloneNode(true)));
    if (scenario.value === 'capacity') capText.textContent = 'no run-window headroom';
    jobText.replaceChildren(...[...jobLabel.childNodes].map(n => n.cloneNode(true)));
    if (s.blocked) jobText.textContent = 'not admitted';
    else if (s.done) jobText.textContent = 'finished';
    else if (s.admitted) jobText.textContent = 'running';
    else if (s.checked) jobText.textContent = 'proposed run';
    job.style.opacity = i >= 2 ? '1' : '.25';
    progress.setAttribute('width', s.done ? 138 : s.admitted ? 8 : 0);
    job.setAttribute('fill', s.blocked ? '#fee2e2' : s.checked && !s.admitted ? '#f1f5f9' : '#dcfce7');
    job.setAttribute('stroke', s.blocked ? '#dc2626' : s.checked && !s.admitted ? '#64748b' : '#16a34a');
    live.textContent = `${scenario.value === 'source' ? 'Original source case' : 'Explicit comparison'} · checkpoint: ${s.checkpoint ? 'ready' : 'not yet created'} · job: ${s.done ? 'finished' : s.admitted ? 'running' : s.blocked ? 'blocked' : s.checkpoint ? 'waiting' : 'running before the pause'}${s.checked ? ' · ' + (s.feasible ? 'headroom and deadline feasible' : scenario.value === 'capacity' ? 'no capacity at proposed run time' : 'proposed finish misses earlier deadline') : ''}.`;
    ledger.textContent = i < 5 ? 'Net carbon not yet evaluated. The checkpoint enables waiting; it does not prove that waiting saves carbon.' : `The equation counts checkpoint, idle-wait, and migration emissions separately from the job’s execution emissions. ${i < 6 ? 'Compare their sum with the avoided execution emissions.' : !s.feasible ? 'This proposed schedule is infeasible; no saving is claimed.' : s.benefit === 'conditional-saving' ? 'Under the selected smaller-overhead assumption, the shift reduces net carbon.' : s.benefit === 'break-even' ? 'Under the selected equal-overhead assumption, the shift breaks even.' : s.benefit === 'conditional-increase' ? 'Under the selected larger-overhead assumption, the shift increases net carbon.' : 'Feasible, but net savings are unproven until avoided and induced emissions are quantified.'}`;
    if (i === 6) steps[i].description = ledger.textContent;
    root.dataset.originalState = JSON.stringify(s);
    camera(i);
  }

  const player = window.MLSysOriginalPlayer.create({
    root,
    outer: context.outer,
    layout: 'compact',
    viewControls: settings,
    title: 'When is waiting for a lower-carbon window actually useful?',
    intro: 'Choose a schedule, predict whether the job can finish, and compare the avoided execution emissions with the emissions from checkpointing, idle waiting, and migration.',
    scope: 'Three-lane carbon-aware scheduling timeline (Grid signal CO2,grid(t), Job state, and Capacity headroom N(t)) with interactive constraint and overhead comparisons. The grid curve is schematic; waiting reduces net carbon only when avoided execution emissions exceed checkpoint, idle standby, and migration overheads.',
    steps,
    render(i, { stage, details }) {
      now = i;
      if (!stageNode) {
        stageNode = stage;
        stage.classList.add(NAME + '-stage');
        stage.tabIndex = 0;
        stage.append(art, accounting);
        details.append(live, ledger);
        observer = new ResizeObserver(() => camera(visualCameraIndex));
        observer.observe(stage);
      }
      apply(i);
    },
    transition({ from, to, onFrame }) {
      if (to !== from + 1) return;
      camera(to);
      const feasible = scenario.value === 'source';
      live.dataset.motionObject = 'true';
      if (to === 1) live.textContent = 'Creating a checkpoint; the restart point becomes available at completion.';
      if (to === 2) live.textContent = 'Checking available headroom and the full job’s finish against the deadline.';
      if (to === 3) live.textContent = feasible ? 'Restoring the checkpoint and admitting the run; training has not completed.' : 'The scheduler holds the job because the proposed run violates the selected constraint.';
      if (to === 4) live.textContent = feasible ? 'Job is running; finish is pending.' : 'Job remains blocked; there is no executed run.';
      if (to === 5) ledger.textContent = 'The equation adds checkpoint, idle-wait, and migration emissions to the job’s execution emissions. Net savings remain uncertain.';
      if (to === 6) ledger.textContent = 'Comparing the selected overhead relation with avoided execution emissions; result pending.';
      onFrame(p => {
        root.dataset.animationProgress = String(p);
        live.style.opacity = String(.6 + .4 * p);
        if (to === 4 && feasible) progress.setAttribute('width', String(8 + 130 * p));
      });
    }
  });
  scenario.addEventListener('change', () => player.go(0));
  overhead.addEventListener('change', () => player.go(now));
  return { pause: () => player.pause(), destroy: () => { observer?.disconnect(); player.destroy(); } };
};
})();
