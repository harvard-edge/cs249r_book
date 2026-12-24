'use strict';
(() => {
  const config = JSON.parse(document.getElementById('study-data').textContent);
  const $ = id => document.getElementById(id);
  const storageKey = 'mlsysbook-learner-pilot-v1-'+config.snapshot_id;
  const labels = ['Predict', 'First view', 'Second view'];
  let state = null;
  for (let i = 0; i < 8; i++) {
    const option = document.createElement('option');
    option.value = i;
    option.textContent = String.fromCharCode(65+i);
    $('schedule').append(option);
  }
  function save() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(state));
      $('storage').textContent = 'Responses saved on this browser. Download a copy before leaving.';
    } catch (_) {
      $('storage').textContent = 'Browser storage is unavailable. Keep this page open and download responses before leaving.';
    }
  }
  function current() { return state.responses[state.task]; }
  function draft() {
    if (!state || state.task >= state.responses.length) return;
    const row = current();
    row.answers[state.phase] = $('answer').value;
    if (state.phase === 2) { row.clarity = $('clarity').value; row.controls = $('controls').value; }
    save();
  }
  function render() {
    $('setup').hidden = !!state;
    $('session').hidden = !state;
    $('complete').hidden = true;
    if (!state) return;
    if (state.task === state.responses.length) {
      $('session').hidden = true; $('complete').hidden = false; return;
    }
    const row = current(), task = config.tasks.find(t => t.key === row.key);
    $('progress').textContent = `Example ${state.task+1} of ${state.responses.length} · session ${state.code}`;
    $('task-title').textContent = task.title;
    $('context').textContent = task.context;
    $('phases').replaceChildren(...labels.map((label, i) => {
      const li = document.createElement('li'); li.textContent = `${i+1}. ${label}`;
      if (i === state.phase) li.setAttribute('aria-current', 'step'); return li;
    }));
    const format = state.phase === 1 ? row.first_view : row.first_view === 'diagram' ? 'explore' : 'diagram';
    $('phase-title').textContent = labels[state.phase];
    $('instruction').textContent = state.phase === 0
      ? 'Before opening the figure, make a prediction. The facilitator can clarify a word without explaining the mechanism.'
      : state.phase === 1
        ? `Open ${format === 'diagram' ? 'Diagram' : 'Step through'} in the chapter. Read the nearby introductory paragraph. Stay in this view until you have answered below; return to this study tab afterward.`
        : `Now inspect the other view. After inspecting both views, return to Explore to try Next, Pause during movement, and Expand followed by Escape. Return here and explain the mechanism in your own words.`;
    $('open').hidden = state.phase === 0;
    $('open').textContent = `Open ${format === 'diagram' ? 'Diagram' : 'Step through'} in chapter ↗`;
    $('open').href = task[format+'_url'];
    $('prompt').textContent = state.phase === 0 ? task.predict : state.phase === 1 ? task.transfer
      : 'Explain what changes, what stays the same, and why the final state follows from the earlier state.';
    $('answer').value = row.answers[state.phase];
    $('reflection').hidden = state.phase !== 2;
    $('clarity').value = row.clarity || ''; $('controls').value = row.controls || '';
    $('validation').textContent = '';
    $('continue').textContent = state.task === state.responses.length-1 && state.phase === 2 ? 'Finish session' : 'Save and continue';
  }
  $('start').addEventListener('submit', event => {
    event.preventDefault();
    const schedule = Number($('schedule').value), offset = schedule % config.tasks.length;
    const ordered = config.tasks.slice(offset).concat(config.tasks.slice(0, offset));
    state = {schema:1, code:$('code').value, schedule:String.fromCharCode(65+schedule), experience:$('experience').value,
      started_at:new Date().toISOString(), task:0, phase:0, study_snapshot:config,
      responses:ordered.map(task => ({key:task.key, first_view:schedule < 4 ? 'diagram' : 'explore', answers:['','',''], completed_phases:[], opened_views:[]}))};
    save(); render(); $('task-title').focus();
  });
  for (const id of ['answer', 'clarity', 'controls']) $(id).addEventListener('input', draft);
  $('open').addEventListener('click', () => {
    current().opened_views.push({phase:state.phase, at:new Date().toISOString(), url:$('open').href}); save();
  });
  $('continue').addEventListener('click', () => {
    if (!$('answer').value.trim()) { $('validation').textContent = 'Write an explanation or “I do not know” before continuing.'; $('answer').focus(); return; }
    if (state.phase === 2 && (!$('clarity').value.trim() || !$('controls').value)) {
      $('validation').textContent = 'Add a clarity or confusion note and choose a controls response. “Nothing to add” is fine.';
      (!$('clarity').value.trim() ? $('clarity') : $('controls')).focus(); return;
    }
    draft(); current().completed_phases.push({phase:state.phase, at:new Date().toISOString()});
    if (state.phase < 2) state.phase++;
    else { state.task++; state.phase=0; }
    if (state.task === state.responses.length) state.completed_at = new Date().toISOString();
    save(); render();
    (state.task === state.responses.length ? $('final-download') : $('task-title')).focus();
  });
  function download() {
    draft();
    const blob = new Blob([JSON.stringify(state, null, 2)+'\n'], {type:'application/json'});
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href=url; a.download=`learner-${state.code}.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  $('download').addEventListener('click', download); $('final-download').addEventListener('click', download);
  function newSession() {
    if (!confirm('Download the responses first. Clear this browser’s saved session and begin another?')) return;
    try { localStorage.removeItem(storageKey); } catch (_) { /* The page works without storage. */ }
    state=null; $('storage').textContent=''; render(); $('code').focus();
  }
  $('new').addEventListener('click', newSession); $('final-new').addEventListener('click', newSession);
  $('build').textContent = 'Chapter build '+config.build_id;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (saved && saved.schema === 1 && JSON.stringify(saved.study_snapshot) === JSON.stringify(config)) state=saved;
    else if (saved) $('storage').textContent='A session from a different study snapshot is saved. Download it from its original study page before starting here.';
  } catch (_) { /* Initial load does not require local storage. */ }
  render();
})();
