// Add one uniquely keyed entry per feature. Keep shipped IDs stable. New keys
// get an unread label inside Guides without restarting the first-use tour.
// The optional selector is scoped to the opener's workspace and only focuses
// a visible control. Never activate it or send the learner's passage.
const topics = {
  passages: ['Reader', 'Highlight text or choose a paragraph',
    'Highlight a passage. Choose Explain this for an explanation or Ask… to write your own question. The gear changes the actions on the selection bar. With a keyboard, select text and press Ctrl+Shift+E or Cmd+Shift+E to request an explanation. For a preview first, use Choose a paragraph, move with the arrow keys and press Enter. Escape cancels.', '.reader-choose'],
  preferences: ['Reader', 'Learning preferences',
    'Set a level and optionally describe what you know or how you want to learn. Save preferences applies to future requests. Your instructions accompany AI requests, so leave out sensitive information.', '.reader-preferences summary'],
  explain: ['Reader', 'Explanations, examples and follow-ups',
    'After an explanation, try Simplify or Show an example. Type a follow-up to ask about a specific step. Copy a useful answer before leaving the page. Use the selected passage link to return to the book and check the explanation against the source.', '[data-learning="example"]'],
  checks: ['Reader', 'Check my understanding',
    'Choose Check my understanding after selecting a passage. Explain your reasoning in your own words. Optionally rate your confidence, then submit. Try a hint before revealing the answer. End check returns to the conversation. AI feedback can be wrong and does not earn reading XP.', '[data-learning="check"]'],
  taxonomy: ['Reader', 'Map to taxonomy',
    'Choose Map to taxonomy to connect the passage to related ML systems concepts. Compare the suggested connections with the book. Ask how changing a constraint would affect the system.', '[data-learning="taxonomy"]'],
  sessions: ['Reader', 'Recent passages and Start over',
    'Switch between discussions on this page using Recent passages. Start over clears the current discussion. Reloading or leaving the page clears these temporary reader conversations.', '.reader-session-select'],
  model: ['Reader', 'AI models and privacy',
    'AI requests include the selected text, nearby context and your preferences. Learning preferences lets you connect a personal model. Check the provider and its terms before connecting. Avoid remembering credentials on shared devices. Use free shared model switches back.', '.reader-preferences summary'],
  tour: ['Reader', 'Replay the guided tour',
    'Replay tour highlights the main reader controls. Use Back or Next to navigate. Skip tour or Escape closes it. You can always come back to Guides for a single feature.', '.reader-tour-replay'],
  progress: ['Reading progress', 'Mark a section and resume reading',
    'Use Mark as read at the end of a section. Continue takes you to the next unread section. The chapter checklist shows reading and practice separately. Scrolling saves a place without marking anything read. Return to the volume home page and choose Resume to continue.'],
  practice: ['Reading progress', 'Self-checks and practice recall',
    'Open a self-check in the chapter, choose an answer and select Check answer. Try again or read the explanation. For open questions, compare your answer with the book before choosing I recalled it or Review later. Review later saves a reminder without earning points. Sections without questions may offer Practice recall. My progress links back to missed material.', '.sq-dash-next a'],
  recheck: ['Reading progress', 'Practice again on a later day',
    'Review a miss now. After a correct answer or self-assessment, look for Practice again on a later local day. Try without the book first. A successful recheck earns a bonus once per question, even if you got it right the first time.', '.sq-dash-next a[href*="#sq-practice-"]'],
  rewards: ['Reading progress', 'XP, streaks and badges',
    'Earn XP for a first reading mark or first attempt. Answer correctly or recall it on a later day for a one-time bonus. Earning XP on consecutive local days builds your streak. Badges recognize participation. Choose Share on an earned badge to preview the card. Use Copy link for the public address or Preview caption to check the wording. X opens with a caption and link. LinkedIn gets the link only. Download the PNG to attach it, or use Share image if available. Nothing posts automatically.', '.sq-award button'],
  chapterAwards: ['Reading progress', 'Collect chapter badges',
    'Mark every tracked section as read to collect the chapter badge. Try all chapter questions to add a practice check. If there are no questions, try recall in each section. A successful retry on a later day adds a star, including self-assessed recall. These marks describe study activity. Open My progress to see chapter badges and collection milestones.', '.sq-chapters > summary'],
  checklist: ['Reading progress', 'Track chapters in this book',
    'Open Chapter checklist in My progress. A dotted ring means you started a chapter. A check means you earned its badge. The progress bar follows the whole book or your saved plan. Opening a link never marks anything read.', '.sq-chapter-checklist > summary'],
  plan: ['Reading progress', 'Set up a reading plan',
    'Open Reading plan, select chapters in this book and add optional due dates. Save plan to remember it here. Instructors can download a plan file for students. Import a plan, check the preview and save it before using it for a report.', '.sq-plan-open'],
  volumeReports: ['Reading progress', 'Download a reading report',
    'Choose Reading report in My progress. Select the current chapter or this book. For a volume report, use Assigned chapters only to follow your saved plan. Add your details and review the checklist before downloading the PDF. Reports are self-reported. Submit the file yourself.', '.sq-report-open'],
  league: ['Reading progress', 'Weekly leaderboard with friends',
    'Open Weekly leaderboard and choose an alias. Exchange score codes with friends studying the same volume. Paste an updated code to refresh a score. Scores are self-reported and restart each Monday. Leave leaderboard removes the local board without erasing reading progress.', '.sq-dash-board > summary'],
  backup: ['Reading progress', 'Back up and restore progress',
    'In My progress, choose Download backup before changing browsers or clearing site data. Confirm the file is in your downloads and keep it private. Use Restore backup to preview a file, check which volumes will be replaced and confirm only when ready. Study tools records and friends’ scores are separate. Without a backup, cleared local progress cannot be recovered.', '.sq-backup > summary'],
  autoBackup: ['Reading progress', 'Save progress to a private folder',
    'In supported browsers, open Back up or restore progress and choose a private folder. This page creates a file for all saved volumes and updates it as you study. Wait for the saved message before leaving. Reloading, leaving the page or changing progress in another tab stops updates. You can always use Download backup instead.', '.sq-backup > summary'],
  study: ['Study tools', 'Ask with chapter context',
    'Open Study tools from the reader. Use @ to add a section to your question. Check the attached context before sending. Study conversations and reader discussions have separate histories.', '.reader-study'],
  quizzes: ['Study tools', 'Quizzes and progress reports',
    'In Study tools, open the quiz controls to practice a section or review material together. Check feedback and revisit earlier quizzes. Study quiz results and reports have a separate history from the reading dashboard.', '.reader-study'],
  cards: ['Study tools', 'Flashcards and spaced review',
    'In Study tools, open Flashcards. Choose or create a deck, then add a question and answer. Try to recall each answer before revealing it. Rate how difficult it was to guide future review. Export decks separately before clearing site data.', '.reader-study'],
  graph: ['Study tools', 'Knowledge graph',
    'Open the knowledge graph in Study tools to explore links between concepts. Pick a connection and explain why it matters. Check the relationship in the book before relying on it as a prerequisite.', '.reader-study'],
  history: ['Study tools', 'Saved history and exports',
    'Review saved conversations in Study tools. Use its export controls for records you want to keep. These files can include personal content. Clearing site data removes browser records. A reading progress backup does not save study conversations.', '.reader-study'],
};

const original = new Set(['passages','preferences','explain','checks','taxonomy','sessions','model','tour','study','quizzes','cards','graph','history']);
const key = 'socratiq_guides_seen_v1';
const seen = new Set(original);
const styles = `
dialog.sq-guides {color-scheme:light;--ink:#19283f;--accent:var(--sq-accent,#8e1537);color:var(--ink);background:white;width:min(510px,94vw);height:min(680px,90dvh);box-sizing:border-box;overflow:hidden;border:none;border-radius:16px;margin:auto;padding:16px 20px;font:15px/1.5 system-ui,sans-serif;box-shadow:0 20px 64px #10203844}
dialog.sq-guides[open]{display:flex;flex-direction:column;gap:12px}
.sq-guides::backdrop{background:#10203877}
.sq-guides .sq-g-row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px}
.sq-guides strong{font-size:20px}
.sq-guides button,.sq-guides input{font:inherit;color:inherit;padding:8px 12px;background:white;border:1px solid #8190a1;border-radius:8px;min-height:40px}
.sq-guides button{cursor:pointer;font-size:14px;color:var(--accent);font-weight:650}
.sq-guides input{box-sizing:border-box;width:100%;font-size:16px}
.sq-guides .sq-g-list{overflow:auto;overscroll-behavior:contain;padding:4px;flex:1;min-height:0}
.sq-guides .sq-g-group{font-size:12px;color:var(--accent);text-transform:uppercase;letter-spacing:1px;font-weight:750;margin:14px 0 5px}
.sq-guides .sq-g-group:first-child{margin-top:0}
.sq-guides details{border-bottom:1px solid #dce2eb;margin:0}
.sq-guides summary{cursor:pointer;padding:11px 0;font:600 15px/1.5 system-ui;color:var(--ink)!important}
.sq-guides summary span{display:inline-block;margin-left:8px;font-size:12px;padding:1px 8px;background:#ffefc7;color:#744714;border-radius:12px}
.sq-guides p{font:inherit;color:#394b61;margin:0 0 12px}
.sq-guides details button{margin-bottom:12px}
.sq-guides :focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sq-guides [hidden]{display:none!important}
.sq-guides .sq-g-row:last-child{font-size:13px;color:#4b5c72}
`;

function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  if (tag === 'button') node.type = 'button';
  return node;
}

export function showGuide(start, trigger) {
  if (document.querySelector('dialog.sq-guides[open]')) return;
  try {
    const stored = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(stored)) for (const id of stored) if (Object.hasOwn(topics, id)) seen.add(id);
  } catch { /* Unavailable storage leaves dismissals in page memory. */ }
  const dialog = element('dialog', '', 'sq-guides');
  dialog.dataset.sqUi = dialog.dataset.socratiqIgnore = '';
  dialog.setAttribute('aria-label', 'SocratiQ guides');
  const head = element('div', '', 'sq-g-row');
  const close = element('button', 'Close');
  close.onclick = () => dialog.close();
  head.append(element('strong', 'SocratiQ guides'), close);
  const search = element('input');
  search.type = 'search';
  search.placeholder = 'Search guides';
  search.setAttribute('aria-label', 'Search guides');
  const list = element('div', '', 'sq-g-list');
  const footer = element('div', '', 'sq-g-row');
  const status = element('span');
  status.setAttribute('role', 'status');
  const dismiss = element('button', 'Mark all seen');
  footer.append(status, dismiss);
  const entries = [];
  const groups = new Map();
  const workspace = trigger.closest('dialog, .reader-panel');
  const byContext = Object.entries(topics);
  if (topics[start]) byContext.sort((a,b) => Number(b[1][0] === topics[start][0]) - Number(a[1][0] === topics[start][0]));
  for (const [id,[group,title,text,selector]] of byContext) {
    if (!groups.has(group)) {
      const heading = element('div', group, 'sq-g-group');
      groups.set(group, heading);
      list.append(heading);
    }
    const box = element('details');
    const summary = element('summary', title);
    const badge = element('span', 'New');
    badge.hidden = seen.has(id);
    if (!badge.hidden) summary.append(badge);
    box.append(summary, element('p', text));
    const target = selector && workspace?.querySelector(selector);
    if (target?.getClientRects().length) {
      const point = element('button', 'Show me');
      point.onclick = () => {
        dialog.close();
        const target = workspace?.querySelector(selector);
        if (!target?.getClientRects().length) return;
        target.scrollIntoView({block:'center', behavior:'instant'});
        target.focus({preventScroll:true});
        target.animate?.([{outline:'3px solid #ce7e15'}, {outline:'3px solid #ce7e15'}], 2400);
      };
      box.append(point);
    }
    box.ontoggle = () => { if (box.open && !seen.has(id)) mark([id]); };
    entries.push({id, group, badge, box, keywords: [group,title,text].join(' ').toLowerCase()});
    list.append(box);
  }
  function update() {
    const visible = entries.filter(e => !e.box.hidden);
    const unread = entries.filter(e => !seen.has(e.id)).length;
    status.textContent = visible.length ? visible.length + (visible.length === 1 ? ' guide' : ' guides') + (unread ? ' · ' + unread + ' new' : '') : 'No matches. Try another term.';
    dismiss.hidden = !unread;
  }
  function mark(ids) {
    ids.forEach(id => seen.add(id));
    for (const item of entries) if (seen.has(item.id)) item.badge.remove();
    try { localStorage.setItem(key, JSON.stringify([...seen])); } catch { /* Session only. */ }
    update();
  }
  dismiss.onclick = () => { mark(Object.keys(topics)); close.focus(); };
  search.oninput = () => {
    const query = search.value.trim().toLowerCase();
    for (const item of entries) item.box.hidden = !item.keywords.includes(query);
    for (const [group,heading] of groups) heading.hidden = !entries.some(e => e.group === group && !e.box.hidden);
    list.scrollTop = 0;
    update();
  };
  dialog.append(element('style', styles), head, search, list, footer);
  document.body.append(dialog);
  dialog.onclose = () => dialog.remove();
  trigger.focus({preventScroll:true});
  dialog.showModal();
  update();
}
