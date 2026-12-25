// Course planner (course-planner.qmd).
//
// The page holds no course data. Each volume's chapters, lectures, readings,
// ideas, and starting plans are in assets/planner/volN.json, which
// tools/course_planner.py writes from the book, the slides, and the syllabus.
//
// Two things change while the page is open, and the rest is derived from them:
//   book   the data file of the chosen volume
//   plan   the instructor's choices: the term, and one choice per chapter
// schedule() turns them into weeks of classes. The draw* functions put a
// schedule on the page; the functions under "the files a plan becomes" write
// the downloads from the same schedule. Everything runs in the browser.
//
// How to change the scheduling rule, and what the data must look like, is in
// instructors/README.md under "Maintaining the course planner".
(function () {
  "use strict";

  // In the browser this script runs the page. Under Node (tools/course_planner_check.js)
  // it exports start(), which builds a plan and its files with no page.
  const inNode = typeof module !== "undefined" && module.exports;
  const root = typeof document === "undefined" ? null : document.getElementById("course-planner");
  if (!root && !inNode) return;

  const HOME = "https://mlsysbook.ai/instructors/course-planner.html";
  const STORE = "mlsysbook-course-planner"; // the key of the saved plan in the browser's storage
  const WEEKDAYS = [[1, "Mon"], [2, "Tue"], [3, "Wed"], [4, "Thu"], [5, "Fri"]];
  const LIMITS = { weeks: [1, 30], minutes: [30, 240] }; // what the term fields accept
  // A chapter's choice, and the letter that stands for it in a saved plan.
  const CHOICE_LETTER = { all: "a", one: "o", read: "r", skip: "s" };
  const LETTER_CHOICE = Object.fromEntries(Object.entries(CHOICE_LETTER).map(([choice, letter]) => [letter, choice]));
  // The days a class meets when a syllabus only says how many classes a week it assumes.
  const USUAL_DAYS = { 1: [1], 2: [1, 3], 3: [1, 3, 5], 4: [1, 2, 3, 4], 5: [1, 2, 3, 4, 5] };

  let book = null; // the volume's data file
  let plan = null; // { vol, weeks, days, minutes, start, overview, offWeeks, offClasses, offLabels, newWeekPerChapter, choice, shareWeek }
  // offWeeks is a list of week numbers; offClasses a list of [week, class of that week], such as [5, 2];
  // offLabels names either kind, keyed "9" or "5.2", such as { "5.2": "midterm" }.
  let notice = ""; // why a saved plan could not be reopened as it was; shown until the next visit
  let hubRelease = ""; // the Instructor Hub release the page was published as, such as "0.2.0"; empty on a preview

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : /s$/.test(word) ? "es" : "s"}`;
  const link = (url, label) => (url ? `<a href="${esc(url)}">${label}</a>` : "");
  const within = (value, [low, high]) => Number.isInteger(value) && value >= low && value <= high;
  const chapter = (num) => book.chapters.find((c) => c.num === num);
  const isTaught = (num) => plan.choice[num] === "all" || plan.choice[num] === "one";
  const deckMinutes = () => book.volume.deck_minutes; // the length every deck of the volume is written for

  // ---- the plan: starting plans, saved plans, and the browser's storage ------

  // The term settings a plan keeps when its chapters are replaced.
  const termOf = (p) => ({ days: p.days, minutes: p.minutes, start: p.start, overview: p.overview, offWeeks: p.offWeeks, offClasses: p.offClasses, offLabels: p.offLabels, newWeekPerChapter: p.newWeekPerChapter });

  function planFromPreset(preset) {
    return { vol: book.volume.id, weeks: preset.weeks, days: (USUAL_DAYS[book.volume.classes_per_week] || [1, 3]).slice(),
             minutes: book.volume.class_minutes, start: "", overview: false, offWeeks: [], offClasses: [], offLabels: {}, newWeekPerChapter: true,
             choice: Object.assign({}, preset.states), shareWeek: preset.join.slice() };
  }

  const validDate = (s) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
    const [y, m, d] = s.split("-").map(Number), date = new Date(y, m - 1, d);
    return date.getFullYear() === y && date.getMonth() === m - 1 && date.getDate() === d;
  };
  // What an instructor types for weeks and classes without lectures, as plan fields.
  // Entries are separated by commas: "9" is week 9, "5.2" is the second class of week 5,
  // and any words after the number are its label ("9 spring break, 5.2 midterm").
  // An entry that is neither is left out.
  // A label keeps letters, digits, spaces, hyphens, and apostrophes, and at most 40 characters.
  const cleanLabel = (text) => Array.from(String(text).replace(/[^\p{L}\p{N} '-]/gu, "").trim()).slice(0, 40).join("").trim();
  function noLecturesFrom(text) {
    const weeks = new Set(), classes = new Map(), offLabels = {};
    String(text).split(/[,;\n]+/).forEach((entry) => {
      const m = /^\s*(\d{1,2})(?:\.(\d))?(?:\s+(.*))?\s*$/.exec(entry);
      if (!m || !within(Number(m[1]), LIMITS.weeks) || (m[2] !== undefined && !within(Number(m[2]), [1, 5]))) return;
      const key = m[2] ? `${Number(m[1])}.${m[2]}` : String(Number(m[1]));
      if (m[2]) classes.set(key, [Number(m[1]), Number(m[2])]); else weeks.add(Number(m[1]));
      if (cleanLabel(m[3] || "")) offLabels[key] = cleanLabel(m[3]);
    });
    return { offWeeks: [...weeks].sort((a, b) => a - b), offClasses: [...classes.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]), offLabels };
  }
  // The same, written back the way it is typed.
  const noLecturesText = (p) => [...p.offWeeks.map((n) => [n, 0]), ...p.offClasses].sort((a, b) => a[0] - b[0] || a[1] - b[1])
    .map(([week, cls]) => { const key = cls ? `${week}.${cls}` : String(week); return p.offLabels[key] ? `${key} ${p.offLabels[key]}` : key; }).join(", ");

  // A saved plan is thirteen fields joined by "_":
  //   volume, chapter-list mark, weeks, meeting days, overview (0/1),
  //   one letter per chapter, one 0/1 per chapter (shares the week before),
  //   first day or 0, minutes per class, weeks without lectures or 0,
  //   a new week per chapter (0/1), classes without a lecture or 0 (5c2 is
  //   the second class of week 5), and their labels or 0 (5.2=midterm)
  function encode(p) {
    const letters = book.chapters.map((c) => CHOICE_LETTER[p.choice[c.num]] || "s").join("");
    const shares = book.chapters.map((c) => (p.shareWeek.includes(c.num) ? 1 : 0)).join("");
    return [p.vol, book.volume.chapter_list, p.weeks, p.days.join(""), p.overview ? 1 : 0, letters, shares,
            p.start || "0", p.minutes, p.offWeeks.join(".") || "0", p.newWeekPerChapter ? 1 : 0,
            p.offClasses.map(([week, cls]) => `${week}c${cls}`).join(".") || "0",
            Object.keys(p.offLabels).map((key) => `${key}=${encodeURIComponent(p.offLabels[key])}`).join("~") || "0"].join("_");
  }

  // The fields of a saved plan, or null when the text is not one. Every field
  // must be written exactly as encode() writes it, so a plan that was cut short
  // or altered is refused whole and never opened as a different plan.
  function decode(text) {
    const f = String(text || "").split("_");
    if (f.length !== 13 || !/^vol\d$/.test(f[0])) return null;
    const weeks = Number(f[2]), minutes = Number(f[8]), offWeeks = f[9] === "0" ? [] : f[9].split(".").map(Number);
    const asWritten = /^[1-9]\d?$/.test(f[2]) && /^1?2?3?4?5?$/.test(f[3]) && f[3] !== "" && /^[01]$/.test(f[4]) &&
      /^[aors]+$/.test(f[5]) && /^[01]+$/.test(f[6]) && f[5].length === f[6].length && (f[7] === "0" || validDate(f[7])) &&
      /^[1-9]\d{1,2}$/.test(f[8]) && /^(0|[1-9]\d?(\.[1-9]\d?)*)$/.test(f[9]) && /^[01]$/.test(f[10]) &&
      within(weeks, LIMITS.weeks) && within(minutes, LIMITS.minutes) && offWeeks.every((n, i) => within(n, LIMITS.weeks) && (i === 0 || n > offWeeks[i - 1])) &&
      /^(0|[1-9]\d?c[1-5](\.[1-9]\d?c[1-5])*)$/.test(f[11]) && /^(0|\d{1,2}(\.[1-5])?=[A-Za-z0-9%' -]+(~\d{1,2}(\.[1-5])?=[A-Za-z0-9%' -]+)*)$/.test(f[12]);
    if (!asWritten) return null;
    const offClasses = f[11] === "0" ? [] : f[11].split(".").map((entry) => entry.split("c").map(Number));
    const offLabels = {};
    try {
      if (f[12] !== "0") {
        f[12].split("~").forEach((entry) => {
          const at = entry.indexOf("="), key = entry.slice(0, at), label = decodeURIComponent(entry.slice(at + 1));
          if (key in offLabels || encodeURIComponent(label) !== entry.slice(at + 1)) throw new Error("not as written");
          offLabels[key] = label;
        });
      }
    } catch (e) { return null; }
    const known = new Set([...offWeeks.map(String), ...offClasses.map(([week, cls]) => `${week}.${cls}`)]);
    const inOrder = offClasses.every(([week, cls], i) => within(week, LIMITS.weeks) && (i === 0 || week > offClasses[i - 1][0] || (week === offClasses[i - 1][0] && cls > offClasses[i - 1][1])));
    if (!inOrder || Object.keys(offLabels).some((key) => !known.has(key) || offLabels[key] !== cleanLabel(offLabels[key]) || !offLabels[key])) return null;
    return { vol: f[0], chapterList: f[1], weeks, days: f[3].split("").map(Number), overview: f[4] === "1",
             letters: f[5], shares: f[6], start: f[7] === "0" ? "" : f[7], minutes, offWeeks, offClasses, offLabels, newWeekPerChapter: f[10] === "1" };
  }

  // The plan a saved plan describes for this book, and a notice when it could
  // not be reopened as it was. Null when it is for another book.
  function planFromSaved(saved) {
    if (!saved || saved.vol !== book.volume.id) return null;
    const term = Object.assign({ weeks: saved.weeks }, termOf(saved));
    // Chapter choices are stored by position. A plan saved for a different list
    // of chapters keeps its term and takes the first starting plan's choices,
    // and the page says so, instead of applying choices to the wrong chapters.
    if (saved.chapterList !== book.volume.chapter_list || saved.letters.length !== book.chapters.length) {
      return { plan: Object.assign(planFromPreset(book.plans[0]), term),
               notice: `This plan was saved before the chapter list of ${book.volume.number} changed, so its chapter choices could not be matched to today's chapters. ` +
                 `Your term settings are kept, and the chapters below are the "${book.plans[0].label}" starting plan. Choose the chapters again, then save a new link.` };
    }
    const choice = {}, shareWeek = [];
    book.chapters.forEach((c, i) => {
      let chosen = LETTER_CHOICE[saved.letters[i]];
      if ((chosen === "one" || chosen === "all") && !c.lectures.length) chosen = "read"; // the chapter lost its deck
      if (chosen === "one" && c.lectures.length === 1) chosen = "all"; // one deck is all of them
      choice[c.num] = chosen;
      if (saved.shares[i] === "1") shareWeek.push(c.num);
    });
    return { plan: Object.assign(term, { vol: saved.vol, choice, shareWeek }), notice: "" };
  }

  // ---- the schedule a plan implies -------------------------------------------

  // A class holds as many lectures as fit its length, and at least one.
  const lecturesPerClass = () => Math.max(1, Math.floor(plan.minutes / deckMinutes()));

  const chapterUrl = (num) => (chapter(num) || {}).book_url || "";
  // What to read for one deck: its own sections, then sections of other chapters as background.
  const readsOf = (c, lec) => [{ text: lec.read || `Chapter ${c.num}, in full`, url: c.book_url }]
    .concat(lec.background.map((b) => ({ text: `${b.sections} for background`, url: chapterUrl(b.chapter) })));

  // The class meetings a chapter gets under its choice. A meeting is
  //   { num, label, decks, lecture, reads }
  // where `lecture` is the one deck it presents, or null when it condenses several.
  function chapterMeetings(c) {
    const chosen = plan.choice[c.num];
    if (chosen === "all") return c.lectures.map((lec) => ({ num: c.num, label: lec.title, decks: [lec], lecture: lec, reads: readsOf(c, lec) }));
    if (chosen === "one" && c.lectures.length) {
      return [{ num: c.num, label: `${c.title} (${c.lectures.length} lectures condensed into one)`, decks: c.lectures, lecture: null,
                reads: [{ text: `Chapter ${c.num}, in full`, url: c.book_url }] }];
    }
    return [];
  }

  // The overview lecture belongs to no chapter (num 0); the sections it names are its reading.
  const overviewMeeting = () => ({ num: 0, label: book.overview.title, decks: [book.overview], lecture: book.overview, first: true,
    reads: book.overview.background.map((b) => ({ text: b.sections, url: chapterUrl(b.chapter) })) });

  // Where the term starts: the Monday of its first week, and the earliest
  // weekday (1 = Monday) a class may fall on in that week, which is the weekday
  // of the first day of term. A first day after the week's last class, or on a
  // weekend, moves the first week to the next one.
  function termStart() {
    if (!plan.start) return { monday: null, earliestWeekday: 1 };
    const [y, m, d] = plan.start.split("-").map(Number);
    const weekday = ((new Date(y, m - 1, d).getDay() + 6) % 7) + 1; // 1 = Monday ... 7 = Sunday
    const classLeft = plan.days.some((day) => day >= weekday);
    return { monday: new Date(y, m - 1, d - (weekday - 1) + (classLeft ? 0 : 7)), earliestWeekday: classLeft ? weekday : 1 };
  }

  // The plan as weeks of classes. The rule, in order:
  //   1. A week has one class on each meeting day. The first week has only the
  //      classes on or after the first day of term. A week listed as having
  //      no lectures has none.
  //   2. A class holds as many lectures as fit its length (lecturesPerClass).
  //   3. Chapters are taught in book order. A chapter starts a new week unless
  //      it is set to share the week of the chapter before it, or the plan
  //      runs lectures back to back (plan.newWeekPerChapter is off).
  //   4. Lectures fill classes in order. A class no lecture reaches stays open.
  //   5. A chapter assigned as reading is listed in the week of the last class before it.
  // Returns { lectures, weeks: [{ meetings, reading, off, days, openDays, open }], weeksUsed, openClasses, weekWasFull }.
  // `days` are the week's class days that can hold a lecture; `noLecture` lists the classes the
  // instructor set aside ([{ day, label }]); `openDays` are the days left without a lecture, and
  // `open` is how many there are.
  // `lectures` lists every placed meeting in order; each week's `meetings` holds the same objects.
  // A placed meeting has `day` (its weekday) and `first` (true for a chapter's first lecture,
  // where its optional papers are listed, and its study sheet in the page's table).
  function schedule() {
    const perClass = lecturesPerClass(), earliestWeekday = termStart().earliestWeekday, offWeeks = new Set(plan.offWeeks);
    const weeks = [], lectures = [];
    const lastWeekOf = {}; // chapter number -> index of the week of its last lecture
    const weekWasFull = new Set(); // chapters set to share a week that had no class left for them
    const weekAt = (i) => { // rule 1; weeks are made as they are reached
      while (weeks.length <= i) {
        const n = weeks.length, off = offWeeks.has(n + 1);
        const inTerm = off ? [] : plan.days.filter((day) => n > 0 || day >= earliestWeekday);
        // A class listed as having no lecture: [5, 2] is the second class week 5 has. In a first
        // week that starts midweek, the first class is the first one on or after the first day.
        const noLecture = plan.offClasses.filter(([week]) => week === n + 1).map(([, cls]) => ({ day: inTerm[cls - 1], label: plan.offLabels[`${n + 1}.${cls}`] || "" }))
          .filter((skipped) => skipped.day !== undefined);
        weeks.push({ meetings: [], reading: [], off, noLecture, days: inTerm.filter((day) => !noLecture.some((skipped) => skipped.day === day)) });
      }
      return weeks[i];
    };

    // Rules 2 and 4: a cursor walks the classes of the term.
    let w = 0, classInWeek = 0, lecturesInClass = 0;
    const startNextWeek = () => { w += 1; classInWeek = 0; lecturesInClass = 0; };
    const place = (meeting) => {
      if (lecturesInClass >= perClass) { classInWeek += 1; lecturesInClass = 0; }
      while (classInWeek >= weekAt(w).days.length) startNextWeek();
      const placed = Object.assign({ day: weekAt(w).days[classInWeek] }, meeting);
      weekAt(w).meetings.push(placed);
      lectures.push(placed);
      lecturesInClass += 1;
      lastWeekOf[meeting.num] = w;
    };

    // Rule 3. The overview lecture is no chapter, so the first chapter follows it in the same week.
    if (plan.overview && book.overview) place(overviewMeeting());
    let previousTaught = null; // the chapter taught before the current one
    book.chapters.forEach((c) => {
      const meetings = chapterMeetings(c);
      if (!meetings.length) return;
      const shares = plan.shareWeek.includes(c.num);
      const midWeek = classInWeek > 0 || lecturesInClass > 0;
      if (plan.newWeekPerChapter && previousTaught !== null && !shares && midWeek) startNextWeek();
      meetings.forEach((meeting, i) => {
        place(Object.assign(meeting, { first: i === 0 }));
        if (i === 0 && plan.newWeekPerChapter && shares && previousTaught !== null && w !== lastWeekOf[previousTaught]) weekWasFull.add(c.num);
      });
      previousTaught = c.num;
    });
    const weeksWithLectures = lectures.length ? w + 1 : 0;

    // Rule 5. Reading set before the first chapter is taught goes in the first week that has
    // classes, or in the overview lecture's week when the plan opens with one.
    let readingWeek = 0;
    while (!weekAt(readingWeek).days.length) readingWeek += 1;
    book.chapters.forEach((c) => {
      if (lastWeekOf[c.num] !== undefined) readingWeek = lastWeekOf[c.num];
      else if (plan.choice[c.num] === "read") weekAt(readingWeek).reading.push(c.num);
    });

    // Every week of the term is listed, and any week past it that the plan needs.
    weekAt(Math.max(plan.weeks, weeksWithLectures, 1) - 1);
    const weeksUsed = weeks.reduce((n, week, i) => (week.meetings.length || week.reading.length ? i + 1 : n), 0);
    let openClasses = 0;
    weeks.forEach((week, i) => {
      week.openDays = week.days.filter((day) => !week.meetings.some((m) => m.day === day));
      week.open = week.openDays.length;
      if (i < plan.weeks) openClasses += week.open;
    });
    return { lectures, weeks: weeks.slice(0, Math.max(plan.weeks, weeksUsed)), weeksUsed, openClasses, weekWasFull };
  }

  // The count of weeks, the advice when the plan does not fit, and notes about class length.
  function budget(sched) {
    const over = sched.weeksUsed > plan.weeks, perClass = lecturesPerClass();
    const notes = [];
    if (perClass > 1) {
      const withRoom = sched.weeks.reduce((n, week) => n + week.days.filter((day) => {
        const held = week.meetings.filter((m) => m.day === day).length;
        return held > 0 && held < perClass;
      }).length, 0);
      notes.push(`Your ${plan.minutes}-minute class holds ${perClass} lectures of ${deckMinutes()} minutes${withRoom ? `; ${plural(withRoom, "class")} with a lecture ${withRoom === 1 ? "has" : "have"} room for another` : ""}.`);
    }
    if (perClass === 1 && plan.minutes >= deckMinutes()) notes.push(plan.minutes > deckMinutes()
      ? `Each lecture is written for ${deckMinutes()} minutes, so your ${plan.minutes}-minute class holds one with ${plan.minutes - deckMinutes()} minutes to spare.`
      : `Each lecture is written for ${deckMinutes()} minutes, the length of your class.`);
    const coreMinutes = sched.lectures.flatMap((m) => m.decks.map((d) => d.core_minutes)).filter(Boolean);
    if (plan.minutes < deckMinutes() && coreMinutes.length) {
      notes.push(`Each lecture is written for ${deckMinutes()} minutes and is counted here as one ${plan.minutes}-minute class, so every lecture needs trimming: its slides marked core alone take ${Math.round(Math.min(...coreMinutes))} to ${Math.round(Math.max(...coreMinutes))} minutes${Math.max(...coreMinutes) > plan.minutes ? ", so some lectures need cuts even among those" : ""}. If you would rather let lectures run over into the next class, count on fewer open classes than shown.`);
    }
    const condensed = sched.lectures.filter((m) => m.decks.length > 1).length;
    if (condensed) notes.push(`${plural(condensed, "lecture")} ${condensed === 1 ? "condenses" : "condense"} a chapter's decks into one, which is more slides than one lecture's time holds; choose what to keep.`);
    if (!plan.newWeekPerChapter && !over && sched.openClasses) notes.push("Run back to back, the lectures leave every open class at the end of the term.");
    const dated = sched.weeks.flatMap((week, i) => week.meetings.map((m) => dateOf(i, m.day))).filter(Boolean);
    if (dated.length) notes.push(`First class ${longDate(dated[0])}, last class ${longDate(dated[dated.length - 1])}.`);

    // Advice names only what this plan can still do.
    const advice = ["Cut a chapter"];
    if (plan.overview && book.overview) advice.push("drop the course overview lecture");
    if (book.chapters.some((c) => plan.choice[c.num] === "all" && c.lectures.length > 1)) advice.push("give one a single lecture");
    if (plan.newWeekPerChapter && plan.days.length * perClass > 1) advice.push("let two share a week");
    if (plan.newWeekPerChapter) advice.push("run lectures back to back");
    // A class listed for a week that has fewer classes is set aside nowhere, so the page says so.
    const unplaced = plan.offClasses.filter(([week, cls]) => !plan.offWeeks.includes(week) && week <= sched.weeks.length && cls > sched.weeks[week - 1].days.length + sched.weeks[week - 1].noLecture.length)
      .map(([week, cls]) => `${week}.${cls}`);
    if (unplaced.length) notes.push(`${unplaced.join(", ")} ${unplaced.length === 1 ? "was" : "were"} not set aside: ${unplaced.length === 1 ? "that week has" : "those weeks have"} fewer classes.`);
    const offInTerm = plan.offWeeks.filter((n) => n <= plan.weeks).length;
    const setAside = sched.weeks.slice(0, plan.weeks).reduce((n, week) => n + week.noLecture.length, 0);
    const besides = [offInTerm ? `${plural(offInTerm, "week")}` : "", setAside ? `${plural(setAside, "class")}` : ""].filter(Boolean).join(" and ");
    const oneOf = advice.length > 1 ? `${advice.slice(0, -1).join(", ")}, or ${advice[advice.length - 1]}` : advice[0];
    return { over, weeksUsed: sched.weeksUsed, openClasses: sched.openClasses, notes,
      head: over ? `The plan runs ${plural(sched.weeksUsed, "week")} and the term has ${plan.weeks}.` : `${sched.weeksUsed} of ${plural(plan.weeks, "week")} used, ${plural(sched.lectures.length, "lecture")} planned.`,
      rest: over ? `${plan.newWeekPerChapter && sched.openClasses ? `Starting chapters in new weeks leaves ${plural(sched.openClasses, "class")} of the term open. ` : ""}${oneOf}.` : `${plural(sched.openClasses, "class")} left open for labs, exams, review, or guests${besides ? `, besides the ${besides} you set aside` : ""}.` };
  }

  // Ideas whose home chapter is skipped or left to reading, and the chapters that use them:
  //   skipped, readOnly   home chapter number -> [{ idea, users }]
  //   usesSkipped         chapter number -> how many ideas it uses from skipped chapters
  function leftOut() {
    const skipped = {}, readOnly = {}, usesSkipped = {};
    book.ideas.forEach((idea) => {
      const home = plan.choice[idea.owner];
      if (home === "all" || home === "one") return;
      // An idea from a skipped chapter matters to every chapter still in the plan;
      // one left to reading matters only to the chapters taught in class.
      const users = idea.used_in.filter((n) => (home === "skip" ? plan.choice[n] !== "skip" : isTaught(n)));
      if (!users.length) return;
      const group = home === "skip" ? skipped : readOnly;
      (group[idea.owner] = group[idea.owner] || []).push({ idea, users });
      if (home === "skip") users.forEach((n) => { usesSkipped[n] = (usesSkipped[n] || 0) + 1; });
    });
    return { skipped, readOnly, usesSkipped };
  }

  function dateOf(weekIndex, day) {
    const monday = termStart().monday;
    return monday ? new Date(monday.getFullYear(), monday.getMonth(), monday.getDate() + 7 * weekIndex + (day - 1)) : null;
  }
  const dayName = (day) => WEEKDAYS[day - 1][1];
  const longDate = (date) => date.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
  const shortDate = (date) => date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  const isoDate = (date) => `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  // The dates a week without lectures covers, and one line per open class of a week.
  const weekSpan = (weekIndex) => (dateOf(weekIndex, 1) ? `${shortDate(dateOf(weekIndex, 1))} to ${shortDate(dateOf(weekIndex, 5))}` : "");
  const noLectures = (weekIndex) => `No lectures this week${weekSpan(weekIndex) ? ` (${weekSpan(weekIndex)})` : ""}${plan.offLabels[weekIndex + 1] ? `: ${plan.offLabels[weekIndex + 1]}` : ""}`;
  // One line per class set aside in a week: "Mar 4: no lecture (midterm)".
  const setAsideLines = (week, weekIndex) => week.noLecture.map(({ day, label }) =>
    `${dateOf(weekIndex, day) ? shortDate(dateOf(weekIndex, day)) : dayName(day)}: no lecture${label ? ` (${label})` : ""}`);
  const openLines = (week, weekIndex) => (dateOf(weekIndex, 1)
    ? week.openDays.map((day) => `${shortDate(dateOf(weekIndex, day))}: open class`)
    : week.open ? [plural(week.open, "open class")] : []);
  const readText = (meeting) => meeting.reads.map((r) => r.text).join("; ");
  const papersOf = (num) => book.papers[num] || [];

  // ---- the files a plan becomes ----------------------------------------------
  // Each takes the schedule, so the folder's files all describe the same one.

  const title = () => `${book.volume.course}: ${plan.weeks}-week plan`;

  function syllabusText(sched, withFurtherReading) {
    const gaps = leftOut(), out = [];
    out.push(`# ${title()}`, "",
      `Built with the MLSysBook course planner from ${book.volume.number}, *${book.volume.title}* (https://mlsysbook.ai/).`,
      `${plural(plan.weeks, "week")}, ${plural(plan.days.length, "class")} a week of ${plan.minutes} minutes, ${plural(sched.lectures.length, "lecture")} planned.` +
      (plan.minutes < deckMinutes() ? ` Each lecture is written for ${deckMinutes()} minutes and needs trimming to fit.` : "") +
      (lecturesPerClass() > 1 ? ` A class holds ${lecturesPerClass()} lectures of ${deckMinutes()} minutes, so two entries with the same date share one class.` : ""), "");
    sched.weeks.forEach((week, i) => {
      out.push(`## Week ${i + 1}`, "");
      week.meetings.forEach((m) => {
        const when = dateOf(i, m.day), c = chapter(m.num);
        out.push(`- **${when ? shortDate(when) + ": " : ""}${m.label}**`);
        if (m.reads.length) out.push(`  - Read before class: ${m.reads.map((r) => (r.url ? `${r.text} (${r.url})` : r.text)).join("; ")}`);
        m.decks.flatMap((d) => d.goals).forEach((goal) => out.push(`  - Goal: ${goal}`));
        const after = m.decks.flatMap((d) => d.after_class);
        if (after.length) out.push(`  - After class, from the deck's closing slide: ${after.join("; ")}`);
        if (withFurtherReading) m.decks.flatMap((d) => d.further_reading).forEach((cite) => out.push(`  - Further reading: ${cite}`));
        m.decks.forEach((d) => out.push(`  - Slides: ${d.pptx}`, ...(d.pdf ? [`  - Slides as PDF: ${d.pdf}`] : []), ...(d.notes ? [`  - Lecture notes for students: ${d.notes}`] : [])));
        if (c && c.sheet_url) out.push(`  - Study sheet: ${c.sheet_url}`);
      });
      week.reading.forEach((n) => {
        out.push(`- Reading only: Chapter ${n}, ${chapter(n).title} (${chapter(n).book_url})`);
        papersOf(n).forEach((paper) => out.push(`- Optional paper: ${paper}`));
      });
      week.meetings.filter((m) => m.first).forEach((m) => papersOf(m.num).forEach((paper) => out.push(`- Optional paper: ${paper}`)));
      if (week.off) out.push(`- ${noLectures(i)}`);
      else [...setAsideLines(week, i), ...openLines(week, i)].forEach((line) => out.push(`- ${line}`));
      out.push("");
    });
    const list = (group, heading) => {
      const homes = Object.keys(group).map(Number).sort((a, b) => a - b);
      if (!homes.length) return;
      out.push(`## ${heading}`, "");
      homes.forEach((n) => group[n].forEach(({ idea, users }) =>
        out.push(`- ${idea.name} (Chapter ${n}, ${chapter(n).title}), used in ${users.map((u) => `Chapter ${u}`).join(", ")}${idea.claim ? `. ${idea.claim}` : ""}`)));
      out.push("");
    };
    list(gaps.skipped, "Ideas from skipped chapters that this plan still uses");
    list(gaps.readOnly, "Ideas left to reading that lectures use");
    return out.join("\n");
  }

  // The syllabus with each deck's further reading, under instructions for an assistant.
  function assistantBrief(sched) {
    return ["You are helping an instructor prepare a course from the open textbook *Machine Learning Systems* (https://mlsysbook.ai/).",
      "Below is the plan they chose: each class with its reading and goals, and the ideas the plan leaves out.",
      "Ask what the students already know and how the course is assessed before you assume either. Then offer to draft the syllabus with weekly outcomes, to say where each left-out idea can be introduced in ten minutes or less, and to write practice questions for a week of their choice.",
      "Treat the 'used in' lists as hints: they record that a chapter uses an idea, not that it cannot be taught without it.", "", "---", "",
      syllabusText(sched, true)].join("\n");
  }

  // One row per lecture, per chapter assigned as reading, per open class, per class set aside
  // (its label is the title), and per week listed as having no lectures (dated with its Monday).
  // To add a column, add its name to the first row and a value to each of the five kinds of row.
  // The last column is the chapter to read from; for the overview lecture, each chapter its reading names.
  function scheduleCsv(sched) {
    const cell = (v) => `"${String(v == null ? "" : v).replace(/"/g, '""')}"`;
    const several = (values) => values.filter(Boolean).join(" | ");
    const rows = [["week", "date", "day", "kind", "title", "written_for_minutes", "read", "optional_papers", "slides_pptx", "slides_pdf", "notes_pdf", "study_sheet", "chapter"]];
    sched.weeks.forEach((week, i) => {
      week.meetings.forEach((m) => {
        const when = dateOf(i, m.day), c = chapter(m.num);
        rows.push([i + 1, when ? isoDate(when) : "", dayName(m.day), "lecture", m.label, m.decks.reduce((n, d) => n + (d.minutes || 0), 0), readText(m),
          m.first ? several(papersOf(m.num)) : "", several(m.decks.map((d) => d.pptx)), several(m.decks.map((d) => d.pdf)), several(m.decks.map((d) => d.notes)),
          c ? c.sheet_url : "", c ? c.book_url : several([...new Set(m.reads.map((r) => r.url))])]);
      });
      week.reading.forEach((n) => rows.push([i + 1, "", "", "reading", chapter(n).title, "", `Chapter ${n}, in full`, several(papersOf(n)), "", "", "", chapter(n).sheet_url, chapter(n).book_url]));
      const blank = ["", "", "", "", "", "", "", "", ""];
      week.openDays.forEach((day) => rows.push([i + 1, dateOf(i, day) ? isoDate(dateOf(i, day)) : "", dayName(day), "open class", ...blank]));
      week.noLecture.forEach(({ day, label }) => rows.push([i + 1, dateOf(i, day) ? isoDate(dateOf(i, day)) : "", dayName(day), "no lecture", label, ...blank.slice(1)]));
      if (week.off) rows.push([i + 1, dateOf(i, 1) ? isoDate(dateOf(i, 1)) : "", "", "no lectures", plan.offLabels[i + 1] || "", ...blank.slice(1)]);
    });
    return rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
  }

  // What students read each week, to post as it is.
  function readingList(sched) {
    const out = [`# ${book.volume.course}: reading list`, "", `From ${book.volume.number}, *${book.volume.title}* (https://mlsysbook.ai/). Read each entry's sections before the class it is listed under.`, ""];
    sched.weeks.forEach((week, i) => {
      const items = [];
      week.meetings.forEach((m) => {
        if (!m.reads.length) return;
        const when = dateOf(i, m.day);
        items.push(`- ${when ? shortDate(when) + ": " : ""}${m.label}: ${m.reads.map((r) => (r.url ? `[${r.text}](${r.url})` : r.text)).join("; ")}`);
        const after = m.decks.flatMap((d) => d.after_class);
        if (after.length) items.push(`  - After class: ${after.join("; ")}`);
        if (m.first) papersOf(m.num).forEach((paper) => items.push(`  - Optional paper: ${paper}`));
      });
      week.reading.forEach((n) => {
        items.push(`- [${chapter(n).title}](${chapter(n).book_url}), Chapter ${n}, in full (not covered in class)`);
        papersOf(n).forEach((paper) => items.push(`  - Optional paper: ${paper}`));
      });
      if (week.off) items.push(`- ${noLectures(i)}`);
      if (items.length) out.push(`## Week ${i + 1}`, "", ...items, "");
    });
    return out.join("\n");
  }

  // One all-day event per lecture and per labeled class without one. Only called when the plan has a first day.
  function calendarIcs(sched) {
    const clean = (s) => String(s).replace(/\\/g, "\\\\").replace(/;/g, "\\;").replace(/,/g, "\\,").replace(/\r?\n/g, "\\n");
    // The format allows 75 bytes a line, counted as UTF-8; a longer line continues on the next after a space.
    const utf8Bytes = (ch) => { const point = ch.codePointAt(0); return point < 0x80 ? 1 : point < 0x800 ? 2 : point < 0x10000 ? 3 : 4; };
    const fold = (line) => {
      let out = "", used = 0;
      for (const ch of line) {
        if (used + utf8Bytes(ch) > 75) { out += "\r\n "; used = 1; }
        out += ch;
        used += utf8Bytes(ch);
      }
      return out;
    };
    const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+/, "");
    const compact = (date) => isoDate(date).replace(/-/g, "");
    const code = encode(plan);
    const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//MLSysBook//Course Planner//EN", "CALSCALE:GREGORIAN", `X-WR-CALNAME:${clean(book.volume.course)}`];
    sched.weeks.forEach((week, i) => week.meetings.forEach((m, k) => {
      const when = dateOf(i, m.day);
      const dayAfter = new Date(when.getFullYear(), when.getMonth(), when.getDate() + 1);
      const about = [m.reads.length ? `Read before class: ${readText(m)}` : "", ...new Set(m.reads.map((r) => r.url)), ...m.decks.map((d) => `Slides: ${d.pptx}`)].filter(Boolean);
      lines.push("BEGIN:VEVENT", `UID:${code}-${i}-${k}@mlsysbook.ai`, `DTSTAMP:${stamp}`,
        `DTSTART;VALUE=DATE:${compact(when)}`, `DTEND;VALUE=DATE:${compact(dayAfter)}`, `SUMMARY:${clean(m.label)}`,
        `DESCRIPTION:${clean(about.join("\n"))}`, "TRANSP:TRANSPARENT", "END:VEVENT");
    }));
    sched.weeks.forEach((week, i) => week.noLecture.filter((skipped) => skipped.label).forEach(({ day, label }) => {
      const when = dateOf(i, day), dayAfter = new Date(when.getFullYear(), when.getMonth(), when.getDate() + 1);
      lines.push("BEGIN:VEVENT", `UID:${code}-${i}-day${day}@mlsysbook.ai`, `DTSTAMP:${stamp}`,
        `DTSTART;VALUE=DATE:${compact(when)}`, `DTEND;VALUE=DATE:${compact(dayAfter)}`, `SUMMARY:${clean(label)}`, "DESCRIPTION:No lecture", "TRANSP:TRANSPARENT", "END:VEVENT");
    }));
    lines.push("END:VCALENDAR");
    return lines.map(fold).join("\r\n") + "\r\n";
  }

  // Every file the plan uses, under the week it is first needed: [{ week, folder, url, name, label }].
  function fileList(sched) {
    const out = [], seen = new Set();
    sched.weeks.forEach((week, i) => {
      const add = (url, label) => { if (url && !seen.has(url)) { seen.add(url); out.push({ week: i + 1, folder: `week-${String(i + 1).padStart(2, "0")}`, url, name: url.split("/").pop(), label }); } };
      week.meetings.forEach((m) => {
        m.decks.forEach((d) => { add(d.pptx, `${d.title}: slides`); add(d.pdf, `${d.title}: slides as PDF`); add(d.notes, `${d.title}: lecture notes for students`); });
        if (chapter(m.num)) add(chapter(m.num).sheet_url, `${chapter(m.num).title}: study sheet`);
      });
      week.reading.forEach((n) => add(chapter(n).sheet_url, `${chapter(n).title}: study sheet`));
    });
    return out;
  }

  function fetchScript(sched, shell) {
    const files = fileList(sched);
    if (shell === "sh") {
      return ["#!/bin/sh", `# Fetches the ${files.length} slide decks, lecture notes, and study sheets of this plan`,
        "# into one folder per week, next to this script. Run it again to refresh them.",
        "#   sh get-materials.sh        every week", "#   sh get-materials.sh 1 3    weeks 1 to 3 only",
        'cd "$(dirname "$0")" || exit 1', "first=${1:-1}", "last=${2:-999}",
        'fetch() { [ "$1" -ge "$first" ] && [ "$1" -le "$last" ] || return 0; mkdir -p "$2" && curl --location --fail --silent --show-error --output "$2/$3" "$4" && echo "$2/$3" || echo "could not fetch $4" >&2; }',
        ...files.map((f) => `fetch ${f.week} ${f.folder} ${f.name} "${f.url}"`), ""].join("\n");
    }
    return ["param([int]$First = 1, [int]$Last = 999)",
      `# Fetches the ${files.length} slide decks, lecture notes, and study sheets of this plan`,
      "# into one folder per week, next to this script. In PowerShell:",
      "#   .\\get-materials.ps1                   every week", "#   .\\get-materials.ps1 -First 1 -Last 3  weeks 1 to 3 only",
      "Set-Location $PSScriptRoot", "$ProgressPreference = 'SilentlyContinue'",
      "function Fetch($week, $folder, $name, $url) { if ($week -lt $First -or $week -gt $Last) { return }; New-Item -ItemType Directory -Force -Path $folder | Out-Null; try { Invoke-WebRequest -Uri $url -OutFile (Join-Path $folder $name); \"$folder/$name\" } catch { Write-Warning \"could not fetch $url\" } }",
      ...files.map((f) => `Fetch ${f.week} "${f.folder}" "${f.name}" "${f.url}"`), ""].join("\r\n");
  }

  function materialsPage(sched) {
    const byWeek = {};
    fileList(sched).forEach((f) => { (byWeek[f.week] = byWeek[f.week] || []).push(f); });
    return `<!doctype html><html lang="en"><meta charset="utf-8"><title>${esc(title())}: materials</title>` +
      "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem}h2{font-size:1.1rem;margin-top:1.5rem}</style>" +
      `<h1>${esc(title())}</h1><p>Every file this plan uses, by the week it is first needed. The links fetch the current release.</p>` +
      Object.keys(byWeek).map((w) => `<h2>Week ${w}</h2><ul>${byWeek[w].map((f) => `<li><a href="${esc(f.url)}">${esc(f.label)}</a></li>`).join("")}</ul>`).join("") + "</html>\n";
  }

  function readme() {
    return [title(), "", `This folder was written by the MLSysBook course planner (${HOME})${hubRelease ? `, Instructor Hub release ${hubRelease}` : ""}.`, "",
      "syllabus.md       The plan week by week: classes, readings, goals, and the ideas the plan leaves out.",
      "schedule.csv      One row per lecture, per chapter assigned as reading, per open class, and per class or week without lectures, for a spreadsheet or a learning management system.",
      "                  A cell that holds several papers or files separates them with \" | \".",
      "reading-list.md   What students read each week, ready to post.",
      plan.start ? "calendar.ics      The lectures, and the classes you set aside and named, as all-day calendar events." : "(no calendar.ics: set the first day of term in the planner to get one)",
      "materials.html    Links to every slide deck, lecture notes file, and study sheet the plan uses.",
      "                  The files ending in -student-notes.pdf are the lecture notes written for students.",
      "get-materials.sh  Fetches those files into one folder per week (macOS, Linux). `sh get-materials.sh 1 3` fetches weeks 1 to 3 only.",
      "get-materials.ps1 The same for Windows PowerShell. `.\\get-materials.ps1 -First 1 -Last 3` fetches weeks 1 to 3 only.",
      "                  If Windows refuses to run it, use: powershell -ExecutionPolicy Bypass -File .\\get-materials.ps1",
      "                  If either script fails, the links in materials.html fetch the same files one at a time.",
      "assistant-brief.md  The plan written as a brief you can paste into an AI assistant.",
      "plan.txt          Open this address to return to the plan and change it. If the book's chapter list has changed since,",
      "                  the page keeps your term and asks you to choose the chapters again; syllabus.md is the record of what you chose.", "",
      "The slide decks are not in this folder because they are large and are revised between terms.",
      "The scripts fetch the current release each time they run.", ""].join("\n");
  }

  const planAddress = () => `${root ? location.origin + location.pathname : HOME}#plan=${encodeURIComponent(encode(plan))}`;

  // The download folder: its name, and [path, text] for each file.
  function folderFiles(sched) {
    const files = [["README.txt", readme()], ["syllabus.md", syllabusText(sched, false)], ["schedule.csv", scheduleCsv(sched)], ["reading-list.md", readingList(sched)]];
    if (plan.start) files.push(["calendar.ics", calendarIcs(sched)]);
    files.push(["materials.html", materialsPage(sched)], ["get-materials.sh", fetchScript(sched, "sh")], ["get-materials.ps1", fetchScript(sched, "ps1")],
      ["assistant-brief.md", assistantBrief(sched)], ["plan.txt", planAddress() + "\n"]);
    const folder = `mlsysbook-${plan.vol}-${plan.weeks}-weeks`;
    return { folder, files: files.map(([name, body]) => [`${folder}/${name}`, body]) };
  }

  // ---- Node: the same plan and files, with no page ---------------------------

  if (!root) {
    // start(data, how) opens a plan and returns its schedule and files.
    //   how.code     a saved plan (the text after #plan= in a link), or
    //   how.preset   the id of a starting plan (default: the first)
    //   how.choice   { chapter number: "all" | "one" | "read" | "skip" }
    //   any other field of a plan (weeks, days, minutes, start, overview,
    //   offWeeks, offClasses, offLabels, newWeekPerChapter, shareWeek) replaces that field.
    // It throws on a value the page could not hold.
    module.exports = { limits: LIMITS, start(data, how) {
      how = how || {};
      book = data;
      let opened = { notice: "" };
      if (how.code !== undefined) opened = planFromSaved(decode(how.code)) || { notice: "The plan could not be read, so this is a starting plan." };
      if (opened.plan) plan = opened.plan;
      else {
        const preset = how.preset ? book.plans.find((p) => p.id === how.preset) : book.plans[0];
        if (!preset) throw new Error(`no starting plan named "${how.preset}"; the data file has: ${book.plans.map((p) => p.id).join(", ")}`);
        plan = planFromPreset(preset);
      }
      ["weeks", "days", "minutes", "start", "overview", "offWeeks", "offClasses", "offLabels", "newWeekPerChapter", "shareWeek"].forEach((key) => { if (how[key] !== undefined) plan[key] = how[key]; });
      Object.keys(how.choice || {}).forEach((n) => {
        if (!chapter(Number(n)) || !CHOICE_LETTER[how.choice[n]]) throw new Error(`chapter ${n} cannot be set to "${how.choice[n]}"; a choice is all, one, read, or skip for a chapter of the book`);
        plan.choice[n] = how.choice[n];
      });
      const numbers = (list, range) => Array.isArray(list) && list.every((n) => within(n, range));
      if (!within(plan.weeks, LIMITS.weeks)) throw new Error(`weeks must be ${LIMITS.weeks.join(" to ")}`);
      if (!within(plan.minutes, LIMITS.minutes)) throw new Error(`minutes per class must be ${LIMITS.minutes.join(" to ")}`);
      if (!numbers(plan.days, [1, 5]) || !plan.days.length || plan.days.some((d, i) => i > 0 && d <= plan.days[i - 1])) throw new Error("days are 1 (Monday) to 5 (Friday), at least one, each once and in order");
      if (plan.start && !validDate(plan.start)) throw new Error(`"${plan.start}" is not a date written YYYY-MM-DD`);
      book.chapters.forEach((c) => { if (plan.choice[c.num] === "one" && c.lectures.length === 1) plan.choice[c.num] = "all"; }); // one deck is all of them
      if (!numbers(plan.offWeeks, LIMITS.weeks) || plan.offWeeks.some((n, i) => i > 0 && n <= plan.offWeeks[i - 1])) throw new Error(`weeks without lectures are numbered ${LIMITS.weeks.join(" to ")}, each once and in order`);
      const keys = new Set([...plan.offWeeks.map(String), ...(Array.isArray(plan.offClasses) ? plan.offClasses.map((c) => `${c[0]}.${c[1]}`) : [])]);
      if (!Array.isArray(plan.offClasses) || !plan.offClasses.every((c) => Array.isArray(c) && c.length === 2 && within(c[0], LIMITS.weeks) && within(c[1], [1, 5])) ||
          plan.offClasses.some((c, i) => i > 0 && (c[0] < plan.offClasses[i - 1][0] || (c[0] === plan.offClasses[i - 1][0] && c[1] <= plan.offClasses[i - 1][1])))) throw new Error("a class without a lecture is given as [week, class of that week], such as [5, 2], each once and in order");
      if (Object.keys(plan.offLabels).some((key) => !keys.has(key) || plan.offLabels[key] !== cleanLabel(plan.offLabels[key]) || !plan.offLabels[key])) throw new Error('a label names a listed week ("9") or class ("5.2") and holds letters, digits, spaces, hyphens, and apostrophes');
      if (!numbers(plan.shareWeek, [1, 99])) throw new Error("chapters that share a week are given by chapter number");
      const sched = schedule();
      return { schedule: sched, budget: budget(sched), gaps: leftOut(), code: encode(plan), files: folderFiles(sched).files, notice: opened.notice };
    } };
    return;
  }

  // ---- the page: drawing -----------------------------------------------------

  let volumes = []; // the books the page offers, from assets/planner/index.json
  const loaded = {}; // volume id -> its data file, once fetched
  const drawn = {}; // element id -> the HTML last written to it
  // Writing a block only when it changed keeps a control in place while it is being clicked.
  const put = (id, html) => { if (drawn[id] !== html) { drawn[id] = html; $(id).innerHTML = html; } };

  function drawTerm() {
    put("cp-volume", volumes.map((v) => `<option value="${esc(v.id)}">${esc(v.label)}</option>`).join(""));
    $("cp-volume").value = plan.vol;
    $("cp-weeks").value = plan.weeks;
    if (document.activeElement !== $("cp-off")) $("cp-off").value = noLecturesText(plan);
    $("cp-notice").textContent = notice;
    $("cp-notice").hidden = !notice;
    $("cp-length").value = plan.minutes;
    $("cp-start").value = plan.start;
    $("cp-overview").checked = plan.overview;
    $("cp-fresh").checked = plan.newWeekPerChapter;
    $("cp-overview-row").hidden = !book.overview;
    put("cp-days", WEEKDAYS.map(([d, name]) =>
      `<button type="button" class="btn btn-sm btn-outline-secondary${plan.days.includes(d) ? " active" : ""}" data-day="${d}" aria-pressed="${plan.days.includes(d)}">${name}</button>`).join(""));
    put("cp-presets", book.plans.map((preset) =>
      `<button type="button" class="btn btn-sm btn-outline-secondary" data-plan="${esc(preset.id)}">${esc(preset.label)}</button>`).join("") +
      '<button type="button" class="btn btn-sm btn-outline-secondary" data-clear="1">Clear every chapter</button>');
  }

  function drawBudget(sched) {
    const b = budget(sched);
    put("cp-budget",
      `<div class="progress" role="progressbar" aria-label="Weeks used" aria-valuemin="0" aria-valuemax="${plan.weeks}" aria-valuenow="${Math.min(b.weeksUsed, plan.weeks)}">` +
      `<div class="progress-bar${b.over ? " bg-warning" : ""}" style="width:${Math.min(100, (b.weeksUsed / plan.weeks) * 100)}%"></div></div>` +
      `<div class="cp-budget-text"><strong>${b.head}</strong> ${b.rest}</div>`);
    put("cp-budget-notes", b.notes.map(esc).join(" "));
  }

  function drawChapters(gaps, sched) {
    let html = "", part = null;
    const firstTaught = (book.chapters.find((c) => isTaught(c.num)) || {}).num;
    const canShare = plan.newWeekPerChapter && plan.days.length * lecturesPerClass() > 1; // a week can hold two chapters
    const open = new Set([...document.querySelectorAll("#cp-chapters details[open]")].map((d) => Number(d.dataset.more))); // keep opened details open
    book.chapters.forEach((c) => {
      if (c.part !== part) { part = c.part; html += `<h3 class="cp-part no-anchor">${esc(part)}</h3>`; }
      const decks = c.lectures.length;
      const options = [];
      if (decks > 1) options.push(["all", plural(decks, "lecture")], ["one", "1 lecture"]);
      else if (decks === 1) options.push(["all", "1 lecture"]);
      options.push(["read", "Reading only"], ["skip", "Skip"]);
      const chosen = plan.choice[c.num];
      const shareBox = canShare && isTaught(c.num) && firstTaught !== c.num
        ? `<label class="cp-join"><input type="checkbox" class="form-check-input" data-join="${c.num}"${plan.shareWeek.includes(c.num) ? " checked" : ""}> <span>Start in the same week as the chapter before it` +
          `${sched.weekWasFull.has(c.num) ? ' <span class="cp-flag">that week is full, so this starts in a later one</span>' : ""}</span></label>` : "";
      html += `<div class="cp-ch${chosen === "skip" ? " cp-skip" : ""}">
        <div class="cp-num">${c.num}</div>
        <div>
          <div class="cp-head">
            <div><div class="cp-title">${esc(c.title)}${gaps.usesSkipped[c.num] ? ` <a class="cp-flag" href="#gaps">uses ${plural(gaps.usesSkipped[c.num], "idea")} from skipped chapters</a>` : ""}</div>
            <div class="cp-sub">${esc(c.subtitle)}</div></div>
            <div class="btn-group btn-group-sm cp-choice" role="group" aria-label="Chapter ${c.num}, ${esc(c.title)}">${options.map(([value, label]) =>
              `<button type="button" class="btn btn-outline-secondary${chosen === value ? " active" : ""}" data-ch="${c.num}" data-choice="${value}" aria-pressed="${chosen === value}">${label}</button>`).join("")}</div>
          </div>
          ${shareBox}
          <details class="cp-more"${open.has(c.num) ? " open" : ""} data-more="${c.num}"><summary>What it teaches</summary>
            <p class="cp-question">${esc(c.question)}</p>
            ${c.teaches.length ? `<p class="cp-label">Main ideas</p><ul>${c.teaches.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}
            ${c.lectures.map((lec) => `<p class="cp-label">${link(lec.slides_url, esc(lec.title))}${lec.minutes ? ` · ${lec.minutes} minutes` : ""}${lec.read ? ` · Reading: ${esc(lec.read)}` : ""}</p>
              ${lec.goals.length ? `<ul>${lec.goals.map((g) => `<li>${esc(g)}</li>`).join("")}</ul>` : ""}
              ${lec.after_class.length ? `<p class="cp-after">After class: ${esc(lec.after_class.join("; "))}</p>` : ""}
              ${lec.further_reading.length ? `<p class="cp-after">Further reading: ${esc(lec.further_reading.join("; "))}</p>` : ""}`).join("")}
            <p class="cp-links">${[link(c.book_url, "Chapter"), link(c.sheet_url, "Study sheet")].filter(Boolean).join(" · ")}</p>
          </details>
        </div></div>`;
    });
    put("cp-chapters", html);
  }

  function drawGaps(gaps) {
    const block = (group, heading, style) => Object.keys(group).map(Number).sort((a, b) => a - b).map((n) => {
      const items = group[n].slice().sort((a, b) => Number(b.idea.main) - Number(a.idea.main)).map(({ idea, users }) =>
        `<li><span class="cp-idea">${esc(idea.name)}</span>${idea.claim ? `<span class="cp-claim">${esc(idea.claim)}</span>` : ""}
         <span class="cp-users">Used in ${users.map((u) => `${u}. ${esc(chapter(u).title)}`).join(", ")}</span></li>`);
      const rest = items.length > 3 ? `<details><summary>${items.length - 3} more</summary><ul>${items.slice(3).join("")}</ul></details>` : "";
      return `<div class="cp-gap${style}"><p class="cp-gap-head">${heading}: ${n}. ${link(chapter(n).book_url, esc(chapter(n).title))}</p><ul>${items.slice(0, 3).join("")}</ul>${rest}</div>`;
    }).join("");
    const html = block(gaps.skipped, "Skipped", " cp-gap-skip") + block(gaps.readOnly, "Reading only", "");
    put("cp-gaps", html || '<p class="cp-none">No gaps found in the chapters\' lists of the ideas they use.</p>');
  }

  function fileLinks(meeting) {
    const c = chapter(meeting.num);
    const decks = meeting.decks.map((d) => {
      // A deck is titled "Chapter, Part 2"; beside a sibling deck only "Part 2" is needed.
      const tag = meeting.decks.length > 1 ? `${esc(d.title.replace(/^.*, /, ""))}: ` : "";
      return `<div>${tag}${[link(d.pptx, "Slides"), link(d.pdf, "PDF"), link(d.notes, "Lecture notes")].filter(Boolean).join("&nbsp;· ")}</div>`;
    }).join("");
    return decks + (meeting.first && c && c.sheet_url ? `<div>${link(c.sheet_url, "Study sheet")}</div>` : "");
  }

  function drawCourse(sched) {
    const papers = (num) => papersOf(num).map((p) => `<div class="cp-paper">Optional paper: ${esc(p)}</div>`).join("");
    let body = "";
    sched.weeks.forEach((week, i) => {
      const pastTerm = i >= plan.weeks;
      const rows = week.meetings.map((m) => {
        const when = dateOf(i, m.day);
        const reads = m.reads.map((r) => link(r.url, esc(r.text)) || esc(r.text)).join("; ");
        return `<td>${when ? `<span class="cp-date">${shortDate(when)}</span>` : ""}${m.lecture ? link(m.lecture.slides_url, esc(m.label)) : esc(m.label)}</td>` +
          `<td>${reads || '<span class="cp-none">None</span>'}${m.first ? papers(m.num) : ""}</td><td class="cp-files">${fileLinks(m)}</td>`;
      });
      week.reading.forEach((n) => {
        const name = `Chapter ${n}, ${esc(chapter(n).title)}`;
        rows.push(`<td class="cp-none">Reading, no class</td><td>${link(chapter(n).book_url, name) || name}${papers(n)}</td><td class="cp-files">${link(chapter(n).sheet_url, "Study sheet")}</td>`);
      });
      week.noLecture.forEach(({ day, label }) => rows.push(`<td class="cp-none" colspan="3">No lecture: ${dateOf(i, day) ? longDate(dateOf(i, day)) : dayName(day)}${label ? ` (${esc(label)})` : ""}</td>`));
      if (week.off) rows.push(`<td class="cp-none" colspan="3">${esc(noLectures(i))}</td>`);
      else if (week.open) rows.push(`<td class="cp-none" colspan="3">${dateOf(i, 1) ? `Open: ${week.openDays.map((day) => longDate(dateOf(i, day))).join(", ")}` : plural(week.open, "open class")}</td>`);
      rows.forEach((cells, k) => {
        body += `<tr class="${pastTerm ? "cp-late" : ""}${k === 0 ? " cp-first" : ""}">` +
          (k === 0 ? `<th scope="rowgroup" rowspan="${rows.length}" class="cp-week">${i + 1}${pastTerm ? '<span class="cp-flag">past the term</span>' : ""}</th>` : "") + cells + "</tr>";
      });
    });
    const anything = sched.lectures.length || sched.weeks.some((week) => week.reading.length);
    put("cp-course", anything
      ? `<table class="table table-sm cp-table"><thead><tr><th scope="col">Week</th><th scope="col">Lecture</th><th scope="col">Read before class</th><th scope="col">Materials</th></tr></thead><tbody>${body}</tbody></table>`
      : '<p class="cp-none">Choose at least one chapter above.</p>');
  }

  // A selector that finds the same control again after its block is redrawn.
  function controlSelector(el) {
    if (!el || !root.contains(el)) return null;
    if (el.id) return `#${el.id}`;
    const d = el.dataset;
    if (d.choice) return `button[data-ch="${d.ch}"][data-choice="${d.choice}"]`;
    if (d.day) return `button[data-day="${d.day}"]`;
    if (d.plan) return `button[data-plan="${d.plan}"]`;
    if (d.clear) return "button[data-clear]";
    if (d.join) return `input[data-join="${d.join}"]`;
    return null;
  }

  // Draws the whole page from `plan` and saves the plan in the browser.
  function draw() {
    const sched = schedule(), gaps = leftOut(), focused = controlSelector(document.activeElement);
    drawTerm();
    drawBudget(sched);
    drawChapters(gaps, sched);
    drawGaps(gaps);
    drawCourse(sched);
    $("cp-ics").disabled = !plan.start;
    $("cp-ics-note").hidden = !!plan.start;
    // A redraw replaces the control that was just used; give it the focus back.
    if (focused && !root.contains(document.activeElement)) { const again = root.querySelector(focused); if (again) again.focus({ preventScroll: true }); }
    try { localStorage.setItem(STORE, encode(plan)); } catch (e) { /* private mode: the plan lasts for this visit */ }
  }

  // The count of weeks stays in view below the site's header, whose height
  // changes with the announcement bar and the width of the window.
  function keepBudgetBelowHeader() {
    const header = document.getElementById("quarto-header");
    root.style.setProperty("--cp-top", `${header ? Math.max(0, Math.round(header.getBoundingClientRect().bottom)) : 0}px`);
  }

  // ---- the page: saving files and copying ------------------------------------

  // A zip archive with the files stored uncompressed, which is all a handful of
  // small text files needs and avoids loading a library for it.
  function zip(files) {
    const table = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
    const crc = (bytes) => { let c = 0xffffffff; for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
    const enc = new TextEncoder(), now = new Date();
    const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
    const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
    const chunks = [], central = [];
    let offset = 0;
    files.forEach(([name, text]) => {
      const nameBytes = enc.encode(name), data = enc.encode(text), sum = crc(data);
      const header = (signature, extra) => {
        const view = new DataView(new ArrayBuffer(extra ? 46 : 30));
        let at = 0;
        const u16 = (v) => { view.setUint16(at, v, true); at += 2; }, u32 = (v) => { view.setUint32(at, v, true); at += 4; };
        u32(signature); if (extra) u16(20);
        u16(20); u16(0x0800); u16(0); u16(time); u16(date); u32(sum); u32(data.length); u32(data.length); u16(nameBytes.length); u16(0);
        if (extra) { u16(0); u16(0); u16(0); u32(0); u32(offset); }
        return new Uint8Array(view.buffer);
      };
      const local = header(0x04034b50, false);
      central.push(header(0x02014b50, true), nameBytes);
      chunks.push(local, nameBytes, data);
      offset += local.length + nameBytes.length + data.length;
    });
    const size = central.reduce((n, part) => n + part.length, 0);
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    end.setUint32(12, size, true); end.setUint32(16, offset, true);
    return new Blob([...chunks, ...central, new Uint8Array(end.buffer)], { type: "application/zip" });
  }

  function save(name, content, type) {
    const blob = content instanceof Blob ? content : new Blob([content], { type: type || "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function say(message) {
    $("cp-said").textContent = message;
    clearTimeout(say.timer);
    say.timer = setTimeout(() => { $("cp-said").textContent = ""; }, 4000);
  }

  function copy(text, done) {
    const fallback = () => { const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); const ok = document.execCommand("copy"); t.remove(); say(ok ? done : "Copying was blocked by the browser."); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(() => say(done), fallback);
    else fallback();
  }

  // ---- the page: opening a book, and events ----------------------------------

  // The plan to open on arrival: one in the address wins once, then leaves the
  // address, so later changes are the ones a reload brings back.
  function savedPlan() {
    const hash = /^#plan=(.+)$/.exec(location.hash);
    if (hash) {
      history.replaceState(null, "", location.pathname + location.search);
      try { const shared = decode(decodeURIComponent(hash[1])); if (shared) return shared; } catch (e) { /* not a plan */ }
      notice = "The link you opened does not hold a plan this page can read. It may be cut short or altered, or come from an older version of the planner. The plan below is the one this browser last had, or a starting plan.";
    }
    try { return decode(localStorage.getItem(STORE)); } catch (e) { return null; }
  }

  function load(vol) {
    if (loaded[vol]) return Promise.resolve(loaded[vol]);
    return fetch(`assets/planner/${vol}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((data) => (loaded[vol] = data));
  }

  let latestOpen = 0; // only the most recent request to open a book may draw

  // Opens a book with a saved plan, or with its first starting plan and the term settings in `keepTerm`.
  function open(vol, saved, keepTerm) {
    const request = ++latestOpen;
    return load(vol).then((data) => {
      if (request !== latestOpen) return;
      book = data;
      const opened = planFromSaved(saved);
      if (opened) { plan = opened.plan; notice = notice || opened.notice; }
      else {
        if (saved && !notice) notice = "The plan you opened is for a book this page does not offer, so this is a starting plan.";
        plan = Object.assign(planFromPreset(book.plans[0]), keepTerm || {});
      }
      draw();
    }, () => {
      // A saved plan can name a volume this site no longer offers.
      const first = volumes.length ? volumes[0].id : vol;
      if (vol !== first) return open(first, null, keepTerm);
      $("cp-chapters").innerHTML = '<p class="cp-none">The planner could not load its chapter list. The <a href="index.html#courses">syllabi</a> have the same readings.</p>';
    });
  }

  root.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button || !book) return;
    const data = button.dataset;
    if (data.choice) { plan.choice[data.ch] = data.choice; draw(); }
    else if (data.day) {
      const d = Number(data.day);
      if (!plan.days.includes(d)) plan.days = plan.days.concat(d).sort();
      else if (plan.days.length > 1) plan.days = plan.days.filter((x) => x !== d); // a class meets at least once a week
      draw();
    } else if (data.clear) { book.chapters.forEach((c) => { plan.choice[c.num] = "skip"; }); draw(); }
    else if (data.plan) { plan = Object.assign(planFromPreset(book.plans.find((preset) => preset.id === data.plan)), termOf(plan)); draw(); }
    else if (button.id === "cp-zip") { const out = folderFiles(schedule()); save(`${out.folder}.zip`, zip(out.files)); say("Folder saved to your downloads."); }
    else if (button.id === "cp-md") save("syllabus.md", syllabusText(schedule(), false), "text/markdown;charset=utf-8");
    else if (button.id === "cp-csv") save("schedule.csv", scheduleCsv(schedule()), "text/csv;charset=utf-8");
    else if (button.id === "cp-ics") save("calendar.ics", calendarIcs(schedule()), "text/calendar;charset=utf-8");
    else if (button.id === "cp-link") copy(planAddress(), "Link copied. It opens this plan for as long as the book keeps its chapter list.");
    else if (button.id === "cp-brief") copy(assistantBrief(schedule()), "Brief copied. Paste it into your assistant.");
  });

  root.addEventListener("change", (event) => {
    const target = event.target;
    if (target.id === "cp-volume") { notice = ""; open(target.value, null, plan ? termOf(plan) : null); return; }
    if (!book) return;
    const number = parseInt(target.value, 10);
    if (target.dataset.join) {
      const n = Number(target.dataset.join);
      plan.shareWeek = target.checked ? plan.shareWeek.concat(n) : plan.shareWeek.filter((x) => x !== n);
    }
    // A number outside the limits is ignored, and the redraw puts the last good value back.
    else if (target.id === "cp-weeks") { if (within(number, LIMITS.weeks)) plan.weeks = number; }
    else if (target.id === "cp-length") { if (within(number, LIMITS.minutes)) plan.minutes = number; }
    else if (target.id === "cp-start") plan.start = validDate(target.value) ? target.value : "";
    else if (target.id === "cp-off") Object.assign(plan, noLecturesFrom(target.value));
    else if (target.id === "cp-overview") plan.overview = target.checked;
    else if (target.id === "cp-fresh") plan.newWeekPerChapter = target.checked;
    else return;
    draw();
  });

  [["cp-weeks", LIMITS.weeks], ["cp-length", LIMITS.minutes]].forEach(([id, [low, high]]) => { $(id).min = low; $(id).max = high; });
  keepBudgetBelowHeader();
  window.addEventListener("resize", keepBudgetBelowHeader);
  window.addEventListener("scroll", keepBudgetBelowHeader, { passive: true }); // the header slides away on the way down
  if (window.ResizeObserver && document.getElementById("quarto-header")) new ResizeObserver(keepBudgetBelowHeader).observe(document.getElementById("quarto-header"));

  // The published site says which release it is; the folder's README records it.
  const manifest = document.querySelector('meta[name="release-manifest"]');
  if (manifest) fetch(manifest.content).then((r) => (r.ok ? r.json() : null)).then((m) => { if (m && /^[\w.-]{1,20}$/.test(m.releaseId || "")) hubRelease = m.releaseId; }).catch(() => {});

  const saved = savedPlan();
  fetch("assets/planner/index.json").then((r) => r.json()).then((index) => { volumes = index.volumes; }, () => { volumes = []; })
    .then(() => open(saved && volumes.some((v) => v.id === saved.vol) ? saved.vol : (volumes[0] || { id: "vol1" }).id, saved));
})();
