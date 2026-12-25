#!/usr/bin/env node
// Checks the course planner without a browser, and prints or saves any plan.
//
// It loads the page's own script (assets/course-planner.js), so the schedule it
// checks is the schedule an instructor sees. Nothing here repeats that logic.
//
//   node instructors/tools/course_planner_check.js
//       Check every starting plan of every volume, and the rules listed under
//       "cases" below. Exit 1 on a failure.
//
//   node instructors/tools/course_planner_check.js --show [options]
//       Print one plan the way the page would build it.
//         --vol vol1             the book (default: the first in index.json)
//         --preset ID            a starting plan, as listed in the data file
//         --weeks N              weeks in the term
//         --days 135             meeting days, 1 = Monday to 5 = Friday
//         --minutes N            minutes per class
//         --start YYYY-MM-DD     the first day of term
//         --off 8,15             weeks without lectures
//         --overview             add the course overview lecture
//         --back-to-back         do not start each chapter in a new week
//         --set 11=skip,12=read  chapter choices: all, one, read, or skip
//         --share 3,5            chapters that start in the week of the one before
//         --code STRING          a saved plan (the text after #plan= in a link)
//         --out DIR              also write the download folder's files into DIR

"use strict";
const fs = require("fs");
const path = require("path");

const HUB = path.resolve(__dirname, "..");
const planner = require(path.join(HUB, "assets", "course-planner.js"));
const dataDir = path.join(HUB, "assets", "planner");
const read = (name) => JSON.parse(fs.readFileSync(path.join(dataDir, name), "utf8"));
const volumes = () => read("index.json").volumes.map((v) => v.id);
const data = (vol) => read(`${vol}.json`);
const file = (made, name) => (made.files.find(([f]) => f.endsWith(name)) || [])[1];
const csvRows = (made) => file(made, "schedule.csv").split("\r\n");
// schedule.csv as objects keyed by its header row.
function csvTable(made) {
  const cells = (row) => row.slice(1, -1).split('","').map((cell) => cell.replace(/""/g, '"'));
  const [head, ...rows] = csvRows(made).filter(Boolean).map(cells);
  return rows.map((row) => Object.fromEntries(head.map((name, i) => [name, row[i]])));
}
const utf8 = (text) => Buffer.byteLength(text, "utf8");
const refuses = (d, how) => { try { planner.start(d, how); return false; } catch (error) { return true; } };

function check() {
  const problems = [];
  let checked = 0;
  const same = JSON.stringify(read("index.json").limits) === JSON.stringify(planner.limits);
  checked += 1;
  if (!same) problems.push("LIMITS in assets/course-planner.js differs from LIMITS in tools/course_planner.py; make them equal");

  volumes().forEach((vol) => {
    const d = data(vol);
    const expect = (ok, what) => { checked += 1; if (!ok) problems.push(`${vol}: ${what}`); };
    expect(d.plans.length > 0, "no starting plan");
    d.chapters.forEach((c) => c.lectures.forEach((lec) => {
      ["title", "slides_url", "pdf", "pptx", "notes"].forEach((key) => expect(lec[key], `chapter ${c.num}, "${lec.title}": no ${key}`));
    }));

    // Every starting plan is a syllabus table, so it has to fit the term that table names.
    d.plans.forEach((preset) => {
      const made = planner.start(d, { preset: preset.id });
      const name = `starting plan "${preset.id}"`;
      expect(!made.budget.over, `${name} needs ${made.budget.weeksUsed} weeks and its syllabus table has ${preset.weeks}. ` +
        `The table gives a week more lectures than the week has classes (${d.volume.classes_per_week}, from the syllabus's Format row). ` +
        "Fix the table or the Format row in the syllabus page, not the planner.");
      expect(made.schedule.lectures.length > 0, `${name} has no lecture`);
      expect(planner.start(d, { code: made.code }).code === made.code, `${name} does not survive being saved and reopened`);
      made.files.forEach(([f, body]) => expect(String(body).trim(), `${name}: ${f} is empty`));
    });

    // cases: rules an instructor relies on, each run against today's data.
    const first = d.plans[0].id;
    const base = planner.start(d, { preset: first });
    const withDeck = d.chapters.filter((c) => c.lectures.length);

    // A saved plan must not be applied to a different list of chapters.
    const moved = JSON.parse(JSON.stringify(d));
    moved.volume.chapter_list = "000000";
    const reopened = planner.start(moved, { code: base.code });
    expect(reopened.notice && reopened.code !== base.code, "a plan saved for another chapter list was reopened without a notice");

    // A saved plan that was cut short or altered is refused whole, with a notice.
    const fields = base.code.split("_");
    const damaged = [
      fields.map((f, i) => (i === 5 ? "x" + f.slice(1) : f)), // a choice letter that is not one
      fields.map((f, i) => (i === 6 ? f.slice(0, 2) : f)), // a field cut short
      fields.map((f, i) => (i === 2 ? "0" : f)), // no weeks
      fields.map((f, i) => (i === 9 ? "." : f)), // weeks without lectures that are not numbers
      fields.map((f, i) => (i === 9 ? "2e1" : f)),
      fields.map((f, i) => (i === 9 ? "31" : f)), // a week past the limit
      fields.map((f, i) => (i === 3 ? "11" : f)), // a meeting day twice
      fields.slice(0, 10),
    ];
    expect(planner.start(d, { code: "" }).notice, "an empty saved plan was opened without a notice");
    damaged.forEach((bad) => expect(planner.start(d, { code: bad.join("_") }).notice, `a damaged saved plan was opened without a notice: ${bad.join("_")}`));

    // The first class is never before the first day of term: a Wednesday, then a Saturday.
    const midweek = planner.start(d, { preset: first, days: [2, 5], start: "2027-01-13" });
    expect(csvRows(midweek)[1].includes('"2027-01-15","Fri"'), "the first class is not the first meeting day on or after the first day of term");
    expect(file(midweek, "calendar.ics").includes("DTSTART;VALUE=DATE:20270115\r\nDTEND;VALUE=DATE:20270116"), "the first calendar event is not the whole day of the first class");
    const weekend = planner.start(d, { preset: first, days: [2, 5], start: "2027-01-16" });
    expect(csvRows(weekend)[1].includes('"2027-01-19","Tue"'), "a term that starts on a weekend does not begin the week after");

    // A week without lectures holds none, and the plan needs one week more.
    const withBreak = planner.start(d, { preset: first, offWeeks: [2], weeks: 30 });
    expect(withBreak.schedule.weeks[1].meetings.length === 0 && withBreak.budget.weeksUsed === planner.start(d, { preset: first, weeks: 30 }).budget.weeksUsed + 1, "a week without lectures is not left empty");

    // A chapter assigned as reading appears in the spreadsheet and the reading list.
    const reading = planner.start(d, { preset: first, choice: { [withDeck[0].num]: "read" } });
    expect(csvRows(reading).some((row) => row.includes('"reading"') && row.includes(withDeck[0].book_url)), "a reading-only chapter is missing from schedule.csv");
    expect(file(reading, "reading-list.md").includes(withDeck[0].book_url), "a reading-only chapter is missing from reading-list.md");

    // A chapter assigned as reading is listed in the week of the last class before it.
    const later = withDeck[Math.floor(withDeck.length / 2)];
    const midterm = planner.start(d, { preset: first, weeks: 30, choice: { [later.num]: "read" } });
    const weekOf = (made, test) => made.schedule.weeks.reduce((found, week, i) => (test(week) ? i : found), -1);
    const before = Math.max(...midterm.schedule.lectures.map((m) => m.num).filter((n) => n < later.num));
    expect(weekOf(midterm, (week) => week.reading.includes(later.num)) === weekOf(midterm, (week) => week.meetings.some((m) => m.num === before)),
      "a reading-only chapter is not listed in the week of the last class before it");

    // Reading set before the first class is not put in a week without lectures.
    const early = planner.start(d, { preset: first, offWeeks: [1], choice: { [d.chapters[0].num]: "read" } });
    expect(early.schedule.weeks[0].reading.length === 0, "a week without lectures was given a reading");

    // Back to back, no class is left open before the last lecture.
    const packed = planner.start(d, { preset: first, newWeekPerChapter: false, weeks: 30 });
    expect(packed.schedule.weeks.slice(0, packed.budget.weeksUsed - 1).every((week) => week.open === 0), "lectures run back to back still leave gaps");

    // A class a little longer than a lecture still holds one; a class twice as long holds two,
    // and a chapter still starts a new week.
    const taughtOnce = { preset: first, weeks: 30, shareWeek: [] };
    const longer = planner.start(d, Object.assign({ minutes: Math.min(240, Math.round(d.volume.deck_minutes * 1.2)) }, taughtOnce));
    expect(longer.schedule.weeks.every((week) => new Set(week.meetings.map((m) => m.day)).size === week.meetings.length), "a class shorter than two lectures was given two");
    if (d.volume.deck_minutes * 2 <= 240) {
      const double = planner.start(d, Object.assign({ minutes: d.volume.deck_minutes * 2 }, taughtOnce));
      expect(double.schedule.weeks.every((week) => new Set(week.meetings.map((m) => m.num)).size <= 1), "with long classes, chapters that do not share a week were put in one");
      const twoDecks = d.chapters.find((c) => c.lectures.length > 1 && d.plans[0].states[c.num] === "all");
      if (twoDecks) expect(double.schedule.weeks.some((week) => week.meetings.length === 2 && week.meetings[0].day === week.meetings[1].day && week.meetings[0].num === twoDecks.num), "a class long enough for two lectures does not hold a chapter's two");
    }

    // A chapter asked to share a week that has no class left is reported, not silently moved.
    const some = withDeck.slice(0, d.volume.classes_per_week + 1).map((c) => c.num);
    const full = planner.start(d, { preset: first, minutes: d.volume.deck_minutes, shareWeek: some.slice(1), choice: Object.fromEntries(some.map((n) => [n, "all"])) });
    expect(full.schedule.weekWasFull.size > 0, "a chapter that could not share a full week was not reported");

    // The open classes the page counts are the open classes the table shows.
    const shown = base.schedule.weeks.slice(0, d.plans[0].weeks).reduce((n, week) => n + week.open, 0);
    expect(shown === base.budget.openClasses, `the count of open classes (${base.budget.openClasses}) differs from the table (${shown})`);
    const short = planner.start(d, { preset: first, weeks: 3 }); // a plan that runs past its term counts the term's weeks only
    expect(short.budget.over && short.budget.openClasses === short.schedule.weeks.slice(0, 3).reduce((n, week) => n + week.open, 0), "open classes are counted past the end of the term");

    // Open classes and weeks without lectures are dated in the spreadsheet, and counted once.
    const datedPlan = planner.start(d, { preset: first, start: "2027-01-11", offWeeks: [2] });
    const datedRows = csvTable(datedPlan);
    const openRows = datedRows.filter((row) => row.kind === "open class");
    expect(openRows.length === datedPlan.schedule.weeks.reduce((n, week) => n + week.open, 0), "schedule.csv does not have one row per open class");
    expect(openRows.every((row) => /^\d{4}-\d\d-\d\d$/.test(row.date) && row.day), "an open class in schedule.csv has no date");
    expect(datedRows.some((row) => row.kind === "no lectures" && row.week === "2" && row.date === "2027-01-18"), "the week without lectures is not dated with its Monday in schedule.csv");
    expect(file(datedPlan, "syllabus.md").includes("No lectures this week (") && file(datedPlan, "reading-list.md").includes("No lectures this week ("), "the week without lectures is not dated in the syllabus and reading list");
    expect(!openRows.length || file(datedPlan, "syllabus.md").includes(": open class"), "open classes are not dated in the syllabus");
    // The page of links names each file by its lecture, and the syllabus links the notes.
    expect(!/>vol\d_[^<]*\.(pptx|pdf)</.test(file(base, "materials.html")), "materials.html shows a file name where a lecture title belongs");
    expect(file(base, "syllabus.md").includes("Lecture notes for students: "), "the syllabus does not link the lecture notes");

    // A single class set aside (a midterm, a holiday) holds no lecture, is not counted as open,
    // carries its label into every file, and survives being saved and reopened.
    const aside = { preset: first, weeks: 30, days: [1, 3], start: "2027-01-11", offWeeks: [4], offClasses: [[2, 1]], offLabels: { "2.1": "midterm", 4: "spring break" } };
    const withExam = planner.start(d, aside), plain = planner.start(d, Object.assign({}, aside, { offClasses: [], offLabels: {} }));
    const examWeek = withExam.schedule.weeks[1];
    expect(examWeek.noLecture.length === 1 && examWeek.noLecture[0].day === 1 && !examWeek.meetings.some((m) => m.day === 1), "a class set aside was given a lecture");
    expect(withExam.schedule.lectures.length === plain.schedule.lectures.length, "setting a class aside lost a lecture");
    expect(!examWeek.openDays.includes(1), "a class set aside is counted as an open class");
    expect(csvTable(withExam).some((row) => row.kind === "no lecture" && row.date === "2027-01-18" && row.title === "midterm"), "schedule.csv does not list the class set aside with its date and label");
    expect(csvTable(withExam).some((row) => row.kind === "no lectures" && row.title === "spring break"), "schedule.csv does not label the week without lectures");
    expect(file(withExam, "syllabus.md").includes("no lecture (midterm)") && file(withExam, "syllabus.md").includes("): spring break"), "the syllabus does not name the class and week set aside");
    expect(/DTSTART;VALUE=DATE:20270118\r\nDTEND;VALUE=DATE:20270119\r\nSUMMARY:midterm/.test(file(withExam, "calendar.ics")), "the calendar has no event for the labeled class set aside");
    const examAgain = planner.start(d, { code: withExam.code });
    expect(!examAgain.notice && examAgain.code === withExam.code && file(examAgain, "schedule.csv") === file(withExam, "schedule.csv"), "a plan with a class set aside does not reopen as it was saved");
    const asideFields = withExam.code.split("_");
    [asideFields.map((f, i) => (i === 11 ? "2c9" : f)), asideFields.map((f, i) => (i === 11 ? "2c1.2c1" : f)), asideFields.map((f, i) => (i === 12 ? "7=exam" : f)), asideFields.map((f, i) => (i === 12 ? "2.1=a%ZZ" : f))]
      .forEach((bad) => expect(planner.start(d, { code: bad.join("_") }).notice, `a damaged saved plan was opened without a notice: ${bad.slice(11).join("_")}`));

    // In a first week that starts midweek, "the first class" is the first one the week has.
    const lateStart = planner.start(d, { preset: first, weeks: 30, days: [1, 3, 5], start: "2027-01-13", offClasses: [[1, 1]], offLabels: { "1.1": "exam" } });
    expect(lateStart.schedule.weeks[0].noLecture.length === 1 && lateStart.schedule.weeks[0].noLecture[0].day === 3 && lateStart.schedule.lectures[0].day === 5, "the first class of a week that starts midweek cannot be set aside");
    // A class number the week does not have is reported, not dropped in silence.
    expect(planner.start(d, { preset: first, days: [1, 3], offClasses: [[2, 3]] }).budget.notes.some((note) => note.startsWith("2.3 was not set aside")), "a class the week does not have was dropped without a note");
    // Weeks set aside past the end of the term are not counted in the term's sentence.
    expect(/besides the 1 week you set aside/.test(planner.start(d, { preset: first, offWeeks: [2, 30], choice: { [withDeck[withDeck.length - 1].num]: "skip" } }).budget.rest) || planner.start(d, { preset: first, offWeeks: [2, 30], choice: { [withDeck[withDeck.length - 1].num]: "skip" } }).budget.over, "a week set aside past the term is counted in the term");
    // An open class row names the weekday of its date.
    const weekday = (iso) => ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][new Date(`${iso}T12:00:00`).getDay()];
    expect(csvTable(datedPlan).filter((row) => row.date && row.day).every((row) => row.day === weekday(row.date)), "a row of schedule.csv names a weekday that is not its date's");
    // Reading set before the first class waits for the first week that has one.
    const noFirstWeek = planner.start(d, { preset: first, weeks: 30, days: [1, 3], offClasses: [[1, 1], [1, 2]], choice: { [d.chapters[0].num]: "read" } });
    expect(!noFirstWeek.schedule.weeks[0].reading.length, "reading was placed in a week whose classes are all set aside");
    // A label is saved as typed, whatever it holds, and a link with it reopens.
    ["a".repeat(39) + " b", "a".repeat(39) + "\u{10400}", "L'été - révision"].forEach((label) => {
      const labeled = planner.start(d, { preset: first, offWeeks: [3], offLabels: { 3: label.slice(0, 0) + Array.from(label).slice(0, 40).join("").trim() } });
      expect(!planner.start(d, { code: labeled.code }).notice && planner.start(d, { code: labeled.code }).code === labeled.code, `a plan with the label "${label}" does not reopen`);
    });
    ["3=a~3=b", "3=a b", "3=%61"].forEach((labels) => expect(planner.start(d, { code: planner.start(d, { preset: first, offWeeks: [3] }).code.split("_").map((f, i) => (i === 12 ? labels : f)).join("_") }).notice, `a saved plan with labels written "${labels}" was opened without a notice`));

    // Each spreadsheet column holds what its heading says.
    const lectureRow = csvTable(base).find((row) => row.kind === "lecture");
    const taught = d.chapters.find((c) => c.lectures.some((lec) => lec.title === lectureRow.title));
    const deck = taught.lectures.find((lec) => lec.title === lectureRow.title);
    [["slides_pptx", deck.pptx], ["slides_pdf", deck.pdf], ["notes_pdf", deck.notes], ["study_sheet", taught.sheet_url], ["chapter", taught.book_url],
      ["written_for_minutes", String(deck.minutes)], ["week", "1"]].forEach(([column, value]) =>
      expect(lectureRow[column] === value, `schedule.csv: the ${column} column of the first lecture is "${lectureRow[column]}", not "${value}"`));

    // No line of the calendar file is longer than the format allows, even with accented text.
    const accented = JSON.parse(JSON.stringify(d));
    accented.chapters.find((c) => c.lectures.length).lectures[0].title = "é".repeat(70);
    const longLines = file(planner.start(accented, { preset: first, start: "2027-01-11" }), "calendar.ics").split("\r\n").filter((line) => utf8(line) > 75);
    expect(longLines.length === 0, `calendar.ics has ${longLines.length} lines longer than 75 bytes`);

    // A quotation mark inside a spreadsheet cell is doubled, as the format requires.
    const quoted = Object.keys(d.papers).find((n) => d.papers[n].some((paper) => paper.includes('"')));
    if (quoted) {
      const everything = planner.start(d, { preset: first, weeks: 30, choice: { [quoted]: "all" } });
      const paper = d.papers[quoted].find((p) => p.includes('"'));
      expect(file(everything, "schedule.csv").includes(paper.replace(/"/g, '""')), "a quotation mark in schedule.csv is not doubled");
    }

    // The overview lecture's reading reaches every file, each section with its own chapter's link.
    if (d.overview && d.overview.background.length) {
      const opened = planner.start(d, { preset: first, overview: true, start: "2027-01-11", weeks: 30 });
      const section = d.overview.background[0];
      const url = d.chapters.find((c) => c.num === section.chapter).book_url;
      ["schedule.csv", "syllabus.md", "calendar.ics"].forEach((name) =>
        expect(file(opened, name).replace(/\r\n /g, "").replace(/\\,/g, ",").includes(section.sections), `the overview lecture's reading is missing from ${name}`));
      expect(file(opened, "reading-list.md").includes(`[${section.sections}](${url})`), "the overview lecture's reading is missing from reading-list.md");
    }

    // A reading in another chapter links to that chapter.
    const lender = d.chapters.find((c) => c.lectures.some((lec) => lec.background.length));
    if (lender) {
      const background = lender.lectures.find((lec) => lec.background.length).background[0];
      const made = planner.start(d, { preset: first, weeks: 30, choice: { [lender.num]: "all" } });
      const url = d.chapters.find((c) => c.num === background.chapter).book_url;
      expect(file(made, "reading-list.md").includes(`[${background.sections} for background](${url})`), "a background reading does not link to its own chapter");
    }

    // Values the page would not accept are refused, not scheduled.
    [{ weeks: 0 }, { minutes: 5 }, { days: [6] }, { days: [1, 1] }, { start: "soon" }, { offClasses: [[2, 9]] }, { offClasses: [[2, 1], [2, 1]] }, { offWeeks: [9, 9] }, { offLabels: { 3: "exam" } }, { choice: { [withDeck[0].num]: "typo" } }, { choice: { 999: "all" } }, { preset: "no-such-plan" }]
      .forEach((how) => expect(refuses(d, how), `${JSON.stringify(how)} was accepted`));
  });

  if (problems.length) {
    console.error(problems.map((p) => `course planner check: ${p}`).join("\n"));
    return 1;
  }
  console.log(`course planner check: ${checked} checks passed for ${volumes().join(", ")}`);
  return 0;
}

function show(args) {
  const value = (flag) => { const i = args.indexOf(flag); return i < 0 ? undefined : args[i + 1]; };
  const numbers = (flag, separator) => value(flag).split(separator).map(Number);
  const how = { preset: value("--preset"), code: value("--code") };
  if (value("--weeks")) how.weeks = Number(value("--weeks"));
  if (value("--days")) how.days = numbers("--days", "");
  if (value("--minutes")) how.minutes = Number(value("--minutes"));
  if (value("--start")) how.start = value("--start");
  if (value("--off")) how.offWeeks = numbers("--off", ",");
  if (args.includes("--overview")) how.overview = true;
  if (args.includes("--back-to-back")) how.newWeekPerChapter = false;
  if (value("--share")) how.shareWeek = numbers("--share", ",");
  if (value("--set")) how.choice = Object.fromEntries(value("--set").split(",").map((pair) => pair.split("=")));
  const vol = how.code ? how.code.split("_")[0] : value("--vol") || volumes()[0];
  let made;
  try { made = planner.start(data(vol), how); } catch (error) { console.error(`course planner check: ${error.message}`); return 1; }
  if (made.notice) console.log(`NOTICE: ${made.notice}\n`);
  console.log(`${[made.budget.head, made.budget.rest].concat(made.budget.notes).join(" ")}\n\n${file(made, "syllabus.md")}\nPlan code: ${made.code}`);
  const out = value("--out");
  if (out) {
    made.files.forEach(([f, body]) => {
      const to = path.join(out, f);
      fs.mkdirSync(path.dirname(to), { recursive: true });
      fs.writeFileSync(to, body);
    });
    console.log(`Wrote ${made.files.length} files under ${out}`);
  }
  return 0;
}

const args = process.argv.slice(2);
process.exit(args.includes("--show") ? show(args) : check());
