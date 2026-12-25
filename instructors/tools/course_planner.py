#!/usr/bin/env python3
"""Write the data files of the Instructor Hub's course planner from the sources.

One file per released volume, instructors/assets/planner/volN.json, plus
index.json, the list of volumes the page offers. They are read by
instructors/assets/course-planner.js on course-planner.qmd. Nothing in a file is
typed by hand; each field is read from the place that already owns it:

  chapters, parts, links     slides/tools/lectures.py (the registry the slides
                             site, the book, and the volume maps share)
  title, subtitle, question  the chapter file, through volume_maps.chapter_text
  lecture length and goals,  slides/volN/<deck>/lecture_map.yml
  after-class work, papers
  recommended sections       the `read:` line of each segment in lecture_map.yml,
                             reduced to section level (10.4.3 becomes 10.4) and
                             checked against the chapter's numbered headings
  ideas and who leans on     books/volN/<chapter>/*_concepts.yml: an idea a
  them                       chapter owns (primary_concepts, secondary_concepts,
                             claims) and the later chapters whose `touches`
                             list names it
  course name, classes per   the title and the Format line of the volume's
  week, starting plans,      syllabus page, every plan table in its Reading
  papers                     schedule section, and its Suggested papers table

A `touches` entry records that a chapter uses an earlier idea. It does not say
whether the idea is a prerequisite or a passing mention, so the planner
presents the list as ideas a plan leaves out, not as hard requirements.

What the sources must look like, and what to do when one changes, is in
instructors/README.md under "Maintaining the course planner". Every failure
below names the file to fix.

Usage: python3 instructors/tools/course_planner.py             write the files
       python3 instructors/tools/course_planner.py --check     fail if a file is stale
       python3 instructors/tools/course_planner.py --explain   print what was read from
                                                               each source, to review by eye
"""

import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import volume_maps  # noqa: E402  (shares the chapter reader and the lecture registry)

ROOT = volume_maps.ROOT
HUB = volume_maps.HUB
OUT = HUB / "assets" / "planner"
lectures = volume_maps.lectures

# The syllabus page of each volume's course. This is the one fact about a
# volume kept here. A volume gets a data file when volume_maps.UNRELEASED no
# longer lists it, so the live site never serves chapter data for a draft.
SYLLABUS = {
    "vol1": "foundations-syllabus.qmd",
    "vol2": "scale-syllabus.qmd",
    "vol3": "agentic-syllabus.qmd",
    "vol4": "vol4/index.qmd",
}
RELEASED = [vol for vol in volume_maps.VOLUMES if vol not in volume_maps.UNRELEASED]
COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
# What the page's term fields accept. Written to index.json; the check script
# fails if LIMITS in assets/course-planner.js says otherwise.
LIMITS = {"weeks": [1, 30], "minutes": [30, 240]}


def stop(message: str):
    sys.exit(f"course_planner.py: {message}")


def text(value) -> str:
    """Plain text for JSON: tags, entities, Markdown emphasis, and index marks removed."""
    value = html.unescape(re.sub(r"</?[A-Za-z][^<>]*>", "", str(value)))
    value = re.sub(r"\\index\{[^}]*\}", "", " ".join(value.split()))
    for mark in ("**", "__", "*", "_"):  # the doubled marks first, each only as a pair around words
        value = re.sub(rf"(?<!\w){re.escape(mark)}(?=\S)(.+?)(?<=\S){re.escape(mark)}(?!\w)", r"\1", value)
    return value


# ---- readings ---------------------------------------------------------------

# A `read:` line names book sections and, beside them, numbered boxes, tables,
# pages, and outside documents. A dotted number counts as a section of the book
# when it is written like one:
#   in the deck's own chapter   bare (10.4), or after §, Sec., or Section
#   in another chapter          only after §, Sec., or Section
# A number that follows any other word ("Napkin Math 10.1", "War Story 10.2",
# "pp. 10.2") is not a section, and neither are the numbers listed after it.
# The few words in PLAIN may come before a bare section number.
# "the guide, sections 3.1 and 3.2" in lower case names an outside document.
NUMBER = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})(?:\.\d+)*(?!\d)")
MARK = re.compile(r"(?:§|\bSec\.|\bSections?)\s*$")  # the text before a number ends with a section mark
WORD = re.compile(r"([A-Za-z]+)\.?\s*§?\s*$")  # the word just before a number
PLAIN = {"see", "read", "also", "and", "or", "to", "through"}
# What stands between two items of one list or the two ends of a range: "10.1, 10.3 and 10.5", "10.4 to 10.6".
SEPARATOR = re.compile(r"^\s*(?:,|;|and|or|to|through|–|-)*\s*(?:,\s*and)?\s*§?\s*$")
RANGE = re.compile(r"^\s*(?:to|through|–|-)\s*§?\s*$")
SHORT_END = re.compile(r"\s*(?:to|through|–|-)\s*(\d{1,2})(?!\d|\.\d)")  # the 6 of "10.4–6"


def sections(read: str, own: int, skipped: list = None) -> set:
    """The (chapter, section) pairs a `read:` line names, at section level.

    `own` is the deck's chapter. Numbers that were not taken as sections are
    added to `skipped`, when given, for the report --explain prints.
    """
    found = set()
    last_end, last, last_was_section = 0, None, False  # the previous number in the line
    for match in NUMBER.finditer(read):
        chapter, section = int(match[1]), int(match[2])
        gap, before = read[last_end:match.start()], read[:match.start()]
        if MARK.search(before):
            is_section = True
        elif last is not None and SEPARATOR.match(gap) and chapter == last[0]:
            is_section = last_was_section  # the next item of a list is what the item before it was
        else:
            word = WORD.search(before)
            is_section = chapter == own and (not word or word[1].lower() in PLAIN)
        if is_section:
            found.add((chapter, section))
            if last_was_section and RANGE.match(gap) and last[0] == chapter and last[1] < section:
                found.update((chapter, k) for k in range(last[1], section + 1))
            short = SHORT_END.match(read, match.end())
            if short and match[0].count(".") == 1 and section < int(short[1]):
                found.update((chapter, k) for k in range(section, int(short[1]) + 1))
        elif skipped is not None:
            skipped.append(f"{match[0]} in `read: {read}`")
        last_end, last, last_was_section = match.end(), (chapter, section), is_section
    return found


# The rule above, by example. These are checked on every run, so a change to the
# rule that breaks one of them stops the tool. The deck's own chapter is 10.
READ_EXAMPLES = {
    "10.4.3, 10.5": {(10, 4), (10, 5)},
    "Sec. 10.4-10.6": {(10, 4), (10, 5), (10, 6)},
    "§10.4–6": {(10, 4), (10, 5), (10, 6)},
    "§§10.1–10.2; see §10.4–6.": {(10, 1), (10, 2), (10, 4), (10, 5), (10, 6)},
    "§10.1, review 10.4": {(10, 1)},
    "§10.1; 3.4": {(10, 1)},
    "System Paradigms, §2.1, 2.3": {(2, 1), (2, 3)},
    "§10.4 to §10.6": {(10, 4), (10, 5), (10, 6)},
    "Section 10.4": {(10, 4)},
    "§10.4, §10.5, and §10.7": {(10, 4), (10, 5), (10, 7)},
    "see 10.1, 10.3 and 10.5": {(10, 1), (10, 3), (10, 5)},
    "§10.4.3 (uniform quantization), Napkin Math 10.1": {(10, 4)},
    "§10.7.2 (Napkin Math 10.2, 10.3)": {(10, 7)},
    "Callout 10.2": set(),
    "Worked Example 10.3": set(),
    "War Story 10.1": set(),
    "pp. 10.2-10.4": set(),
    "System Paradigms, §2.1; Model Serving, §13.6": {(2, 1), (13, 6)},
    "§10.7.5 (equation 6); the vendor guide, sections 3.1 and 3.2": {(10, 7)},
    "Appendix A.2": set(),
    "outside source": set(),
}


def section_list(chapter: int, numbers) -> str:
    """Section numbers of one chapter as runs: 10.1–10.3, 10.5."""
    runs = []
    for k in sorted(set(numbers)):
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return "§" + ", ".join(f"{chapter}.{a}" if a == b else f"{chapter}.{a}–{chapter}.{b}" for a, b in runs)


def numbered_sections(vol: str, slug: str) -> int:
    """How many numbered sections a chapter has: its `##` headings, without the unnumbered ones."""
    count, fenced = 0, False
    for line in (ROOT / "books" / vol / slug / f"{slug}.qmd").read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("## ") and ".unnumbered" not in line:
            count += 1
    return count


def lecture_record(vol: str, lecture: dict, num: int, section_count: dict, skipped: list) -> dict:
    """One deck as the page needs it. `num` is its chapter, or 0 for the course overview."""
    path = ROOT / "slides" / vol / lecture["deck"] / "lecture_map.yml"
    where = path.relative_to(ROOT)
    data = lectures.read_yaml(path) if path.exists() else {}
    lines = [str(segment.get("read") or "") for segment in data.get("segments") or []]
    source = "segments"
    if not any(lines):
        # An outline whose segments name no reading still names one per question.
        lines = [str(q.get("read") or "") for q in data.get("concept_questions") or []]
        source = "questions" if any(lines) else "none"
    named = set()
    for line in lines:
        not_sections = []
        found = sections(line, num, not_sections)
        skipped += [f"{where}: {item}" for item in not_sections]
        for chapter, section in found:
            if chapter not in section_count:
                stop(f"{where}: the line `read: {line}` names §{chapter}.{section}, but the volume has no chapter {chapter}. "
                     f"Correct the number. To point at another book, name it in words without a section number.")
            if not 1 <= section <= section_count[chapter]:
                stop(f"{where}: the line `read: {line}` names §{chapter}.{section}, but chapter {chapter} has "
                     f"{section_count[chapter]} numbered sections. Correct the section number in that line. If the "
                     f"number is a box, a table, or a page, write its kind before it, as in \"Napkin Math {chapter}.{section}\".")
            named.add((chapter, section))
    own = [s for c, s in named if c == num]
    other = sorted({c for c, _ in named if c != num})
    return {
        "title": text(lecture["title"]),
        "minutes": data.get("minutes"),
        "core_minutes": data.get("core_minutes"),
        "goals": [text(g) for g in data.get("goals") or []],
        "read": section_list(num, own) if own else "",
        "read_from": source if own else "none",
        "background": [{"chapter": c, "sections": section_list(c, [s for cc, s in named if cc == c])} for c in other],
        # The deck's own closing slide, as plain text: what to read and practise
        # after class, and the papers it points to.
        "after_class": [text(item) for item in (data.get("closing") or {}).get("read_and_practice") or []],
        "further_reading": [text(item.get("cite", "")) for item in (data.get("closing") or {}).get("further_reading") or []
                            if isinstance(item, dict) and item.get("cite")],
        "slides_url": lecture["slides_url"],
        "pdf": lecture["pdf"],
        "pptx": lecture["pptx"],
        "notes": lecture["notes"],
    }


# ---- ideas ------------------------------------------------------------------

def concept_file(vol: str, chapter: str) -> dict:
    found = sorted((ROOT / "books" / vol / chapter).glob("*_concepts.yml"))
    if len(found) != 1:
        stop(f"books/{vol}/{chapter} has {len(found)} files named *_concepts.yml and the planner needs exactly one. "
             f"Without it, the ideas this chapter teaches and uses would silently leave every plan.")
    return (yaml.safe_load(found[0].read_text(encoding="utf-8")) or {}).get("concept_map") or {}


def ideas(vol: str, order: list) -> tuple:
    """Each chapter's main ideas, and every idea a later chapter's `touches` names."""
    number = {slug: n for n, slug in enumerate(order, start=1)}
    maps = {slug: concept_file(vol, slug) for slug in order}
    owned, teaches, broken = {}, {}, []
    for slug, cmap in maps.items():
        claims = cmap.get("claims") or {}
        primary = [str(c) for c in cmap.get("primary_concepts") or []]
        teaches[slug] = [text(c) for c in primary]
        for name in primary + [str(c) for c in cmap.get("secondary_concepts") or []]:
            owned[(slug, name)] = {"name": text(name), "owner": number[slug], "main": name in primary,
                                   "claim": text(claims.get(name, "")), "used_in": []}
    for slug, cmap in maps.items():
        for touch in cmap.get("touches") or []:
            if touch.get("volume") not in (None, vol):
                continue  # an idea another volume owns is outside this plan
            key = (str(touch.get("owner")), str(touch.get("concept")))
            if key not in owned:
                broken.append(f"  books/{vol}/{slug}: touches '{key[1]}' of '{key[0]}'")
            elif number[slug] not in owned[key]["used_in"]:
                owned[key]["used_in"].append(number[slug])
    if broken:
        stop("these `touches` entries name an idea its owner chapter does not list under primary_concepts or "
             "secondary_concepts. Either the idea was renamed (rename it in each line below) or the owner's "
             "concepts file is missing it:\n" + "\n".join(broken))
    used = [dict(idea, used_in=sorted(idea["used_in"])) for idea in owned.values() if idea["used_in"]]
    return teaches, sorted(used, key=lambda i: (i["owner"], i["name"]))


# ---- the syllabus page ------------------------------------------------------

def section_of(page: str, anchor: str) -> str:
    """The text of the `##` section whose heading carries {#anchor}, or ''."""
    match = re.search(rf"(?ms)^## [^\n]*\{{#{anchor}\}}[^\n]*\n(.*?)(?=^## |\Z)", page)
    return match[1] if match else ""


def table_rows(block: str, at: str) -> list:
    """The numbered rows of the one table in a block, as lists of cells.

    Every row has as many cells as the header and a filled last cell. Its first
    cell is a week number, or empty in a row that only names a part of the
    book (such rows are left out). Anything else stops the tool, so a row cannot
    drop out of a plan, or shift its columns, because of how it was typed.
    """
    lines = block.splitlines()
    table = [i for i, line in enumerate(lines) if line.lstrip().startswith("|")]
    if not table:
        return []
    if table != list(range(table[0], table[-1] + 1)):
        stop(f"{at}: the table is split by a line that is not a table row (a blank line, perhaps). Rows after it would be lost.")

    def cells(line: str) -> list:
        inner = re.sub(r"^\s*\||\|\s*$", "", line)  # one pipe off each end, so an empty cell stays a cell
        return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", inner)]

    width = len(cells(lines[table[0]]))
    rows = []
    for i in table[2:]:  # after the header row and the row of dashes
        row = cells(lines[i])
        if len(row) != width:
            stop(f"{at}: a row has {len(row)} cells and the header has {width}: {lines[i].strip()}")
        if not row[0] and not any(row[2:]):
            continue  # a row that names a part of the book
        if not row[0].isdigit():
            stop(f"{at}: the Week column must hold a number alone. It reads \"{row[0]}\" in: {lines[i].strip()}")
        if not row[-1]:
            stop(f"{at}, week {row[0]}: the last column is empty")
        rows.append(row)
    return rows


def course_format(name: str, page: str) -> tuple:
    """The course name, classes per week, and minutes per class a syllabus states."""
    title = re.search(r'(?m)^title:\s*"?(.+?)"?\s*$', page)
    stated = re.search(r"\*\*Format\*\*[^\n]*?\b(\w+) (\d+)-minute lectures per week", page)
    if not title:
        stop(f"instructors/{name} has no `title:` line, which names the course")
    if not stated or stated[1].lower() not in COUNT_WORDS:
        stop(f"instructors/{name}: the Format row must say how often the class meets in the words "
             f"\"with two 75-minute lectures per week\" (a count from one to five, then the minutes). "
             f"The planner's starting plans use that count and length.")
    low, high = LIMITS["minutes"]
    if not low <= int(stated[2]) <= high:
        stop(f"instructors/{name}: the Format row gives lectures of {stated[2]} minutes; the planner takes {low} to {high}")
    return text(title[1]), COUNT_WORDS[stated[1].lower()], int(stated[2])


def week_links(vol: str, at: str, row: list, known: set, previous: int) -> list:
    """The chapters one row of a plan table links in its Slides column, checked."""
    cell = row[-1]
    linked = re.findall(rf"\[Ch (\d+)\]\([^)]*/slides/{vol}\.html#ch-(\d+)\)", cell)
    if not linked or len(linked) != cell.count("]("):
        stop(f"{at}, week {row[0]}: every link in the Slides column must look like "
             f"[Ch 4](https://mlsysbook.ai/slides/{vol}.html#ch-04), pointing at this volume's slides page. This cell reads: {cell}. "
             f"A week with no lecture (an exam, a break) cannot be a row yet; leave it out and say so above the table.")
    chapters = []
    for shown, target in linked:
        n = int(target)
        if int(shown) != n:
            stop(f"{at}, week {row[0]}: the link says Ch {shown} but points to #ch-{target}")
        if n not in known:
            stop(f"{at}, week {row[0]}: chapter {n} is not in the volume")
        if n <= previous:
            stop(f"{at}, week {row[0]}: chapter {n} comes after chapter {previous}. The planner teaches "
                 f"chapters in book order and each chapter once, so a table must list them that way.")
        chapters.append(n)
        previous = n
    return chapters


def week_choices(chapters: list, lecture_count: dict, per_week: int) -> tuple:
    """What a week's linked chapters get: ({chapter: choice}, those that share the week, those set to reading).

    A chapter alone in its week gets every lecture. Chapters that share a week
    get one lecture each. When a week links more chapters than it has classes,
    the last chapter and as many of the first as there are other classes keep
    their lecture, and the ones between are set to reading. A chapter with no
    deck yet is a reading.
    """
    with_deck = [n for n in chapters if lecture_count[n]]
    choice = {n: "all" if len(with_deck) == 1 or lecture_count[n] == 1 else "one" for n in with_deck}
    to_reading = with_deck[per_week - 1:-1] if len(with_deck) > per_week else []
    choice.update({n: "read" for n in to_reading})
    shares = [n for n in with_deck[1:] if n not in to_reading]
    return choice, shares, to_reading


# The rule above, by example, checked on every run. Each chapter here has two
# decks: (chapters linked in the week, classes a week) -> (choices, share, set to reading).
WEEK_EXAMPLES = {
    ((4,), 2): ({4: "all"}, [], []),
    ((4, 5), 2): ({4: "one", 5: "one"}, [5], []),
    ((4, 5, 6), 2): ({4: "one", 5: "read", 6: "one"}, [6], [5]),
    ((4, 5, 6, 7), 3): ({4: "one", 5: "one", 6: "read", 7: "one"}, [5, 7], [6]),
}


def plan_of(vol: str, name: str, label: str, block: str, lecture_count: dict, per_week: int) -> tuple:
    """One plan table as a starting plan, and the chapters each of its weeks links."""
    at = f"instructors/{name}, table \"{label}\""
    rows = table_rows(block, at)
    stated = re.search(r"\((\d+) weeks?\)", label)
    if not rows:
        stop(f"{at}: no numbered rows found under the heading")
    if [int(row[0]) for row in rows] != list(range(1, len(rows) + 1)):
        stop(f"{at}: the Week column must count 1, 2, 3, ... with no gap or repeat; it reads "
             f"{', '.join(row[0] for row in rows)}")
    if not stated or int(stated[1]) != len(rows):
        stop(f"{at}: the heading must end with the number of weeks in brackets and match the table, "
             f"which has {len(rows)} rows. Write the heading as \"### Name ({len(rows)} weeks)\".")
    if len(rows) > LIMITS["weeks"][1]:
        stop(f"{at}: the planner takes terms of up to {LIMITS['weeks'][1]} weeks")
    states = {n: "read" for n in lecture_count}  # a chapter no week links is a reading
    join, set_to_reading, week_chapters, previous = [], [], {}, 0
    for row in rows:
        chapters = week_links(vol, at, row, set(lecture_count), previous)
        previous = chapters[-1]
        week_chapters[int(row[0])] = chapters
        choice, shares, to_reading = week_choices(chapters, lecture_count, per_week)
        states.update(choice)
        join += shares
        set_to_reading += to_reading
    # `states` and `join` are the names the page reads; `set_to_reading` is for --explain.
    plan = {"id": re.sub(r"[^a-z0-9]+", "-", label.split("(")[0].strip().lower()).strip("-"), "label": label,
            "weeks": len(rows), "states": {str(n): states[n] for n in sorted(states)}, "join": sorted(join),
            "set_to_reading": set_to_reading}
    return plan, week_chapters


def syllabus(vol: str, lecture_count: dict) -> dict:
    """What the volume's syllabus page states: the course, its format, plans, and papers."""
    name = SYLLABUS[vol]
    page = (HUB / name).read_text(encoding="utf-8")
    course, per_week, minutes = course_format(name, page)
    schedule = section_of(page, "schedule")
    found = re.findall(r"(?ms)^### ([^\n{]*\(\d+ weeks?\))[ \t]*(?:\{[^}\n]*\})?[ \t]*\n(.*?)(?=^### |\Z)", schedule)
    headings = re.findall(r"(?m)^### (.+)$", schedule)
    if len(headings) != len(found):
        odd = [h for h in headings if not re.fullmatch(r"[^{]*\(\d+ weeks?\)\s*(?:\{[^}]*\})?\s*", h)]
        stop(f"instructors/{name}: every `###` heading in the section {{#schedule}} must be a plan table named like "
             f"\"### Quarter (10 weeks)\", with a lower-case \"weeks\" and nothing after the bracket. This one is not, so its plan would be lost: {'; '.join(odd)}")
    if not found:
        stop(f"instructors/{name}: the section with the anchor {{#schedule}} needs at least one plan table "
             f"under a heading such as \"### Semester (16 weeks)\"")
    plans, weeks_of = [], None
    for label, block in found:
        plan, week_chapters = plan_of(vol, name, label.strip(), block, lecture_count, per_week)
        if plan["id"] in [p["id"] for p in plans]:
            stop(f"instructors/{name}: two plan tables are both named \"{plan['id']}\"")
        plans.append(plan)
        weeks_of = weeks_of or week_chapters  # the Suggested papers table counts weeks of the first plan
    papers = {}
    if re.search(r"(?m)^\s*\|.*\|\s*Paper\s*\|\s*$", page.replace(section_of(page, "papers"), "")):
        stop(f"instructors/{name}: a table with a Paper column is outside the section with the anchor {{#papers}}, "
             f"so the planner would leave its papers out. Write its heading as \"## Suggested papers {{#papers}}\".")
    for row in table_rows(section_of(page, "papers"), f"instructors/{name}, table of suggested papers"):
        chapters = weeks_of.get(int(row[0]))
        if not chapters:
            stop(f"instructors/{name}: a suggested paper is listed for week {row[0]}, which the first plan table "
                 f"(\"{plans[0]['label']}\") lacks. Paper weeks are weeks of that table.")
        if not text(row[-1]):
            stop(f"instructors/{name}: the suggested paper for week {row[0]} has no text")
        papers.setdefault(str(chapters[0]), []).append(text(row[-1]))
    return {"course": course, "per_week": per_week, "minutes": minutes, "plans": plans, "papers": papers}


# ---- one volume -------------------------------------------------------------

def deck_minutes(vol: str, decks: list) -> int:
    """The one length every deck of the volume is written for."""
    lengths = sorted({lec["minutes"] for lec in decks}, key=str)
    if len(lengths) != 1 or not isinstance(lengths[0], int) or lengths[0] <= 0:
        usual = max(lengths, key=lambda length: sum(lec["minutes"] == length for lec in decks))
        odd = [lec["title"] for lec in decks if lec["minutes"] != usual][:5] or [decks[0]["title"]]
        stop(f"the decks of {vol} must all be written for one length, a whole number of minutes; they give "
             f"{', '.join(map(str, lengths))} (for example {'; '.join(odd)}). The planner fits lectures into a class "
             f"by one deck length per volume. Give every lecture_map.yml of the volume the same `minutes:`, or teach "
             f"schedule() in instructors/assets/course-planner.js to add up lengths.")
    return lengths[0]


def volume_data(vol: str, registry: list) -> tuple:
    """The volume's data file, and the numbers in its `read:` lines that were not taken as sections."""
    if vol not in SYLLABUS or not (HUB / SYLLABUS[vol]).exists():
        stop(f"{vol} is released (volume_maps.UNRELEASED no longer lists it) but SYLLABUS in this file names no "
             f"syllabus page that exists for it. Add or correct its line there.")
    number, title, _ = volume_maps.VOLUMES[vol]
    parts = lectures.book_parts(vol)
    canon = volume_maps.canonical_volume_chapters(vol, registry)
    order = [chapter["chapter"] for chapter in canon]
    section_count = {chapter["num"]: numbered_sections(vol, chapter["chapter"]) for chapter in canon}
    teaches, used = ideas(vol, order)
    chapters, skipped = [], []
    for chapter in canon:
        slug, num = chapter["chapter"], chapter["num"]
        words = volume_maps.chapter_text(vol, slug)
        chapters.append({
            "num": num,
            "title": text(words["title"]),
            "subtitle": text(words["subtitle"]),
            "question": text(words["question"]),
            "part": parts.get(slug, ""),
            "book_url": chapter["book_url"],
            "sheet_url": chapter.get("sheet_url", ""),
            "teaches": teaches.get(slug, []),
            "lectures": [lecture_record(vol, lec, num, section_count, skipped) for lec in chapter.get("lectures") or []],
        })
    first = next((ch for ch in registry if ch["num"] == 0), None)  # the registry lists the overview deck as chapter 0
    overview = lecture_record(vol, first["lectures"][0], 0, section_count, skipped) if first else None
    decks = [lec for ch in chapters for lec in ch["lectures"]] + ([overview] if overview else [])
    stated = syllabus(vol, {ch["num"]: len(ch["lectures"]) for ch in chapters})
    # A saved plan records one choice per chapter, in order. This mark changes
    # when the list of chapters does, so the page can refuse an older plan
    # instead of applying its choices to different chapters.
    names = "|".join(re.sub(r"^\d+_", "", slug) for slug in order)
    return {
        "volume": {"id": vol, "number": number, "title": title, "course": stated["course"],
                   "classes_per_week": stated["per_week"], "class_minutes": stated["minutes"],
                   "deck_minutes": deck_minutes(vol, decks), "chapter_list": hashlib.sha1(names.encode()).hexdigest()[:6]},
        "overview": overview,
        "chapters": chapters,
        "ideas": used,
        "plans": stated["plans"],
        "papers": stated["papers"],
    }, skipped


def explain(vol: str, data: dict, skipped: list):
    """What was read, in a form a person can check against the sources by eye."""
    v = data["volume"]
    print(f"\n{v['number']}: {v['course']}  ({SYLLABUS[vol]})")
    print(f"  format: {v['classes_per_week']} classes a week of {v['class_minutes']} minutes; decks are written for {v['deck_minutes']}")
    for plan in data["plans"]:
        by = {state: [n for n, s in plan["states"].items() if s == state] for state in ("all", "one", "read")}
        print(f"  plan \"{plan['label']}\" (id {plan['id']}): every lecture of chapters {', '.join(by['all']) or 'none'}; "
              f"one lecture of {', '.join(by['one']) or 'none'}; reading only {', '.join(by['read']) or 'none'}")
        if plan["set_to_reading"]:
            print(f"    a week links more chapters than it has classes, so these were set to reading: {', '.join(map(str, plan['set_to_reading']))}")
    print(f"  papers: {sum(len(p) for p in data['papers'].values())} for chapters {', '.join(data['papers']) or 'none'}")
    print("  readings (lecture: sections read, and where the line came from):")
    for chapter in data["chapters"]:
        for lec in chapter["lectures"]:
            note = {"segments": "", "questions": "  [no segment has a read: line; taken from the questions]",
                    "none": "  [no section named: the planner assigns the whole chapter]"}[lec["read_from"]]
            also = f"; background {', '.join(b['sections'] for b in lec['background'])}" if lec["background"] else ""
            print(f"    {chapter['num']:>2}  {lec['title']}: {lec['read'] or 'whole chapter'}{also}{note}")
    print(f"  ideas a later chapter uses: {len(data['ideas'])}")
    print(f"  numbers in read: lines that were not taken as sections ({len(skipped)}), to check that each is a box, a table, or an outside source:")
    for line in skipped:
        print(f"    {line}")


# Tables the reader must take, and tables it must refuse, checked on every run.
TABLE_HEAD = "| Week | Topic | Paper |\n|---|---|---|\n"
TABLES_READ = {
    TABLE_HEAD + "| 4 | Data | A paper |\n": [["4", "Data", "A paper"]],
    TABLE_HEAD + "| | **Part I** | |\n| 4 | Data | A \\| B |\n": [["4", "Data", "A | B"]],
}
TABLES_REFUSED = {
    "a week that is not a number alone": TABLE_HEAD + "| Week 4 | Data | A paper |\n",
    "a filled row with no week": TABLE_HEAD + "| | Data | A paper |\n",
    "an empty last column": TABLE_HEAD + "| 4 | Data | |\n",
    "adjacent pipes": TABLE_HEAD + "| 4 | Data ||\n",
    "a row with too few cells": TABLE_HEAD + "| 4 | A paper |\n",
    "a blank line inside the table": TABLE_HEAD + "| 4 | Data | A paper |\n\n| 5 | More | Another |\n",
}


def self_check():
    """The documented examples of the rules that are easy to break by editing them."""
    for table, expected in TABLES_READ.items():
        if table_rows(table, "self-check") != expected:
            stop(f"table_rows() no longer reads this table as documented in TABLES_READ:\n{table}")
    for what, table in TABLES_REFUSED.items():
        try:
            table_rows(table, "self-check")
        except SystemExit:
            continue
        stop(f"table_rows() no longer refuses {what} (TABLES_REFUSED)")
    for line, expected in READ_EXAMPLES.items():
        if sections(line, 10) != expected:
            stop(f"the reading rule no longer gives the documented answer for `read: {line}`: "
                 f"{sorted(sections(line, 10))} instead of {sorted(expected)}. Fix sections() or READ_EXAMPLES.")
    for (chapters, per_week), expected in WEEK_EXAMPLES.items():
        got = week_choices(list(chapters), {n: 2 for n in chapters}, per_week)
        if got != expected:
            stop(f"the rule for a week that links chapters {chapters} with {per_week} classes a week no longer "
                 f"gives the documented answer: {got} instead of {expected}. Fix week_choices() or WEEK_EXAMPLES.")


def write_together(new_text: dict):
    """Writes the files that changed. They describe one state of the book, so
    they change together or not at all: if one cannot be written, those already
    written are put back."""
    OUT.mkdir(parents=True, exist_ok=True)
    before = {name: (OUT / name).read_bytes() if (OUT / name).exists() else None for name in new_text}
    try:
        for name, new in new_text.items():
            (OUT / name).write_text(new, encoding="utf-8")
    except OSError as error:
        for name, old in before.items():
            try:
                (OUT / name).write_bytes(old) if old is not None else (OUT / name).unlink(missing_ok=True)
            except OSError:
                pass  # this is the file that could not be written
        stop(f"could not write instructors/assets/planner/ ({error}); the data files were left as they were")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a data file is out of date")
    parser.add_argument("--explain", action="store_true", help="print what was read from each source")
    args = parser.parse_args()
    self_check()
    registry = lectures.volumes()
    # Every volume is built before any file is written, so a source that does not fit stops the tool with the files untouched.
    built = {vol: volume_data(vol, registry[vol]) for vol in RELEASED}
    files = {f"{vol}.json": data for vol, (data, _) in built.items()}
    files["index.json"] = {"volumes": [{"id": vol, "label": f"{data['volume']['number']}: {data['volume']['title']}"}
                                       for vol, (data, _) in built.items()],
                           "limits": LIMITS}
    extra = sorted(p.name for p in OUT.glob("*.json") if p.name not in files) if OUT.exists() else []
    if extra:
        stop(f"instructors/assets/planner holds {', '.join(extra)}, which no released volume owns. "
             f"Remove it with `git rm`, or release the volume in volume_maps.UNRELEASED.")
    if args.explain:
        for vol, (data, skipped) in built.items():
            explain(vol, data, skipped)
        return 0
    stale = {}  # file name -> its new text, for each file that is missing or differs
    for name, data in files.items():
        new = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
        if not (OUT / name).exists() or (OUT / name).read_text(encoding="utf-8") != new:
            stale[name] = new
    if stale and not args.check:
        write_together(stale)
    if args.check and stale:
        print(f"Out of date: {', '.join(stale)}. Run python3 instructors/tools/course_planner.py")
        return 1
    print("course planner: " + (f"wrote {', '.join(stale)}" if stale else "up to date"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
