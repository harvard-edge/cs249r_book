#!/usr/bin/env python3
"""Keep each lecture map's goals and minutes equal to its slides.

The slides are the approved version. This reads a deck's goals slide, section
names, and note timings, and writes them into the deck's lecture_map.yml:

    goals           the lines of the goals slide
    notes_minutes   the sum of every note's minutes
    core_minutes    the same, for notes tagged Core
    segments        each segment's name and minutes. The last segment ends
                    where the closing slides (Wrap-Up or Takeaways) begin.

Everything else in the map is left as it is.

    python3 tools/mapsync.py --check          # list maps that differ; exit 1
    python3 tools/mapsync.py                  # update every map
    python3 tools/mapsync.py vol3/05_kv_cache # one deck
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deckcheck import brace_args, strip_comments  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
META = re.compile(r"\\mlsysnotemeta\{([\d.]+) min\}\{([^}]*)\}")
UNIT = re.compile(r"\\begin\{frame\}.*?\\end\{frame\}|\\mlsysnote\{|\\mlsysdivider\b|\\section\{", re.S)
CLOSING = re.compile(r"^\\begin\{frame\}(?:\[[^\]]*\])?\{(?:Takeaways|Open questions|Questions with no single answer)")
GOAL_MACROS = {"goalline": 2, "numline": 2, "photoline": 2, "segline": 2}


def plain(s):
    """Slide text as plain text."""
    s = re.sub(r"\\(?:textbf|textit|emph|text|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\\\(?:\[[^\]]*\])?", " ", s).replace("~", " ").replace(r"\,", " ")
    s = re.sub(r"\\([%$&#_])", r"\1", s).replace("``", '"').replace("''", '"').replace("--", "–")
    return re.sub(r"\s+", " ", s).strip()


def num(x):
    return int(x) if x == int(x) else round(x, 2)


def goals_of(frames):
    """The lines of the first slide that lists three or more goals."""
    for frame in frames[:10]:
        body = frame.split(r"\note{")[0]
        listed = "you will be able to" in body
        if not listed and (r"\mlsysactivity" in body or r"\choice" in body):
            continue
        if listed:
            out = [plain(x) for x in re.findall(r"\\raggedright\\small ([^{}]*?)\\end\{minipage\}", body)]
            if len(out) >= 3:
                return out
        for macro, nargs in GOAL_MACROS.items():
            out = []
            for m in re.finditer(r"\\%s\*?(?:\[[^\]]*\])?(?=\{)" % macro, body):
                args, _ = brace_args(body, m.end(), nargs)
                out.append(plain(args[-1]))
            if len(out) >= 3:
                return out
        m = re.search(r"\\begin\{(itemize|enumerate)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", body, re.S)
        if m:
            items = [plain(x) for x in re.split(r"\\item(?:<[^>]*>)?(?![a-z])", m[2])[1:]]
            if len(items) >= 3:
                return items
    return None


def read_deck(tex):
    body = strip_comments(tex).split(r"\begin{document}", 1)[1]
    parts, frames, pending = [["", 0.0]], [], 0.0
    total = core = 0.0
    closing = divider = False
    for m in UNIT.finditer(body):
        s = m.group(0)
        if s.startswith(r"\mlsysdivider"):
            divider = True
            continue
        if s.startswith(r"\section"):
            (name,), _ = brace_args(body, m.end() - 1, 1)
            if divider:
                parts.append([plain(name), pending])
            elif len(parts) > 1 and not closing:
                # A section without a divider slide is the opening or the wrap-up.
                closing = True
                parts.append([None, pending])
            else:
                parts[-1][1] += pending
            pending, divider = 0.0, False
            continue
        if s.startswith(r"\mlsysnote"):
            (s,), _ = brace_args(body, m.end() - 1, 1)
            text, is_note = s, True
        else:
            frames.append(s)
            text, is_note = s, False
            if CLOSING.match(s) and len(parts) > 1 and not closing:
                closing = True
                parts.append([None, 0.0])
        mins = 0.0
        for v, tag in META.findall(text):
            mins += float(v)
            core += float(v) if tag == "Core" else 0
        total += mins
        if is_note:
            pending += mins       # belongs to the section or title that follows
        else:
            parts[-1][1] += mins + pending
            pending = 0.0
    segs = [p for p in parts[1:] if p[0] is not None]
    close = sum(p[1] for p in parts[1:] if p[0] is None)
    return dict(goals=goals_of(frames), total=num(total), core=num(core),
                opening=num(parts[0][1]), closing=num(close + pending),
                segments=[(n, num(v)) for n, v in segs])


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def sync(text, d):
    m = yaml.safe_load(text)
    # --- total and core minutes ---
    text = re.sub(r"^core_minutes:.*\n", "", text, flags=re.M)
    lines = f"notes_minutes: {d['total']}\ncore_minutes: {d['core']}\n"
    if re.search(r"^notes_minutes:", text, re.M):
        text = re.sub(r"^notes_minutes:.*\n(?:[ ]+.*\n)*", lambda _: lines, text, count=1, flags=re.M)
    else:
        text = re.sub(r"^(minutes:.*\n)", lambda x: x[1] + lines, text, count=1, flags=re.M)
    # --- goals ---
    if d["goals"] and m.get("goals") != d["goals"]:
        block = "goals:\n" + "".join(f"  - {quote(g)}\n" for g in d["goals"])
        if "goals" in m:
            text = re.sub(r"^goals:.*\n(?:(?:[ ]|-).*\n)*", lambda _: block, text, count=1, flags=re.M)
        else:
            text = re.sub(r"^(driving_question:.*\n(?:[ ]+.*\n)*)", lambda x: x[1] + "\n" + block, text, count=1, flags=re.M)
    # --- segments ---
    segs = m.get("segments") or []
    # Some decks give the opening or the wrap-up a divider of its own, and the
    # map lists only the teaching segments between them.
    sections = list(d["segments"])
    wrap = re.compile(r"wrap|synthesis", re.I)
    if sections and wrap.match(sections[-1][0]) and not (segs and wrap.match(segs[-1]["name"])):
        sections.pop()
    if len(sections) == len(segs) + 1:
        sections.pop(0)
    names = [n for n, _ in sections]
    want, head = [], 0
    if len(segs) > len(names) and segs[-1]["name"].lower().startswith("wrap"):
        tail = 1
    else:
        tail = 0
    head = len(segs) - len(names) - tail
    if segs and head in (0, 1):
        want = ([(segs[0]["name"], d["opening"])] if head else []) + sections
        want += [(segs[-1]["name"], d["closing"])] if tail else []
        b = re.search(r"^segments:.*\n(?:(?:[ ]|-|#).*\n|\n(?=[ ]))*", text, re.M)
        chunks = re.split(r"(?m)(?=^\s*- )", b.group(0))
        first = chunks[1]
        ind = re.match(r"\s*", first)[0]
        chunks = [chunks[0]] + [c for c in re.split(r"(?m)(?=^%s- )" % ind, "".join(chunks[1:])) if c]
        assert len(chunks) == len(want) + 1, "segment count"
        for i, (name, mins) in enumerate(want, 1):
            c, old = chunks[i], segs[i - 1]
            if old["name"] != name:
                c = re.sub(r"(name:\s*)(\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^,}\n#]+)", lambda x: x[1] + quote(name), c, count=1)
            if "minutes" in old:
                if old["minutes"] != mins:
                    c = re.sub(r"(\bminutes:\s*)(\"[^\"]*\"|'[^']*'|[\d.]+)", lambda x: x[1] + str(mins), c, count=1)
            elif "{" not in c.split("\n")[0]:
                c = re.sub(r"\n", f"\n{ind}  minutes: {mins}\n", c, count=1)
            chunks[i] = c
        text = text[:b.start()] + "".join(chunks) + text[b.end():]
    new = yaml.safe_load(text)
    # The edit may touch only these fields.
    for k in set(m) | set(new):
        if k not in ("goals", "notes_minutes", "core_minutes", "segments"):
            assert m.get(k) == new.get(k), k
    if want:
        got = [(s["name"], s["minutes"]) for s in new["segments"]]
        assert got == want, (got, want)
    elif segs:
        print("  segments do not match the sections:", [s["name"] for s in segs], names)
    assert not d["goals"] or new["goals"] == d["goals"]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("decks", nargs="*")
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if a map differs")
    a = ap.parse_args()
    dirs = [ROOT / d for d in a.decks] or sorted(p.parent for p in ROOT.glob("vol*/*/lecture_map.yml"))
    differ = 0
    for d in dirs:
        rel, path = d.relative_to(ROOT), d / "lecture_map.yml"
        deck = read_deck((d / f"{d.name}.tex").read_text())
        old = path.read_text()
        try:
            new = sync(old, deck)
        except (AssertionError, TypeError, KeyError) as e:
            print(f"{rel}: cannot sync: {type(e).__name__} {e}")
            differ += 1
            continue
        if not deck["goals"] and not d.name.startswith("00_"):   # course overviews have none
            print(f"{rel}: no goals slide found")
        if new != old:
            differ += 1
            if a.check:
                print(f"{rel}: lecture_map.yml differs from the slides; run tools/mapsync.py {rel}")
            else:
                path.write_text(new)
    print(f"{len(dirs)} maps, {differ} {'differ' if a.check else 'updated or in error'}")
    return 1 if a.check and differ else 0


if __name__ == "__main__":
    sys.exit(main())
