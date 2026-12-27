#!/usr/bin/env python3
"""Convert PDF slide decks to PowerPoint (PPTX) using high-resolution images.

Each PDF page is rendered at 300 DPI via pdftoppm (poppler) and placed as a
full-bleed image on a 16:9 PowerPoint slide. The result is visually identical
to the PDF, for presenting in PowerPoint or Keynote with annotations and
presenter view. Slides are images, not editable text, with one exception:
the title slide's presenter line. Where a deck still shows the theme's
placeholder ("Your Name · Your University"), that line is left out of the
picture and placed as a text box in the same spot, so an instructor types
their own name over it.

Speaker notes: when <deck>-notes.pdf sits beside <deck>.pdf (built with
`make notes V=<n> D=<deck>`) and has one page per slide, each page's note is
copied into that slide's notes pane, so presenter view shows the script.
Each note starts at its timing tag, "[N min]". Handout and notes PDFs passed
in a batch glob are skipped.

Descriptions: each slide picture carries alternative text for screen readers,
made of the words on the page and the descriptions of its pictures, which the
theme writes into the PDF (images/alt.tex in each deck).

Requirements:
    - pdftoppm (poppler-utils): apt install poppler-utils / brew install poppler
    - python-pptx:             pip install python-pptx
    - Pillow:                  pip install Pillow
    - PyMuPDF (speaker notes, descriptions): pip install pymupdf

Usage:
    python3 pdf2pptx.py input.pdf                    # -> input.pptx
    python3 pdf2pptx.py input.pdf -o output.pptx     # explicit output
    python3 pdf2pptx.py _build/vol1/*.pdf             # batch convert
    python3 pdf2pptx.py _build/vol1/*.pdf --dpi 200   # lower DPI (smaller files)
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path

def check_dependencies():
    if not shutil.which("pdftoppm"):
        print("ERROR: pdftoppm not found. Install poppler:", file=sys.stderr)
        print("  macOS:  brew install poppler", file=sys.stderr)
        print("  Ubuntu: sudo apt install poppler-utils", file=sys.stderr)
        sys.exit(1)
    try:
        from pptx import Presentation  # noqa: F401
    except ImportError:
        print("ERROR: python-pptx not found. Install:", file=sys.stderr)
        print("  pip install python-pptx Pillow", file=sys.stderr)
        sys.exit(1)


NOTE_START = re.compile(r"(?:\[\d+(?:\.\d+)?\s*min\]|\b\d+(?:\.\d+)?\s*min\s*[·\u00b7])")
FRAME_NUM_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
CUE_START_RE = re.compile(r"^(?:Check|Watch for|Work it out|Next|Optional(?:\s*\([^)]*\))?)\s*:")


def page_count(pdf_path: str) -> int:
    out = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def copy_properties(pdf_path: str, prs) -> None:
    """Copy title, author, and subject (which names the slides release) from
    the PDF to the PowerPoint file properties."""
    out = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True).stdout
    for key in ("Title", "Author", "Subject"):
        m = re.search(rf"^{key}:[ \t]*(\S.*)$", out, re.M)
        if m:
            setattr(prs.core_properties, key.lower(), m.group(1).strip()[:255])


def _rejoin_lines(lines: list[str]) -> str:
    """Join wrapped lines inside a paragraph, fixing soft end-of-line hyphens."""
    out = ""
    for ln in lines:
        ln = " ".join(ln.split())
        if not ln:
            continue
        if not out:
            out = ln
        elif out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and ln[0].islower():
            out = out[:-1] + ln
        else:
            out = out + " " + ln
    return out


SUPERSCRIPT = str.maketrans("0123456789+-\u2212=()n", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b\u207b\u207c\u207d\u207e\u207f")
SUBSCRIPT = str.maketrans("0123456789+-\u2212=()", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089\u208a\u208b\u208b\u208c\u208d\u208e")
SCRIPT_SIZE = 7.5  # note text is 8.9 pt; exponents and subscripts are 7.1 pt or less


def _script_text(text: str, raised: bool) -> str:
    """Plain-text form of an exponent or subscript: 10\u00b9\u2075, N_fleet, 2^(k-1)."""
    text = text.strip()
    if raised and text in ("\u25e6", "\u2218"):
        return "\u00b0"
    if raised and text in ("\u2032", "*", "\u2217"):
        return "*" if text == "\u2217" else text
    table = SUPERSCRIPT if raised else SUBSCRIPT
    if all(ord(c) in table for c in text):
        return text.translate(table)
    mark = "^" if raised else "_"
    return mark + (text if text.isalnum() else f"({text})")


def _line_text(spans: list[dict]) -> str:
    """Text of one PDF line, with exponents and subscripts marked.

    A PDF stores 10 with a raised 15 as two spans, which read as "1015". A small
    span is an exponent if it sits above the baseline of the text before it."""
    base = next((sp["origin"][1] for sp in spans if sp["size"] >= SCRIPT_SIZE), None)
    if base is None:
        return "".join(sp["text"] for sp in spans)
    text, script, raised, end = "", "", False, 0.0
    for sp in spans:
        small = sp["size"] < SCRIPT_SIZE and bool(sp["text"].strip())
        up = sp["origin"][1] < base
        if script and (not small or up != raised):
            text = text.rstrip() + _script_text(script, raised)
            # The word space after a script is often only a gap in the PDF.
            if not small and (script.endswith(" ") or (
                    sp["text"][:1].isalpha() and sp["bbox"][0] - end > 1.3)):
                text += " "
            script = ""
        if small:
            raised = up
            script += sp["text"]
        else:
            text += sp["text"]
            if sp["size"] >= SCRIPT_SIZE:
                base = sp["origin"][1]
        end = sp["bbox"][2]
    if script:
        text = text.rstrip() + _script_text(script, raised)
    return text


def _extract_portrait_note(page) -> str:
    """Extract cleanly formatted multi-paragraph text from the bottom notes panel
    of a Portrait US Letter (top-slide / bottom-notes) page via PyMuPDF."""
    import pymupdf as fitz

    h = page.rect.height
    w = page.rect.width
    # Slide occupies top half (y ~ 0.04h .. 0.43h); notes occupy y ~ 0.44h .. 0.85h;
    # quiet page footer sits below 0.82h with "Study & Presenter Notes".
    clip = fitz.Rect(0, h * 0.44, w, h * 0.88)
    raw_lines = []
    for blk in page.get_text("dict", clip=clip).get("blocks", []):
        for ln in blk.get("lines", []):
            txt = _line_text(ln.get("spans", [])).strip()
            if not txt:
                continue
            if "Study & Presenter Notes" in txt or "Machine Learning Systems" in txt:
                continue
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            raw_lines.append((y0, ln["bbox"][0], txt))
    if not raw_lines:
        return ""
    raw_lines.sort(key=lambda t: t[0])
    # Compute typical single-line baseline step for paragraph-break detection
    gaps = [raw_lines[i][0] - raw_lines[i - 1][0] for i in range(1, len(raw_lines))]
    normal_gaps = sorted(g for g in gaps if 6.0 <= g <= 22.0)
    line_step = normal_gaps[len(normal_gaps) // 2] if normal_gaps else 13.5

    # A centered formula stands on a line of its own; pieces of one row stay together.
    left = min(x0 for _, x0, _ in raw_lines)

    paras = []
    cur = [raw_lines[0][2]]
    for i in range(1, len(raw_lines)):
        gap = raw_lines[i][0] - raw_lines[i - 1][0]
        txt = raw_lines[i][2]
        prev_txt = raw_lines[i - 1][2]
        new_para = (
            gap > line_step * 1.32
            or (gap > 4 and raw_lines[i][1] > left + 30)
            or bool(CUE_START_RE.match(txt))
            or bool(NOTE_START.match(prev_txt))
        )
        if new_para:
            paras.append(_rejoin_lines(cur))
            cur = [txt]
        else:
            cur.append(txt)
    if cur:
        paras.append(_rejoin_lines(cur))
    return "\n\n".join(p for p in paras if p)


def _deck_frame_numbers(pdf_path: str, total_frames: int) -> list[int]:
    """Map each 1-indexed page of the presenting PDF to its logical Beamer frame
    number (1..total_frames) using the footer's 'k / M' indicator."""
    import pymupdf as fitz

    mapping = []
    with fitz.open(pdf_path) as doc:
        prev = 1
        for idx, page in enumerate(doc):
            if idx == 0:
                mapping.append(1)
                prev = 1
                continue
            h, w = page.rect.height, page.rect.width
            foot = page.get_text("text", clip=fitz.Rect(w * 0.65, h * 0.95, w, h))
            # The slide number is the last "k / M" on the footer line; slide
            # content above it can hold fractions such as "129 / 128".
            found = list(FRAME_NUM_RE.finditer(foot))
            m = found[-1] if found else None
            if m:
                k = int(m.group(1))
                if int(m.group(2)) != total_frames:
                    # A short or stale notes PDF would give slides the wrong notes.
                    sys.exit(f"ERROR: {pdf_path} has {m.group(2)} slides but its "
                             f"notes PDF has {total_frames} pages. Rebuild both.")
                if 1 <= k <= total_frames:
                    mapping.append(k)
                    prev = k
                    continue
            # Fallback if a frame omits the footer (e.g., plain divider)
            nxt = min(total_frames, prev + 1)
            mapping.append(nxt)
            prev = nxt
    return mapping


def check_same_deck(pdf_path: str, notes_pdf: str, frames: list[int]) -> None:
    """Stop if the notes PDF was built from another deck or an older version.

    Each notes page repeats its slide at the top, so the words on a slide's
    last build step should nearly all appear there."""
    import pymupdf as fitz

    def words(page, clip=None) -> set:
        return set(re.findall(r"[A-Za-z]{3,}", page.get_text("text", clip=clip)))

    last_page = {k: i for i, k in enumerate(frames)}
    bad = []
    with fitz.open(pdf_path) as deck, fitz.open(notes_pdf) as notes:
        for k, i in last_page.items():
            page = notes[k - 1]
            slide = words(deck[i])
            top = words(page, fitz.Rect(0, 0, page.rect.width, page.rect.height * 0.44))
            if slide and len(slide & top) < 0.5 * len(slide):
                bad.append(k)
    if bad:
        sys.exit(f"ERROR: {notes_pdf} does not match {pdf_path} on slides "
                 f"{bad[:10]}. Rebuild both.")


def read_notes(pdf_path: str, pages: int) -> list:
    """Speaker notes per slide page from <deck>-notes.pdf, or [] if absent.

    Supports both:
    - Portrait US Letter handout notes (1 page per logical frame, slide on top,
      notes on bottom): preserves paragraph breaks and maps each presenting
      overlay page to its logical frame's note (marking build steps).
    - Legacy two-screen landscape notes (1 page per presenting page): reads the
      right half while preserving paragraph breaks.
    """
    notes_pdf = str(Path(pdf_path).with_name(Path(pdf_path).stem + "-notes.pdf"))
    if not os.path.isfile(notes_pdf):
        return []
    n_notes = page_count(notes_pdf)
    if n_notes == 0:
        return []

    # Try PyMuPDF first (handles both Portrait printable notes and clean paragraphs)
    try:
        import pymupdf as fitz

        with fitz.open(notes_pdf) as ndoc:
            r0 = ndoc[0].rect
            is_portrait = r0.height > r0.width
            if is_portrait:
                frame_notes = [_extract_portrait_note(p) for p in ndoc]
                # Map each presenting overlay page to its logical frame
                fnums = _deck_frame_numbers(pdf_path, n_notes)
                check_same_deck(pdf_path, notes_pdf, fnums)
                # Count overlays per frame so multi-step builds show "(Step j of s)"
                counts = {}
                for k in fnums:
                    counts[k] = counts.get(k, 0) + 1
                seen = {}
                out = []
                for k in fnums:
                    seen[k] = seen.get(k, 0) + 1
                    txt = frame_notes[k - 1] if 1 <= k <= len(frame_notes) else ""
                    if txt and counts[k] > 1:
                        lines = txt.split("\n\n")
                        lines[0] = f"{lines[0]}  (Step {seen[k]} of {counts[k]})"
                        txt = "\n\n".join(lines)
                    out.append(txt)
                return out
    except ImportError:
        # 2026-12-23: releases through slides-v0.1.2 shipped PowerPoint files
        # without notes because this case was skipped silently.
        if n_notes != pages:
            sys.exit(f"ERROR: {notes_pdf} needs PyMuPDF to copy the speaker "
                     "notes. Install: pip install pymupdf")

    # Legacy fallback: two-screen landscape notes PDF with matching page count
    if n_notes != pages:
        return []
    box = subprocess.run(["pdfinfo", "-box", notes_pdf], capture_output=True,
                         text=True).stdout
    m = re.search(r"MediaBox:\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", box)
    w, h = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    crop = ["-x", str(int(w / 2)), "-y", "0", "-W", str(int(w / 2) + 1),
            "-H", str(int(h) + 1)] if w else []
    notes = []
    for p in range(1, pages + 1):
        text = subprocess.run(
            ["pdftotext", *crop, "-f", str(p), "-l", str(p), notes_pdf, "-"],
            capture_output=True, text=True,
        ).stdout
        m = NOTE_START.search(text)
        body = text[m.start():] if m else ""
        # Preserve blank-line paragraph breaks instead of flattening everything
        paras = [_rejoin_lines(blk.splitlines()) for blk in re.split(r"\n\s*\n", body)]
        notes.append("\n\n".join(p for p in paras if p))
    return notes


PICTURE_ALT = re.compile(rb"/Span\s*<<\s*/Alt\s*<([0-9A-Fa-f]+)>\s*>>\s*BDC")


def read_descriptions(pdf_path: str) -> list[str]:
    """Alternative text for each page: its words, then its picture descriptions."""
    try:
        import pymupdf as fitz
    except ImportError:
        return []
    out = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            # Leave out the navigation bar at the top and the footer.
            w, h = page.rect.width, page.rect.height
            text = page.get_text("text", clip=fitz.Rect(0, h * 0.06, w, h * 0.95), sort=True)
            pictures = []
            for code in PICTURE_ALT.findall(page.read_contents()):
                alt = bytes.fromhex(code.decode()).decode("utf-16")
                if alt not in pictures:
                    pictures.append(alt)
            words = " ".join(text.split())
            if pictures:
                words = f"{words} Pictures: {' '.join(pictures)}".strip()
            # Control characters are not allowed in the file's XML.
            out.append(re.sub(r"[\x00-\x1f\ufffe\uffff]", " ", words))
    return out


# The theme's default presenter (beamerthememlsys.sty, \mlsyspresenter). A deck
# rebuilt with a real name has no placeholder, and its title slide stays a picture.
PRESENTER_PLACEHOLDER = "Your Name"


def presenter_field(pdf_path: str):
    """Find the placeholder presenter line on the title slide.

    Returns its box in PDF points, the page size, and its runs of text as
    (text, size in points, bold, RGB), or None when the deck names a presenter
    or has no title slide."""
    import pymupdf as fitz

    with fitz.open(pdf_path) as doc:
        page = doc[0]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [sp for sp in line["spans"] if sp["text"].strip()]
                if not spans or not spans[0]["text"].strip().startswith(PRESENTER_PLACEHOLDER):
                    continue
                runs = []
                for sp in line["spans"]:
                    c = sp["color"]
                    runs.append((sp["text"], sp["size"], bool(sp["flags"] & 16) or "Bold" in sp["font"],
                                 ((c >> 16) & 255, (c >> 8) & 255, c & 255)))
                x0 = min(sp["bbox"][0] for sp in spans); y0 = min(sp["bbox"][1] for sp in spans)
                x1 = max(sp["bbox"][2] for sp in spans); y1 = max(sp["bbox"][3] for sp in spans)
                return {"box": (x0, y0, x1, y1), "baseline": spans[0]["origin"][1],
                        "page": (page.rect.width, page.rect.height), "runs": runs}
    return None


def blank_presenter_line(img_path: str, field: dict) -> None:
    """Paint the presenter line out of the title slide's picture, in the
    background color beside it, so the text box does not sit on a copy of itself."""
    from PIL import Image, ImageDraw

    img = Image.open(img_path).convert("RGB")
    sx = img.width / field["page"][0]; sy = img.height / field["page"][1]
    x0, y0, x1, y1 = field["box"]
    pad = 0.12 * (y1 - y0)
    box = (int((x0 - pad) * sx), int((y0 - pad) * sy), int((x1 + pad) * sx) + 1, int((y1 + pad) * sy) + 1)
    background = img.getpixel((max(0, box[0] - 3), (box[1] + box[3]) // 2))
    ImageDraw.Draw(img).rectangle(box, fill=background)
    img.save(img_path)


def add_presenter_box(slide, prs, field: dict) -> None:
    """Place the presenter line as a text box where it was in the picture."""
    from pptx.util import Emu, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE

    scale = prs.slide_width / field["page"][0]      # EMU per PDF point
    x0, y0, x1, y1 = field["box"]
    # Wider than the placeholder, so a longer name and university fit on the line.
    width = max(x1 - x0, 0.56 * field["page"][0] - x0)
    # A text box sets its first line one ascent below its top edge, so put the
    # top edge one ascent (Arial: 0.905 em) above the baseline the PDF used.
    tallest = max(size for _, size, _, _ in field["runs"])
    top = field["baseline"] - 0.905 * tallest
    box = slide.shapes.add_textbox(Emu(int(x0 * scale)), Emu(int(top * scale)),
                                   Emu(int(width * scale)), Emu(int(1.2 * tallest * scale)))
    box.name = "Presenter"
    frame = box.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.TOP
    para = frame.paragraphs[0]
    points = scale / 12700                           # slide points per PDF point
    for text, size, bold, rgb in field["runs"]:
        run = para.add_run()
        # The theme sets the separator off with en spaces, which the PDF stores
        # as plain gaps.
        run.text = "\u2002" if text.isspace() else text
        run.font.name = "Arial"
        run.font.size = Pt(round(size * points, 1))
        run.font.bold = bold
        run.font.color.rgb = RGBColor(*rgb)


def convert_pdf_to_pptx(pdf_path: str, pptx_path: str, dpi: int = 300) -> dict:
    """Convert a single PDF to PPTX. Returns stats dict."""
    from pptx import Presentation
    from pptx.util import Inches, Emu

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), pdf_path, os.path.join(tmp, "slide")],
            check=True,
            capture_output=True,
        )
        images = sorted(glob.glob(os.path.join(tmp, "slide-*.png")))
        if not images:
            return {"ok": False, "error": "pdftoppm produced no images"}

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        copy_properties(pdf_path, prs)

        notes = read_notes(pdf_path, len(images))
        described = read_descriptions(pdf_path)
        presenter = presenter_field(pdf_path)
        if presenter:
            blank_presenter_line(images[0], presenter)
        for k, img_path in enumerate(images):
            slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
            picture = slide.shapes.add_picture(
                img_path, Emu(0), Emu(0), prs.slide_width, prs.slide_height
            )
            if k == 0 and presenter:
                add_presenter_box(slide, prs, presenter)
            if described and described[k]:
                picture._element.nvPicPr.cNvPr.set("descr", described[k])
            if notes and notes[k]:
                slide.notes_slide.notes_text_frame.text = notes[k]

        os.makedirs(os.path.dirname(pptx_path) or ".", exist_ok=True)
        prs.save(pptx_path)

        size_mb = os.path.getsize(pptx_path) / (1024 * 1024)
        return {"ok": True, "slides": len(images), "size_mb": size_mb,
                "notes": sum(1 for n in notes if n), "presenter": bool(presenter)}


def main():
    parser = argparse.ArgumentParser(
        description="Convert PDF slide decks to PowerPoint (image-based)"
    )
    parser.add_argument("pdfs", nargs="+", help="PDF file(s) to convert")
    parser.add_argument("-o", "--output", help="Output path (single file only)")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI (default: 300)")
    parser.add_argument("--output-dir", help="Output directory (batch mode)")
    args = parser.parse_args()

    check_dependencies()

    if args.output and len(args.pdfs) > 1:
        print("ERROR: -o/--output only works with a single input file", file=sys.stderr)
        sys.exit(1)

    total = 0
    failed = 0

    for pdf in args.pdfs:
        if not os.path.isfile(pdf):
            print(f"  SKIP {pdf} (not found)")
            continue
        if Path(pdf).stem.endswith(("-handout", "-notes")):
            continue

        if args.output:
            pptx = args.output
        elif args.output_dir:
            pptx = os.path.join(args.output_dir, Path(pdf).stem + ".pptx")
        else:
            pptx = str(Path(pdf).with_suffix(".pptx"))

        print(f"  Converting {pdf}...")
        result = convert_pdf_to_pptx(pdf, pptx, dpi=args.dpi)

        if result["ok"]:
            print(f"    -> {pptx} ({result['slides']} slides, "
                  f"{result['notes']} with notes, {result['size_mb']:.1f} MB)")
            if not os.path.isfile(str(Path(pdf).with_name(Path(pdf).stem + "-notes.pdf"))):
                print(f"    NOTE: no {Path(pdf).stem}-notes.pdf beside the deck, so the "
                      "PowerPoint file has no speaker notes (build it with `make notes`)")
            total += 1
        else:
            print(f"    FAILED: {result['error']}")
            failed += 1

    print(f"\nDone: {total} converted, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
