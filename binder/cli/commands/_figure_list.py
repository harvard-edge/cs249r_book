"""``binder info figures``: the figures of a chapter or volume, with their captions and numbers."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.commands._chapter_files import (
    chapter_name,
    collect_qmd_files,
    read_text,
)
from binder.cli.core.cli_args import (
    selected_volume,
)
from binder.cli.core.discovery import display_path

console = Console()

# Figure extraction patterns — greedy .* anchored to end-of-line so interior
# braces from LaTeX (e.g. $W_{hh}$, \mathcal{F}) don't truncate the match.
_DIV_FIG = re.compile(r"^:{3,}\s*\{(.*#fig-.*)\}\s*$", re.MULTILINE)
_IMG_FIG = re.compile(
    r"!\[((?:[^\[\]]|\[[^\]]*\])*)\]"
    r"\([^)]+\)"
    r"\{(.*#fig-[^\n]*)\}\s*$",
    re.MULTILINE,
)
_ATTR_CAP = re.compile(r'fig-cap\s*=\s*"([^"]*)"')
_ATTR_ALT = re.compile(r'fig-alt\s*=\s*"([^"]*)"')
# Code-block figure pattern: ```{python} with #| cell options
_CODE_BLOCK_FIG = re.compile(
    r"```\{(?:python|r|julia|ojs)\}[^\n]*\n"
    r"((?:#\|[^\n]*\n)+)",
    re.MULTILINE,
)
# LaTeX manifest
_MANIFEST_HEADER = "LATEX FIGURE MANIFEST"
_LATEX_FIG_PAT = re.compile(r"Figure\s+([A-Z\d]+\.\d+)\s*\|\s*Page\s*(\d+)")


class FigureList:
    """Finds the figures of the chapters under a path, and prints or writes them."""

    def __init__(self, config_manager):
        """Read the volume configurations through *config_manager*."""
        self.config_manager = config_manager

    def run(self, root: Path, ns: argparse.Namespace) -> bool:
        """Extract figures from chapter files and print or write the figure list.

        With ``--with-pdf`` chapters are taken in PDF config order (falling back
        to a directory scan) and figures are paired by sequential position with
        entries from the LaTeX manifest; a count mismatch only prints a warning,
        and unmatched figures get ``"?"``. Output goes to ``--output`` when given,
        otherwise to a Rich table (text format) or stdout. Returns False only
        when no ``.qmd`` files are found.
        """
        with_pdf = getattr(ns, "with_pdf", False)
        book_dir = getattr(self.config_manager, "book_dir", None)
        try:
            selected_vol = selected_volume(ns, book_dir=book_dir)
        except ValueError as exc:
            if with_pdf:
                console.print(f"[red]--with-pdf requires a single volume ({exc})[/red]")
                return False
            selected_vol = None

        # Determine chapter file list
        if with_pdf:
            # Use config-ordered list so sequential merge with LaTeX works
            chapter_files = self._config_ordered_chapters(selected_vol)
            if not chapter_files:
                console.print(
                    "[yellow]Could not read chapter order from config. Falling back to directory scan.[/yellow]"
                )
                chapter_files = self._chapter_files_from_root(root)
        else:
            chapter_files = self._chapter_files_from_root(root)

        if not chapter_files:
            console.print("[yellow]No QMD files found.[/yellow]")
            return False

        # Extract QMD figures
        all_figures: List[Dict] = []
        for path in chapter_files:
            chapter = chapter_name(path)
            figs = self._extract_figures(path)
            for i, fig in enumerate(figs, 1):
                fig["chapter"] = chapter
                fig["file"] = display_path(path, self.config_manager.book_dir)
                fig["seq"] = i  # per-chapter sequential number
            all_figures.extend(figs)

        if not all_figures:
            console.print("[yellow]No figures found.[/yellow]")
            return True

        # Merge with LaTeX manifest if requested
        if with_pdf:
            manifest_path = self._find_latex_manifest(ns.manifest, selected_vol)
            if manifest_path:
                latex_figs = self._parse_latex_manifest(manifest_path)
                console.print(
                    f"[dim]LaTeX manifest: {manifest_path.name} ({len(latex_figs)} figures)[/dim]"
                )
                if len(latex_figs) != len(all_figures):
                    console.print(
                        f"[yellow]Warning: LaTeX ({len(latex_figs)}) and QMD "
                        f"({len(all_figures)}) figure counts differ. "
                        f"Manifest may be stale — rebuild PDF to fix.[/yellow]"
                    )
                # Merge by sequential position
                for i, fig in enumerate(all_figures):
                    if i < len(latex_figs):
                        fig["fig_number"] = latex_figs[i]["number"]
                        fig["page"] = latex_figs[i]["page"]
                    else:
                        fig["fig_number"] = "?"
                        fig["page"] = "?"
            else:
                console.print(
                    "[yellow]No LaTeX manifest found. Build PDF first, "
                    "or pass --manifest PATH.[/yellow]"
                )
                for fig in all_figures:
                    fig["fig_number"] = "?"
                    fig["page"] = "?"
        else:
            # No PDF data — assign per-chapter sequential numbers
            for fig in all_figures:
                fig["fig_number"] = ""
                fig["page"] = ""

        output = self._format_figures(all_figures, ns.format, with_pdf)

        if ns.output:
            Path(ns.output).write_text(output, encoding="utf-8")
            console.print(f"[green]Wrote {len(all_figures)} figures to {ns.output}[/green]")
        else:
            if ns.format == "text":
                self._print_figures_rich(all_figures, with_pdf)
            else:
                print(output)

        return True

    def _chapter_files_from_root(self, root: Path | List[Path]) -> List[Path]:
        """Get chapter QMD files from one or more directories, filtering out parts/."""
        files = collect_qmd_files(root)
        return [f for f in files if "/parts/" not in str(f)]

    def _pdf_config_paths(self, vol: Optional[str] = None) -> List[Path]:
        """Return candidate PDF config YAML paths in priority order."""
        quarto_dir = self.config_manager.book_dir
        vol_str = vol or "vol1"
        return [
            quarto_dir / "_quarto.yml",
            quarto_dir / f"config/_quarto-pdf-{vol_str}.yml",
            quarto_dir / f"config/_quarto-pdf-{vol_str}-copyedit.yml",
        ]

    def _read_pdf_config(
        self, vol: Optional[str] = None
    ) -> Tuple[Optional[Path], Optional[dict], str]:
        """Read the first valid PDF config for *vol*.

        Returns (config_path, parsed_yaml, raw_text).  Any element may
        be ``None`` / empty if no config was found.
        """
        import yaml

        for config_path in self._pdf_config_paths(vol):
            if not config_path.exists():
                continue
            resolved = config_path
            try:
                raw = resolved.read_text(encoding="utf-8")
                parsed = yaml.safe_load(raw)
            except (OSError, yaml.YAMLError) as exc:
                print(f"binder info: skipped unparsable config {resolved}: {exc}", file=sys.stderr)
                continue
            if parsed and "book" in parsed:
                return resolved, parsed, raw
        return None, None, ""

    def _output_dirs_from_configs(self, vol: Optional[str] = None) -> List[Path]:
        """Return all ``output-dir`` values declared in the PDF configs for *vol*.

        This is the authoritative way to locate build artifacts — the
        YAML configs define exactly where Quarto writes its output.
        """
        import yaml

        quarto_dir = self.config_manager.book_dir
        dirs: List[Path] = []

        for config_path in self._pdf_config_paths(vol):
            if not config_path.exists():
                continue
            resolved = config_path
            try:
                parsed = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                print(f"binder info: skipped unparsable config {resolved}: {exc}", file=sys.stderr)
                continue
            if not parsed:
                continue
            output_dir = (parsed.get("project") or {}).get("output-dir")
            if output_dir:
                full = quarto_dir / output_dir
                if full not in dirs:
                    dirs.append(full)

        return dirs

    def _config_ordered_chapters(self, vol: Optional[str] = None) -> List[Path]:
        """Read chapter order from Quarto YAML config (same order as PDF build).

        This is critical for --with-pdf because the LaTeX manifest is
        sequential — Figure N in the manifest corresponds to the Nth
        figure extracted from the QMD files in config order.
        """
        quarto_dir = self.config_manager.book_dir
        vol_str = vol or "vol1"

        _, _, raw = self._read_pdf_config(vol)
        if not raw:
            return []

        qmd_files: List[Path] = []

        # Read both commented and uncommented chapter entries (full intended order)
        # Pattern: lines like "    - vol1/chapter/chapter.qmd"
        # or "    # - vol1/chapter/chapter.qmd"
        comment_pat = re.compile(
            rf"^\s*#?\s*-\s*({vol_str}/[^\s#]+\.qmd)\s*$",
            re.MULTILINE,
        )
        for m in comment_pat.finditer(raw):
            rel = m.group(1)
            # Skip parts, frontmatter, shelved
            if "/parts/" in rel or "/frontmatter/" in rel or "_shelved" in rel:
                continue
            full = quarto_dir / rel
            if full.exists():
                qmd_files.append(full)

        return qmd_files

    @staticmethod
    def _is_latex_manifest(path: Path) -> bool:
        """Return True if the manifest header appears in the file's first 200 chars."""
        try:
            return _MANIFEST_HEADER in path.read_text(encoding="utf-8")[:200]
        except (OSError, UnicodeDecodeError):
            return False  # an unreadable file is not a manifest candidate

    def _find_latex_manifest(
        self, explicit_path: Optional[str], vol: Optional[str]
    ) -> Optional[Path]:
        """Locate the LaTeX figure manifest (*_figures.txt).

        Search order:
          1. Explicit --manifest path
          2. ``output-dir`` directories declared in the PDF YAML configs
          3. Quarto root directory (fresh from LaTeX, not yet moved)
        """
        if explicit_path:
            p = Path(explicit_path)
            if not p.is_absolute():
                p = Path.cwd() / p
            return p if p.exists() else None

        quarto_dir = self.config_manager.book_dir
        candidates: List[Path] = []

        # Search the output directories declared in the YAML configs
        for output_dir in self._output_dirs_from_configs(vol):
            if output_dir.exists():
                for f in output_dir.glob("*_figures.txt"):
                    if self._is_latex_manifest(f):
                        candidates.append(f)

        # Fallback: quarto root (LaTeX writes here during compilation,
        # before the post-render script moves it into the build dir)
        for f in quarto_dir.glob("*_figures.txt"):
            if self._is_latex_manifest(f):
                candidates.append(f)

        if not candidates:
            return None

        # Most recently modified wins
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    @staticmethod
    def _parse_latex_manifest(path: Path) -> List[Dict]:
        """Parse a LaTeX figure manifest into [{number, page}, ...]."""
        figures: List[Dict] = []
        content = read_text(path)
        if content is None:
            return figures
        for m in _LATEX_FIG_PAT.finditer(content):
            figures.append({"number": m.group(1), "page": m.group(2)})
        return figures

    def _extract_figures(self, path: Path) -> List[Dict]:
        """Extract all figures from a QMD file, deduplicating by label."""
        content = read_text(path)
        if content is None:
            return []

        raw: List[Dict] = []

        # 1. Fenced divs: ::: {#fig-id fig-cap="..." fig-alt="..."}
        for m in _DIV_FIG.finditer(content):
            attrs = m.group(1)
            label_m = re.search(r"#(fig-[\w-]+)", attrs)
            if not label_m:
                continue
            fig_id = label_m.group(1)
            cap_m = _ATTR_CAP.search(attrs)
            alt_m = _ATTR_ALT.search(attrs)
            caption = self._unescape(cap_m.group(1)) if cap_m else ""
            alt_text = self._unescape(alt_m.group(1)) if alt_m else ""
            raw.append(
                {
                    "id": fig_id,
                    "label": self._extract_title(caption),
                    "caption": caption,
                    "alt_text": alt_text,
                    "source": "div",
                    "pos": m.start(),
                }
            )

        # 2. Markdown images: ![cap](path){#fig-id fig-alt="..."}
        for m in _IMG_FIG.finditer(content):
            attrs = m.group(2)
            label_m = re.search(r"#(fig-[\w-]+)", attrs)
            if not label_m:
                continue
            fig_id = label_m.group(1)
            caption = m.group(1).strip()
            cap_m = _ATTR_CAP.search(attrs)
            alt_m = _ATTR_ALT.search(attrs)
            if cap_m:
                caption = self._unescape(cap_m.group(1))
            alt_text = self._unescape(alt_m.group(1)) if alt_m else ""
            raw.append(
                {
                    "id": fig_id,
                    "label": self._extract_title(caption),
                    "caption": caption,
                    "alt_text": alt_text,
                    "source": "image",
                    "pos": m.start(),
                }
            )

        # 3. Code-cell figures: ```{python} with #| label: fig-...
        for m in _CODE_BLOCK_FIG.finditer(content):
            cell_opts_text = m.group(1)
            lbl_m = re.search(r"#\|\s*label:\s*(fig-[\w-]+)", cell_opts_text)
            if not lbl_m:
                continue
            fig_id = lbl_m.group(1)
            cap_m = re.search(r'#\|\s*fig-cap:\s*"([^"]*)"', cell_opts_text)
            alt_m = re.search(r'#\|\s*fig-alt:\s*"([^"]*)"', cell_opts_text)
            caption = cap_m.group(1) if cap_m else ""
            alt_text = alt_m.group(1) if alt_m else ""
            raw.append(
                {
                    "id": fig_id,
                    "label": self._extract_title(caption),
                    "caption": caption,
                    "alt_text": alt_text,
                    "source": "code-cell",
                    "pos": m.start(),
                }
            )

        # Sort by position in file, then deduplicate by label
        raw.sort(key=lambda x: x["pos"])
        seen: Dict[str, Dict] = {}
        for fig in raw:
            fid = fig["id"]
            if fid in seen:
                # Keep whichever has a richer caption
                if not seen[fid]["caption"] and fig["caption"]:
                    seen[fid] = fig
            else:
                seen[fid] = fig

        return [
            {k: v for k, v in fig.items() if k != "pos"}
            for fig in sorted(seen.values(), key=lambda x: x["pos"])
        ]

    @staticmethod
    def _unescape(s: str) -> str:
        """Turn backslash-escaped double and single quotes into plain quotes."""
        return s.replace('\\"', '"').replace("\\'", "'")

    @staticmethod
    def _strip_quotes(s: str) -> str:
        """Strip whitespace and one pair of matching surrounding quotes."""
        s = s.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1]
        return s

    @staticmethod
    def _extract_title(caption: str) -> str:
        """Extract the bold title from a caption."""
        if not caption:
            return ""
        m = re.match(r"\*\*([^*]+)\*\*", caption)
        if m:
            return m.group(1).rstrip(":.").strip()
        colon = caption.find(":")
        period = caption.find(".")
        if colon > 0 and (period < 0 or colon < period):
            return caption[:colon].strip()
        if period > 0:
            return caption[:period].strip()
        return caption[:60].strip()

    def _fig_display_number(self, fig: Dict, with_pdf: bool) -> str:
        """Return the display number for a figure."""
        if with_pdf and fig.get("fig_number"):
            return fig["fig_number"]
        return str(fig.get("seq", ""))

    def _format_figures(self, figures: List[Dict], fmt: str, with_pdf: bool = False) -> str:
        """Render the figure list as ``csv``, ``markdown``, or plain text.

        CSV quotes text fields and doubles embedded quotes. Markdown and text
        group figures under chapter headings and end with caption and alt-text
        coverage totals. PDF figure and page numbers are shown when ``with_pdf``.
        """
        if fmt == "csv":
            header = "chapter,fig_number,page,label,id,caption,alt_text,source,file"
            lines = [header]
            for f in figures:
                cap = f["caption"].replace('"', '""')
                alt = f["alt_text"].replace('"', '""')
                lbl = f["label"].replace('"', '""')
                fig_num = f.get("fig_number", "")
                page = f.get("page", "")
                lines.append(
                    f'"{f["chapter"]}",{fig_num},{page},"{lbl}",{f["id"]},"{cap}","{alt}",{f["source"]},{f["file"]}'
                )
            return "\n".join(lines) + "\n"

        if fmt == "markdown":
            title = "# Figure List"
            if with_pdf:
                title += " (with PDF numbers)"
            lines = [f"{title}\n"]
            current_chapter = ""
            for f in figures:
                if f["chapter"] != current_chapter:
                    current_chapter = f["chapter"]
                    lines.append(f"\n## {current_chapter}\n")
                num = self._fig_display_number(f, with_pdf)
                page = f.get("page", "")
                header = f"**Figure {num}**"
                if with_pdf and page:
                    header += f" (Page {page})"
                header += f" (`{f['id']}`)"
                lines.append(header)
                if f["label"]:
                    lines.append(f"  **Title**: {f['label']}")
                if f["caption"]:
                    lines.append(f"  **Caption**: {f['caption']}")
                if f["alt_text"]:
                    lines.append(f"  **Alt-text**: {f['alt_text']}")
                lines.append(f"  *Source*: {f['source']} | *File*: {f['file']}")
                lines.append("")
            # Summary
            total = len(figures)
            with_cap = sum(1 for f in figures if f["caption"])
            with_alt = sum(1 for f in figures if f["alt_text"])
            lines.append(
                f"---\n**Total**: {total} figures | Captions: {with_cap}/{total} | Alt-text: {with_alt}/{total}"
            )
            return "\n".join(lines)

        # Plain text
        lines = []
        current_chapter = ""
        for f in figures:
            if f["chapter"] != current_chapter:
                current_chapter = f["chapter"]
                lines.append(f"\n{'=' * 70}")
                lines.append(f"  {current_chapter}")
                lines.append(f"{'=' * 70}")
            num = self._fig_display_number(f, with_pdf)
            page = f.get("page", "")
            if with_pdf and page:
                lines.append(f"  Figure {num:>6s}  (Page {page:>4s})  {f['id']}")
            else:
                lines.append(f"  Fig {num:>3s}  {f['id']}")
            if f["label"]:
                lines.append(f"          Title: {f['label']}")
            has_cap = "YES" if f["caption"] else "MISSING"
            has_alt = "YES" if f["alt_text"] else "MISSING"
            lines.append(f"          Caption: {has_cap}  |  Alt-text: {has_alt}")
        lines.append("")
        total = len(figures)
        with_cap = sum(1 for f in figures if f["caption"])
        with_alt = sum(1 for f in figures if f["alt_text"])
        lines.append(
            f"Total: {total} figures  |  Captions: {with_cap}/{total}  |  Alt-text: {with_alt}/{total}"
        )
        return "\n".join(lines) + "\n"

    def _print_figures_rich(self, figures: List[Dict], with_pdf: bool = False) -> None:
        """Print the figure list as a Rich table with chapter separator rows.

        Marks caption and alt-text presence per figure, adds figure-number and
        page columns when ``with_pdf``, and prints coverage totals afterward.
        """
        table = Table(show_header=True, header_style="bold cyan", box=None)
        if with_pdf:
            table.add_column("Fig #", style="bold", width=8, justify="right")
            table.add_column("Page", style="dim", width=5, justify="right")
        else:
            table.add_column("#", style="dim", width=4, justify="right")
        table.add_column("Label", style="cyan", width=30, no_wrap=True)
        table.add_column("Title", style="white", width=30, no_wrap=True)
        table.add_column("Cap", width=4, justify="center")
        table.add_column("Alt", width=4, justify="center")
        table.add_column("Src", style="dim", width=6)

        current_chapter = ""
        for f in figures:
            if f["chapter"] != current_chapter:
                current_chapter = f["chapter"]
                name = (
                    current_chapter[:30]
                    if len(current_chapter) <= 30
                    else current_chapter[:28] + "…"
                )
                if with_pdf:
                    table.add_row("", "", f"[bold yellow]{name}[/bold yellow]", "", "", "", "")
                else:
                    table.add_row("", f"[bold yellow]{name}[/bold yellow]", "", "", "", "")

            title = f["label"][:28] + "…" if len(f["label"]) > 30 else f["label"]
            cap = "[green]✓[/green]" if f["caption"] else "[red]✗[/red]"
            alt = "[green]✓[/green]" if f["alt_text"] else "[red]✗[/red]"
            num = self._fig_display_number(f, with_pdf)

            if with_pdf:
                page = f.get("page", "")
                table.add_row(num, page, f["id"], title, cap, alt, f["source"])
            else:
                table.add_row(num, f["id"], title, cap, alt, f["source"])

        total = len(figures)
        with_cap = sum(1 for f in figures if f["caption"])
        with_alt = sum(1 for f in figures if f["alt_text"])

        panel_title = "Figure List"
        if with_pdf:
            panel_title += " (with PDF numbers)"
        console.print(Panel(table, title=panel_title, border_style="cyan"))
        console.print(
            f"[bold]Total[/bold]: {total} figures  |  "
            f"Captions: {with_cap}/{total}  |  "
            f"Alt-text: {with_alt}/{total}"
        )
