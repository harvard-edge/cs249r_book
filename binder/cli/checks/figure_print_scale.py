"""
Printed size of matplotlib body figures.

Every numbered body figure is scaled to the text block, so the size a reader
sees is the matplotlib font size times the print scale (text-block width over
the width of the tightly cropped image). The style module fixes the font sizes;
this check measures the other half, which no default can fix because each cell
picks its own ``figsize`` and labels outside the axes widen the crop.

Each chapter runs in its own subprocess: its ``{python}`` cells execute in
order (later cells read values from earlier LEGO cells), and every
``plt.show()`` inside a ``::: {#fig-...}`` div is measured instead of drawn.

Findings per figure:

* ``print-scale``: scale outside ``PRINT_SCALE_RANGE``. Below the floor the
  plot text prints visibly smaller than the surrounding figures; above it,
  larger than the body text.
* ``figure-font``: any text set below ``MIN_FONT_PT`` before scaling, i.e. a
  cell overriding the style's sizes with a smaller literal.
* ``raw-figure``: the cell creates a figure with ``plt.subplots``/``plt.figure``
  without calling ``setup_plot``/``set_book_style`` itself, so its look depends
  on whichever earlier cell last set the rcParams.
* ``figure-exec``: the cell raised, so nothing could be measured.

The worker half of this module (``__main__``) uses only the standard library
and matplotlib so it can run under any interpreter that builds the book.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Thresholds are not defined here: the worker reads PRINT_TEXT_WIDTH_IN,
# PRINT_SCALE_RANGE, and MIN_FONT_PT from mlsysim.viz.style, the same module
# that sets the figure fonts, and reports them with its measurements.
MEASURE_DPI = 100
_CACHE_VERSION = 1
_CACHE_FILENAME = "print_scale_v1.json"
_CACHE_MAX_ENTRIES = 2000

_CELL = re.compile(
    r"^::: *\{#(fig-[\w-]+)(?P<attrs>[^}]*)\}|^:::+\s*$|^```\{python\}\n(.*?)^```\s*$",
    re.S | re.M,
)
_RAW_FIGURE = re.compile(r"\bplt\.(subplots|figure)\(")
_STYLED = re.compile(r"\b(setup_plot|set_book_style|plot_\w+|bar_compare)\(")
_CSV_LITERAL_RE = re.compile(r"""["']([^"'\n]+\.csv)["']""")
_MLSYSIM_TRACKED_EXTS = frozenset({".py", ".yaml", ".yml", ".json", ".csv"})

_POOL_STATE: Dict = {}


def _cells(src: str):
    """Yield (fig_id or None, code) for each python cell, tagged with its enclosing figure div."""
    div_id = None
    for m in _CELL.finditer(src):
        if m.group(1):
            # Margin and reduced-width figures are not scaled to the text block.
            attrs = m.group("attrs") or ""
            div_id = None if ("column-margin" in attrs or "width=" in attrs) else m.group(1)
        elif m.group(3) is not None:
            yield div_id, m.group(3)
        else:
            div_id = None


def _line_of(src: str, fig_id: str) -> int:
    """1-based line number of a figure div's opening fence, or 0."""
    idx = src.find("{#" + fig_id)
    return src.count("\n", 0, idx) + 1 if idx >= 0 else 0


def _cache_disabled() -> bool:
    return os.environ.get("BINDER_NO_CACHE") == "1"


def _cache_path(repo_root: Path) -> Path:
    override = os.environ.get("BINDER_CACHE_DIR")
    base = Path(override) if override else (repo_root / ".cache" / "binder")
    return base / _CACHE_FILENAME


def _tree_stat_digest(root_dir: Path) -> str:
    """Fast deterministic digest of source/data files under *root_dir*."""
    h = hashlib.sha256()
    if not root_dir.is_dir():
        h.update(b"missing")
        return h.hexdigest()
    entries: List[Tuple[str, int, int]] = []
    root_str = str(root_dir)
    prefix_len = len(root_str) + 1
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fname in filenames:
            dot = fname.rfind(".")
            if dot <= 0 or fname[dot:].lower() not in _MLSYSIM_TRACKED_EXTS:
                continue
            full = os.path.join(dirpath, fname)
            try:
                st = os.stat(full)
            except OSError:
                continue
            entries.append((full[prefix_len:], st.st_size, st.st_mtime_ns))
    entries.sort()
    for rel, size, mtime_ns in entries:
        h.update(f"{rel}:{size}:{mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def _env_fingerprint(repo_root: Path) -> str:
    """Compute a single environment/style/mlsysim fingerprint per check_chapters() call."""
    h = hashlib.sha256()
    h.update(sys.version.encode("utf-8"))
    h.update(b"\x00")
    try:
        mpl_ver = importlib.metadata.version("matplotlib")
    except importlib.metadata.PackageNotFoundError:
        mpl_ver = "unknown"
    h.update(mpl_ver.encode("utf-8"))
    h.update(b"\x00")

    for p in (
        Path(__file__).resolve(),
        repo_root / "mlsysim" / "mlsysim" / "viz" / "style.py",
        repo_root / "binder" / "tools" / "figures" / "style.py",
    ):
        h.update(str(p.name).encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
        else:
            h.update(b"<missing>")
        h.update(b"\x00")

    h.update(_tree_stat_digest(repo_root / "mlsysim" / "mlsysim").encode("utf-8"))
    return h.hexdigest()


def _chapter_cache_key(
    qmd: Path,
    cells: List[Tuple[Optional[str], str]],
    env_fp: str,
    repo_root: Path,
) -> str:
    """Content-addressed cache key covering env, code cells, figure attrs, and chapter CSVs."""
    h = hashlib.sha256()
    h.update(env_fp.encode("utf-8"))
    h.update(b"\x00")
    try:
        rel = qmd.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel = str(qmd.resolve())
    h.update(rel.encode("utf-8"))
    h.update(b"\x00")

    csv_paths: set[Path] = set()
    data_dir = qmd.parent / "data"
    if data_dir.is_dir():
        for p in sorted(data_dir.glob("*.csv")):
            if p.is_file():
                csv_paths.add(p.resolve())

    books_dir = repo_root / "books"
    for div_id, code in cells:
        h.update((div_id or "").encode("utf-8"))
        h.update(b"\x01")
        h.update(code.encode("utf-8"))
        h.update(b"\x00")
        if ".csv" in code:
            for ref in _CSV_LITERAL_RE.findall(code):
                for base in (qmd.parent, books_dir, repo_root):
                    cand = base / ref
                    if cand.is_file():
                        csv_paths.add(cand.resolve())
                        break

    for csv_p in sorted(csv_paths):
        h.update(str(csv_p).encode("utf-8"))
        h.update(b"\x02")
        try:
            h.update(csv_p.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
        h.update(b"\x00")

    return h.hexdigest()


def _load_cache(path: Path) -> Dict[str, Dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("version") == _CACHE_VERSION:
            entries = payload.get("entries")
            if isinstance(entries, dict):
                return entries
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _save_cache_atomic(path: Path, new_entries: Dict[str, Dict]) -> None:
    if not new_entries:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        merged = _load_cache(path)
        merged.update(new_entries)
        if len(merged) > _CACHE_MAX_ENTRIES:
            keys = list(merged.keys())[-_CACHE_MAX_ENTRIES:]
            merged = {k: merged[k] for k in keys}
        payload = json.dumps({"version": _CACHE_VERSION, "entries": merged}, separators=(",", ":"))
        fd, tmp_name = tempfile.mkstemp(prefix=".print_scale_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError:
        pass


def _is_cacheable_report(rep: Dict) -> bool:
    if not isinstance(rep, dict) or rep.get("error"):
        return False
    if not isinstance(rep.get("limits"), dict):
        return False
    figures = rep.get("figures")
    if not isinstance(figures, list):
        return False
    return not any(isinstance(f, dict) and f.get("error") for f in figures)


def _execute_chapter_cells(qmd_path: str, plt_mod, style_mod, orig_show) -> Tuple[Dict, bool]:
    """Execute one chapter's python cells using an already-imported matplotlib/style."""
    src = Path(qmd_path).read_text(encoding="utf-8")
    figures: List[Dict] = []
    current: Dict = {"id": None, "raw": False}
    had_cell_error = False

    def _shown(t) -> bool:
        # alpha=0 spacer labels reserve layout room and never print.
        return t.get_visible() and t.get_alpha() != 0 and bool(t.get_text().strip())

    def _min_font(fig) -> float:
        sizes = []
        for ax in fig.axes:
            texts = list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]
            texts += ax.get_xticklabels() + ax.get_yticklabels()
            leg = ax.get_legend()
            if leg:
                texts += list(leg.get_texts())
            sizes += [t.get_fontsize() for t in texts if _shown(t)]
        sizes += [t.get_fontsize() for t in fig.texts if _shown(t)]
        return min(sizes) if sizes else 99.0

    def _show(*_a, **_k):
        fid = current["id"]
        if not fid or any(f["id"] == fid for f in figures):
            return
        fig = plt_mod.gcf()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=MEASURE_DPI, bbox_inches="tight")
        buf.seek(16)
        width_px = int.from_bytes(buf.read(4), "big")  # PNG IHDR width
        figures.append({
            "id": fid, "raw": current["raw"],
            "width_in": width_px / MEASURE_DPI,
            "figsize_w": float(fig.get_size_inches()[0]),
            "min_font": float(_min_font(fig)),
        })

    plt_mod.show = _show
    ns: Dict = {"__name__": "__main__"}
    try:
        with open(os.devnull, "w") as devnull:
            for fid, code in _cells(src):
                current["id"] = fid
                current["raw"] = bool(fid and _RAW_FIGURE.search(code) and not _STYLED.search(code))
                try:
                    old = sys.stdout
                    sys.stdout = devnull
                    try:
                        exec(compile(code, f"{qmd_path}:{fid}", "exec"), ns)  # noqa: S102
                    finally:
                        sys.stdout = old
                except Exception as e:  # noqa: BLE001
                    had_cell_error = True
                    if fid:
                        figures.append({"id": fid, "error": repr(e)[:160]})
                plt_mod.close("all")
    finally:
        plt_mod.show = orig_show
        plt_mod.close("all")

    limits = {
        "text_width_in": style_mod.PRINT_TEXT_WIDTH_IN,
        "scale_range": list(style_mod.PRINT_SCALE_RANGE),
        "min_font_pt": style_mod.MIN_FONT_PT,
    }
    return {"figures": figures, "limits": limits}, had_cell_error


def _init_pool_worker(repo_root_str: str) -> None:
    """Initialize a persistent worker once with Agg matplotlib and mlsysim.viz.style."""
    os.environ["MPLBACKEND"] = "Agg"
    mlsysim_path = os.path.join(repo_root_str, "mlsysim")
    fallback_mlsysim = str(Path(__file__).resolve().parents[3] / "mlsysim")
    for p in (fallback_mlsysim, repo_root_str, mlsysim_path):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    books_dir = os.path.join(repo_root_str, "books")
    work_dir = books_dir if os.path.isdir(books_dir) else repo_root_str
    os.chdir(work_dir)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlsysim.viz import style

    _POOL_STATE.clear()
    _POOL_STATE.update({
        "repo_root": repo_root_str,
        "work_dir": work_dir,
        "matplotlib": matplotlib,
        "plt": plt,
        "style": style,
        "orig_show": plt.show,
    })


def _measure_in_pool(qmd_path_str: str) -> Tuple[Dict, bool]:
    """Run one chapter inside an initialized persistent pool worker."""
    matplotlib = _POOL_STATE["matplotlib"]
    plt = _POOL_STATE["plt"]
    style = _POOL_STATE["style"]
    orig_show = _POOL_STATE["orig_show"]
    os.chdir(_POOL_STATE["work_dir"])
    plt.close("all")
    matplotlib.rcdefaults()
    try:
        return _execute_chapter_cells(qmd_path_str, plt, style, orig_show)
    finally:
        plt.close("all")
        matplotlib.rcdefaults()


def measure_chapter(qmd: Path, repo_root: Path, timeout: int = 900) -> Dict:
    """Run the worker on one chapter and return its JSON report."""
    books_dir = repo_root / "books"
    cwd = str(books_dir if books_dir.is_dir() else repo_root)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(qmd), str(repo_root)],
        cwd=cwd, capture_output=True, text=True, timeout=timeout,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return {"error": (proc.stderr or proc.stdout).strip()[-300:], "figures": []}


def _can_use_process_pool() -> bool:
    """Return True when multiprocessing spawn can safely resolve __main__."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(main_file and os.path.isfile(main_file))


def check_chapters(qmds: List[Path], repo_root: Path, workers: int = 4) -> List[Dict]:
    """Measure every chapter; returns flat finding dicts (file, line, code, message, severity)."""
    if not qmds:
        return []

    # Read each chapter once and immediately skip chapters with zero body #fig- cells.
    active: List[Tuple[Path, str, List[Tuple[Optional[str], str]]]] = []
    for qmd in qmds:
        src = qmd.read_text(encoding="utf-8")
        cells = list(_cells(src))
        if not any(fid is not None for fid, _ in cells):
            continue
        active.append((qmd, src, cells))

    if not active:
        return []

    use_cache = not _cache_disabled()
    cpath = _cache_path(repo_root)
    cached_entries = _load_cache(cpath) if use_cache else {}
    env_fp = _env_fingerprint(repo_root) if use_cache else ""

    reports_by_idx: Dict[int, Dict] = {}
    misses: List[Tuple[int, Path, Optional[str]]] = []
    for idx, (qmd, _src, cells) in enumerate(active):
        if use_cache:
            key = _chapter_cache_key(qmd, cells, env_fp, repo_root)
            hit = cached_entries.get(key)
            if isinstance(hit, dict) and _is_cacheable_report(hit):
                reports_by_idx[idx] = hit
                continue
            misses.append((idx, qmd, key))
        else:
            misses.append((idx, qmd, None))

    new_cache_entries: Dict[str, Dict] = {}
    if misses:
        pool_workers = min(len(misses), max(workers, min(os.cpu_count() or 4, 8)))
        # Ensure spawned child workers can import this module whether invoked as
        # `cli.checks.figure_print_scale` (via ./binder/binder) or
        # `binder.cli.checks.figure_print_scale` (via pytest).
        old_pythonpath = os.environ.get("PYTHONPATH")
        extra_paths = [
            str(repo_root),
            str(repo_root / "binder"),
            str(repo_root / "binder" / "cli"),
            str(Path(__file__).resolve().parents[3]),
            str(Path(__file__).resolve().parents[2]),
            str(Path(__file__).resolve().parents[1]),
        ]
        existing_parts = old_pythonpath.split(os.pathsep) if old_pythonpath else []
        merged_parts = [p for p in extra_paths if os.path.isdir(p) and p not in existing_parts] + existing_parts
        os.environ["PYTHONPATH"] = os.pathsep.join(merged_parts)
        try:
            used_pool = False
            if _can_use_process_pool():
                try:
                    with ProcessPoolExecutor(
                        max_workers=pool_workers,
                        initializer=_init_pool_worker,
                        initargs=(str(repo_root),),
                    ) as pool:
                        futures = [
                            (idx, qmd, key, pool.submit(_measure_in_pool, str(qmd)))
                            for idx, qmd, key in misses
                        ]
                        for idx, qmd, key, fut in futures:
                            try:
                                rep, had_cell_error = fut.result(timeout=900)
                            except Exception:
                                # Fall back to an isolated subprocess on worker crash/timeout.
                                rep = measure_chapter(qmd, repo_root)
                                had_cell_error = False
                            if had_cell_error:
                                # Confirm cell errors in an isolated subprocess to rule out shared-worker state.
                                rep = measure_chapter(qmd, repo_root)
                            reports_by_idx[idx] = rep
                            if use_cache and key is not None and _is_cacheable_report(rep):
                                new_cache_entries[key] = rep
                    used_pool = True
                except Exception:
                    used_pool = False

            if not used_pool:
                # Fallback when ProcessPoolExecutor is unavailable (e.g. <stdin> / -c).
                with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                    results = list(pool.map(lambda item: (item, measure_chapter(item[1], repo_root)), misses))
                for (idx, _qmd, key), rep in results:
                    reports_by_idx[idx] = rep
                    if use_cache and key is not None and _is_cacheable_report(rep):
                        new_cache_entries[key] = rep
        finally:
            if old_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pythonpath

    if use_cache and new_cache_entries:
        _save_cache_atomic(cpath, new_cache_entries)

    findings: List[Dict] = []
    for idx, (qmd, src, _cells_list) in enumerate(active):
        rep = reports_by_idx[idx]
        try:
            rel = str(qmd.relative_to(repo_root))
        except ValueError:
            rel = str(qmd)
        lim = rep.get("limits") or {}
        TEXT_WIDTH_IN = lim.get("text_width_in", 0)
        SCALE_MIN, SCALE_MAX = lim.get("scale_range", (0, 0))
        FONT_MIN = lim.get("min_font_pt", 0)
        if rep.get("error"):
            findings.append(dict(file=rel, line=0, code="figure-exec", severity="warning",
                                 message=f"chapter worker failed: {rep['error']}"))
        for f in rep.get("figures", []):
            line = _line_of(src, f["id"])
            if f.get("error"):
                findings.append(dict(file=rel, line=line, code="figure-exec", severity="warning",
                                     message=f"{f['id']}: cell raised {f['error']}"))
                continue
            if f.get("raw"):
                findings.append(dict(file=rel, line=line, code="raw-figure", severity="warning",
                                     message=f"{f['id']}: plt.subplots/plt.figure without setup_plot() or set_book_style()"))
            if "width_in" not in f or not TEXT_WIDTH_IN:
                continue
            scale = TEXT_WIDTH_IN / f["width_in"]
            if not SCALE_MIN <= scale <= SCALE_MAX:
                findings.append(dict(
                    file=rel, line=line, code="print-scale", severity="warning",
                    message=(f"{f['id']}: prints at {scale:.2f}x (cropped {f['width_in']:.2f} in, "
                             f"figsize width {f['figsize_w']:.1f} in); 10 pt text prints at "
                             f"{10 * scale:.1f} pt. Target {SCALE_MIN:.2f}-{SCALE_MAX:.2f}x, "
                             f"a cropped width near {TEXT_WIDTH_IN / 0.9:.1f} in."),
                ))
            if f["min_font"] < FONT_MIN:
                findings.append(dict(
                    file=rel, line=line, code="figure-font", severity="warning",
                    message=(f"{f['id']}: text set at {f['min_font']:g} pt (prints at "
                             f"{f['min_font'] * scale:.1f} pt); minimum is {FONT_MIN:g} pt"),
                ))
    return findings


# ---------------------------------------------------------------------------
# Worker: executes one chapter's cells and measures each figure.
# ---------------------------------------------------------------------------

def _worker(qmd_path: str, repo_root: str) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    fallback_mlsysim = str(Path(__file__).resolve().parents[3] / "mlsysim")
    for p in (fallback_mlsysim, repo_root, os.path.join(repo_root, "mlsysim")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlsysim.viz import style

    rep, _ = _execute_chapter_cells(qmd_path, plt, style, plt.show)
    print(json.dumps(rep))


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2])
