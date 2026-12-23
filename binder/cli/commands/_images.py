"""``binder fix images``: make large images smaller."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from rich.console import Console

from binder.cli.core.qmd import is_generated

console = Console()


def large_images(config_manager, min_size_mb: int):
    """Find large images under contents for bulk compression."""
    contents = config_manager.book_dir
    image_files = []
    min_bytes = min_size_mb * 1024 * 1024
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for image in contents.rglob(ext):
            if is_generated(image, contents):
                continue
            if image.is_file() and image.stat().st_size >= min_bytes:
                image_files.append(str(image))
    return image_files


def _target_size_for_image(image_path: str) -> str:
    """Pick an ImageMagick resize geometry from substrings of the lowercased filename.

    Hardware keywords map to 1200x900, then screenshot keywords to 1000x750,
    then diagram keywords to 800x600; anything else gets 1000x750.
    """
    filename = os.path.basename(image_path).lower()
    if any(keyword in filename for keyword in ["setup", "kit", "board", "hardware", "assembled"]):
        return "1200x900"
    if any(keyword in filename for keyword in ["screenshot", "screen", "ui", "system"]):
        return "1000x750"
    if any(keyword in filename for keyword in ["diagram", "chart", "graph", "boat"]):
        return "800x600"
    return "1000x750"


def compress_images(
    config_manager,
    files,
    quality: int = 85,
    apply: bool = False,
    preserve_dimensions: bool = False,
    smart_compression: bool = False,
) -> bool:
    """Compress selected images with optional in-place apply."""
    if not files:
        console.print("[yellow]⚠️ No files selected. Use -f/--file or --all[/yellow]")
        return False

    if shutil.which("magick") is None:
        console.print("[red]❌ ImageMagick `magick` command not found.[/red]")
        return False

    backup_dir = Path.cwd() / f"image_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[dim]💾 Backup directory: {backup_dir}[/dim]")

    total_original = 0.0
    total_compressed = 0.0
    processed = 0

    for image_path in files:
        src = Path(image_path)
        if not src.exists():
            console.print(f"[yellow]⚠️ Missing file: {src}[/yellow]")
            continue

        processed += 1
        shutil.copy2(src, backup_dir / src.name)
        original_size = src.stat().st_size / (1024 * 1024)
        total_original += original_size

        quality_out = Path(f"{src}.compressed")
        resize_out = Path(f"{src}.resized")

        def run_magick(cmd):
            """Run an ImageMagick command; on failure print its error and return False."""
            try:
                result = subprocess.run(cmd, capture_output=True, text=True)
            except FileNotFoundError:
                console.print(
                    "[red]❌ ImageMagick `magick` is not on PATH (brew install imagemagick)[/red]"
                )
                return False
            if result.returncode != 0:
                reason = (result.stderr or result.stdout).strip().splitlines()
                console.print(
                    f"[red]   {' '.join(cmd[:2])} exited {result.returncode}: "
                    f"{reason[-1] if reason else 'no output'}[/red]"
                )
            return result.returncode == 0

        if smart_compression:
            ok = run_magick(
                ["magick", str(src), "-quality", str(quality), "-strip", str(quality_out)]
            )
            if not ok or not quality_out.exists():
                console.print(f"[red]❌ Failed to compress {src}[/red]")
                continue
            quality_size = quality_out.stat().st_size / (1024 * 1024)
            if quality_size <= 1.0:
                out_path = quality_out
            else:
                target_size = _target_size_for_image(str(src))
                ok_resize = run_magick(
                    [
                        "magick",
                        str(src),
                        "-resize",
                        f"{target_size}>",
                        "-quality",
                        str(quality),
                        "-strip",
                        str(resize_out),
                    ]
                )
                out_path = resize_out if ok_resize and resize_out.exists() else quality_out
        elif preserve_dimensions:
            ok = run_magick(
                ["magick", str(src), "-quality", str(quality), "-strip", str(quality_out)]
            )
            if not ok or not quality_out.exists():
                console.print(f"[red]❌ Failed to compress {src}[/red]")
                continue
            out_path = quality_out
        else:
            target_size = _target_size_for_image(str(src))
            ok = run_magick(
                [
                    "magick",
                    str(src),
                    "-resize",
                    f"{target_size}>",
                    "-quality",
                    str(quality),
                    "-strip",
                    str(quality_out),
                ]
            )
            if not ok or not quality_out.exists():
                console.print(f"[red]❌ Failed to compress {src}[/red]")
                continue
            out_path = quality_out

        compressed_size = out_path.stat().st_size / (1024 * 1024)
        total_compressed += compressed_size
        savings = original_size - compressed_size
        savings_pct = (savings / original_size * 100) if original_size > 0 else 0
        console.print(
            f"[green]✅ {src.name}[/green] {original_size:.2f}MB -> {compressed_size:.2f}MB "
            f"(saved {savings:.2f}MB, {savings_pct:.1f}%)"
        )

        if apply:
            shutil.move(str(out_path), str(src))
            console.print(f"[dim]Applied: {src}[/dim]")
        else:
            console.print(f"[dim]Dry-run output: {out_path}[/dim]")

        # cleanup stale alternate output if unused
        for candidate in (quality_out, resize_out):
            if candidate.exists() and candidate != out_path:
                candidate.unlink()

    if processed == 0:
        console.print("[yellow]⚠️ No valid image files were processed.[/yellow]")
        return False

    console.print(
        f"[bold]Summary:[/bold] original={total_original:.2f}MB compressed={total_compressed:.2f}MB "
        f"savings={total_original - total_compressed:.2f}MB"
    )
    if not apply:
        console.print("[dim]Use --apply to replace original files after review.[/dim]")
    return True
