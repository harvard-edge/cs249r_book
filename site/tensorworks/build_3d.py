"""Run npm ci --prefix modern, then python3 build_3d.py OUTPUT.html."""

import base64
import subprocess
import sys
from pathlib import Path

from build import HERE, SRC, build

MOD = HERE / "modern"


def assemble():
    bundle = subprocess.check_output(
        [
            "./node_modules/.bin/esbuild",
            "scene.js",
            "--bundle",
            "--minify",
            "--format=iife",
            "--global-name=Island",
            "--legal-comments=inline",
        ],
        cwd=MOD,
        text=True,
    )
    license_text = (MOD / "node_modules/three/LICENSE").read_text()
    html = build()
    for asset in ("hardware", "garage", "valley"):
        html = html.replace((SRC / "art" / f"{asset}.js").read_text(), "", 1)
    trail = (SRC / "expeditions.js").read_text()
    chart = (MOD / "chart.js").read_text()
    background = trail[
        trail.index("  ctx.imageSmoothingEnabled") : trail.index("  const stops")
    ]
    updated = (
        trail.replace(background, "  chart(ctx);\n")
        .replace('"#754924", 24', '"#071929", 17')
        .replace('"#fff1ad", 19', '"#229da7", 10')
        .replace('"#ce9047", 5', '"#adfff2", 5')
    )
    html = html.replace(trail, chart + updated, 1)
    world = (SRC / "world.js").read_text()
    ui = (SRC / "ui.js").read_text()
    # Keep the campaign's coordinate transforms, accessibility, and feedback.
    shared = world[: world.index("function panel(")].replace(
        "alpha: false", "alpha: true"
    )
    shared = (
        shared[: shared.index(",\n  bg =")]
        + ";\n"
        + shared[shared.index("const iso =") :]
    )
    shared = shared.replace("865 : 610", "875 : 525")
    guide = world[world.index("function guide(") : world.index("function drawWorld(")]
    feedback = "function feedback(t) {\n" + world[world.index("  // A single marker") :]
    bridge = (MOD / "bridge.js").read_text()
    if "</script" in bundle.lower():
        raise ValueError("Unexpected script boundary")
    html = html.replace(world, "\n".join([bundle, shared, guide, bridge, feedback]), 1)
    html = html.replace(
        ui[ui.index("function sprite(") : ui.index("function shop(")],
        "const sprite = view.icon;\n",
        1,
    )
    coach = (MOD / "coach.js").read_text()
    changes = [
        ("function status() {", coach + "\nfunction status() {"),
        (
            'if ($("ribbon").innerHTML !== message)',
            'message = coach(message, first, healthy, g);\n  if ($("ribbon").innerHTML !== message)',
        ),
        (
            '$("ribbon").onclick = () =>',
            '$("ribbon").onclick = () => $("ribbon").classList.contains("startBuild") ? pick("gpu") :',
        ),
        (
            "if (mobile()) foldQuest(true);",
            "if (mobile() && !keepGoal()) foldQuest(true);",
        ),
        (
            'toast("First batch delivered! Your GPU is running.");',
            'if ($("details").hidden) toast(gpuLesson());',
        ),
        ('<b>Batches</b><span id="count">', '<b>Batches done</b><span id="count">'),
    ]
    for old, new in changes:
        if html.count(old) != 1:
            raise ValueError(f"Expected unique campaign hook {old}")
        html = html.replace(old, new, 1)
    font = MOD / "node_modules/@fontsource-variable/inter"
    data = base64.b64encode(
        (font / "files/inter-latin-wght-normal.woff2").read_bytes()
    ).decode()
    license_text += "\nInter\n" + (font / "LICENSE").read_text()
    face = (
        "@font-face{font-family:Inter;font-weight:100 900;font-display:swap;src:url(data:font/woff2;base64,"
        + data
        + ") format('woff2')}"
    )
    css = face + (MOD / "hud.css").read_text()
    return (
        html.replace("</style>", css + "\n</style>", 1)
        .replace("</head>", f"<!-- Three.js\n{license_text} -->\n</head>", 1)
        .replace("Copper Valley</title>", "Copper Valley 3D</title>", 1)
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(assemble())
