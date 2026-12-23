#!/usr/bin/env python3
"""CIFAR-10 image grid for the FixMatch slide: the first four training images
of each of the ten classes, fetched from the uoft-cs/cifar10 dataset mirror on
Hugging Face. Pixels are enlarged with nearest-neighbor scaling only.
Each half row is one class: airplane to deer on the left, dog to truck on the
right. Writes cifar10_four_per_class.png; needs network access and Pillow."""
import io
import json
import urllib.request
from pathlib import Path
from PIL import Image

API = ('https://datasets-server.huggingface.co/rows?dataset=uoft-cs/cifar10'
       '&config=plain_text&split=train&offset=0&length=100')
PER, SCALE, PAD, GAP = 4, 4, 8, 48
CELL = 32 * SCALE


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'slides-fetch/1.0'})
    return urllib.request.urlopen(req, timeout=60).read()


picked = {c: [] for c in range(10)}
for row in json.loads(get(API))['rows']:
    c = row['row']['label']
    if len(picked[c]) < PER:
        img = Image.open(io.BytesIO(get(row['row']['img']['src']))).convert('RGB')
        assert img.size == (32, 32)
        picked[c].append((row['row_idx'], img))
assert all(len(v) == PER for v in picked.values())
step = CELL + PAD
W, H = 2 * PER * step - PAD + GAP, 5 * step - PAD
grid = Image.new('RGB', (W, H), 'white')
for c, items in picked.items():
    x0 = 0 if c < 5 else PER * step + GAP
    for i, (_, img) in enumerate(items):
        grid.paste(img.resize((CELL, CELL), Image.NEAREST), (x0 + i * step, (c % 5) * step))
grid.save(Path(__file__).parent / 'cifar10_four_per_class.png')
print({c: [i for i, _ in v] for c, v in picked.items()})
