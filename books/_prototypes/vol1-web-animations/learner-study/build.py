#!/usr/bin/env python3
"""Package a local learner pilot against existing, verified chapter outputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote, urlsplit, unquote

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXT = ROOT / 'books/_extensions/mlsysbook-ext/figure-explore'


def require(value, message):
    if not value:
        raise ValueError(message)


def package(build, output, origin):
    build = Path(build).resolve()
    output = Path(output).resolve()
    require(any(p.name == '_build' and p.parent.name == 'books' for p in output.parents), 'Write the study only inside an ignored books/_build directory.')
    url = urlsplit(origin)
    require(url.scheme in ('http', 'https') and url.netloc and url.path in ('', '/')
            and not url.query and not url.fragment, 'Use a site origin without a path/query/fragment.')
    require(output != HERE and not HERE.is_relative_to(output), 'Output cannot overwrite study sources.')
    # Reuse the catalog resolver: chapter ownership comes from real successful jobs.
    spec = importlib.util.spec_from_file_location('study_catalog', HERE.parent/'original-art-catalog/build.py')
    catalog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(catalog)
    registry = json.loads((EXT/'figure-registry.json').read_text())
    manifest = json.loads((EXT/'mechanisms/implementations.json').read_text())
    tasks = json.loads((HERE/'tasks.json').read_text())
    summary = json.loads((build/'summary.json').read_text())
    compiler_spec = importlib.util.spec_from_file_location('study_compiler', ROOT/'binder/tools/scripts/compile_figure_explore.py')
    compiler = importlib.util.module_from_spec(compiler_spec)
    compiler_spec.loader.exec_module(compiler)
    require(len({task['key'] for task in tasks}) == len(tasks), 'Duplicate study task.')
    snapshot = {}
    for task in tasks:
        key = task['key']
        entry = registry[key]
        chapter = catalog.rendered_source_chapter(build, entry, manifest[key], summary)
        require(chapter is not None, f'{key}: no successful owning chapter with the registered factory')
        text = (ROOT/entry['source']).read_text()
        # Normalization must be identical to the compiler, not a second regex.
        require(hashlib.sha1(compiler.normalized_source(text).encode()).hexdigest() == entry['source_sha1'], f'{key}: stale source registry')
        built_source = subprocess.check_output(['git', 'show', summary['commit']+':'+entry['source']], cwd=ROOT, text=True)
        require(compiler.normalized_source(built_source) == compiler.normalized_source(text), f'{key}: chapter changed since build; rebuild before the study')
        soup = BeautifulSoup(chapter.read_text(), 'html.parser')
        figure = soup.find(id=entry['figure_id'])
        require(figure.get('data-mlsys-art-sha1') == entry.get('art_structural_sha1', entry['art_sha1']), f'{key}: stale rendered art marker')
        names = {'figure-explore.js', 'figure-views.js', 'figure-views.css'}
        names.update(entry[f] for f in ('script', 'stylesheet', 'bundle') if entry.get(f))
        if entry.get('shared_player'):
            names.update(('original-player.js', 'original-player.css'))
        assets = {}
        for name in names:
            matches = []
            for node in soup.select('script[src],link[href]'):
                href = urlsplit(node.get('src', node.get('href', '')))
                if href.scheme or href.netloc or Path(unquote(href.path)).name != name:
                    continue
                # All selected source pages use relative links inside their output.
                require(not href.path.startswith('/'), f'{key}: unsupported root-relative asset')
                matches.append((chapter.parent/unquote(href.path)).resolve())
            require(len(matches) == 1 and matches[0].is_relative_to(build), f'{key}: missing/ambiguous packaged {name}')
            require(matches[0].read_bytes() == (EXT/name).read_bytes(), f'{key}: stale packaged {name}')
            assets[name] = hashlib.sha256(matches[0].read_bytes()).hexdigest()
        # The server root is the built project's books directory.
        books = next((p for p in build.parents if p.name == 'books'), None)
        require(books is not None, 'Build must be under a books directory served at the supplied origin.')
        route = quote(chapter.relative_to(books).as_posix(), safe='/')
        base = origin.rstrip('/')+'/'+route
        task['diagram_url'] = base+'?view=diagram#'+entry['figure_id']
        task['explore_url'] = base+'?view=explore#'+entry['figure_id']
        snapshot[key] = {'source': entry['source'], 'source_sha1': entry['source_sha1'],
                         'chapter_sha256': hashlib.sha256(chapter.read_bytes()).hexdigest(), 'assets_sha256': assets}
    data = {'schema': 1, 'tasks': tasks, 'snapshot': snapshot,
            'build_id': build.name, 'summary_sha256': hashlib.sha256((build/'summary.json').read_bytes()).hexdigest(),
            'tasks_sha256': hashlib.sha256((HERE/'tasks.json').read_bytes()).hexdigest(),
            'kit_assets_sha256': {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('template.html', 'study.js', 'study.css')}}
    data['snapshot_id'] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    encoded = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    html = (HERE/'template.html').read_text().replace('__STUDY_DATA__', encoded)
    output.mkdir(parents=True, exist_ok=True)
    (output/'index.html').write_text(html)
    for name in ('study.js', 'study.css'):
        shutil.copyfile(HERE/name, output/name)
    (output/'build-provenance.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps({'output': str(output/'index.html'), 'verified_tasks': len(tasks), 'build_id': build.name}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-root', required=True, type=Path)
    parser.add_argument('--site-origin', default='http://127.0.0.1:8882')
    parser.add_argument('--output', type=Path, default=ROOT/'books/_build/animation-learner-study')
    args = parser.parse_args()
    package(args.build_root, args.output, args.site_origin)
