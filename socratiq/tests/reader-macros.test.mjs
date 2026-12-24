// Book notation macros are expanded to standard TeX before a passage is sent
// and are available to the answer renderer. Definitions here mirror the format
// that binder/tools/notation/build_notation.py emits into every book page.
import test from 'node:test';
import assert from 'node:assert/strict';
import katex from 'katex';
import { parseMacroDefinitions, expandMacros, katexMacros } from '../src_reader/macros.js';

const definitions = String.raw`$$
\newcommand{\SquareGemmDimension}{N}
\newcommand{\SpotHourlyPrice}{C_{\text{spot}}}
\newcommand{\CheckpointWriteTime}{T_{\text{write}}}
\newcommand{\Glyph}[1]{#1}
\newcommand{\LegacyGemmN}{\SquareGemmDimension}
\newcommand{\Loop}{\Loop}
$$`;
const macros = parseMacroDefinitions(definitions);

test('parses zero- and one-parameter definitions with nested braces', () => {
  assert.deepEqual(macros.get('SquareGemmDimension'), { params: 0, body: 'N' });
  assert.deepEqual(macros.get('SpotHourlyPrice'), { params: 0, body: String.raw`C_{\text{spot}}` });
  assert.deepEqual(macros.get('Glyph'), { params: 1, body: '#1' });
  assert.equal(macros.size, 6);
});

test('expands symbols, aliases, and arguments to standard TeX', () => {
  assert.equal(expandMacros(String.raw`\SquareGemmDimension \times \SquareGemmDimension`, macros), String.raw`N \times N`);
  assert.equal(expandMacros(String.raw`x_\SpotHourlyPrice^2`, macros), String.raw`x_{C_{\text{spot}}}^2`);
  assert.equal(expandMacros(String.raw`\Glyph{\alpha}+\LegacyGemmN`, macros), String.raw`{\alpha}+{N}`);
  // A missing argument leaves the macro unexpanded instead of taking the group's closing brace.
  assert.equal(expandMacros(String.raw`{\Glyph}`, macros), String.raw`{\Glyph}`);
});

test('a single-letter expansion never fuses with a neighboring command or letter', () => {
  assert.equal(expandMacros(String.raw`\cdot\SquareGemmDimension`, macros), String.raw`\cdot N`);
  assert.equal(expandMacros(String.raw`\SquareGemmDimension k`, macros), 'N k');
  assert.equal(expandMacros(String.raw`2\SquareGemmDimension`, macros), '2N');
});

test('unknown commands and standard TeX are unchanged; self-reference stops', () => {
  for (const tex of [String.raw`\frac{a}{b}`, String.raw`\text{spot}`, 'a+b', '']) assert.equal(expandMacros(tex, macros), tex);
  assert.match(expandMacros(String.raw`\Loop`, macros), /\\Loop/);
  assert.equal(expandMacros(String.raw`\SquareGemmDimension`, new Map()), String.raw`\SquareGemmDimension`);
});

test('expanded TeX renders in KaTeX without errors, and KaTeX also accepts the raw macros', () => {
  const tex = String.raw`\CheckpointWriteTime = \frac{\SpotHourlyPrice}{\SquareGemmDimension}`;
  assert.doesNotThrow(() => katex.renderToString(expandMacros(tex, macros), { throwOnError: true }));
  assert.throws(() => katex.renderToString(tex, { throwOnError: true }), 'raw book macros are unknown to KaTeX');
  assert.doesNotThrow(() => katex.renderToString(tex, { throwOnError: true, macros: katexMacros(macros) }));
});

test('KaTeX receives a fresh macro object each time', () => {
  const first = katexMacros(macros);
  first['\\Injected'] = 'x';
  assert.equal('\\Injected' in katexMacros(macros), false);
});
