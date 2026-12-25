// Browser entry point for reader.js (loaded as a deferred classic script on every
// book page so document.currentScript resolves configuration attributes). Mounts
// local reading progress, the Focused Reader Shadow DOM panel, and the lazy
// version-matched Study tools loader.
import {normalizeVolume} from '../shared/volume.mjs';
import {version} from './version.js';
export {version};
import {mountProgress} from './progress/index.js';
import {captureSelection, captureParagraph, revealSource} from './context.js';
import {createExplanationRequest} from './transport.mjs';
import {mountReader} from './ui.js';
import {createStudyTools} from './study.js';

const script = document.currentScript;
const config = script?.dataset || {};
const volume = normalizeVolume(config.volume);
const study = createStudyTools({scriptUrl: script?.src});
let bookVersion = '';

function start() {
  if (document.getElementById('socratiq-reader')) return;
  // Optional enhancements must never interrupt the tutor or static book.
  try { mountProgress(volume, study.reportPDF); }
  catch (error) { console.warn('Reading progress unavailable', error); }
  mountReader({
    captureSelection: () => captureSelection({volume, version: bookVersion}),
    captureParagraph: element => captureParagraph(element, {volume, version: bookVersion}),
    onRevealSource: revealSource,
    requestExplanation: createExplanationRequest({endpoint: config.endpoint}),
    onOpenStudy: () => study.open(),
  });
  study.followSourceLink().catch(error => console.warn('Could not find the linked passage', error));
  const host = document.getElementById('socratiq-reader');
  if (host) host.dataset.version = version;
  // Release identity is best effort and must never block reading assistance.
  const manifest = document.querySelector('meta[name="release-manifest"]')?.content;
  if (manifest) {
    const url = new URL(manifest, location.href);
    if (url.origin === location.origin) fetch(url, {signal: AbortSignal.timeout(5000)})
      .then(response => response.ok ? response.json() : null)
      .then(data => { bookVersion = [data?.releaseId, data?.releaseHash].filter(Boolean).join(' ').slice(0, 160); })
      .catch(() => {});
  }
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, {once: true});
else start();
