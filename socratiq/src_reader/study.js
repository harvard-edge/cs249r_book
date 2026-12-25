import {version} from './version.js';

// An open tab can outlive a promotion or rollback. Production archives the
// matching Study module. Portable embeds and local previews ship siblings.
function studySources(reader) {
  const sibling = new URL('study.js', reader);
  if (reader.origin === 'https://mlsysbook.ai' &&
      /^\/vol[1-9]\d*\/shared\/assets\/scripts\/socratiq\/reader\.js$/.test(reader.pathname)) {
    return [new URL('/socratiq/releases/' + version + '/study.js', reader), sibling];
  }
  return [sibling];
}

function matchingStudy(api) {
  if (api?.version !== version || typeof api.open !== 'function') {
    throw new Error('Study tools and this reader are out of sync.', {cause: 'study-version'});
  }
  return api;
}

export function createStudyTools({scriptUrl, document: doc = document, window: win = window} = {}) {
  const sources = studySources(new URL(scriptUrl || doc.baseURI, doc.baseURI));
  let loading;

  function request(url) {
    return new Promise((resolve, reject) => {
      const script = doc.createElement('script');
      script.type = 'module';
      script.src = url.href;
      script.async = true;
      script.dataset.socratiqStudy = '';
      const timer = win.setTimeout(() => fail('timeout'), 30000);
      function fail(cause) {
        win.clearTimeout(timer);
        script.remove();
        reject(new Error('Study tools could not load. Check your connection and try again.', {cause}));
      }
      script.onerror = () => fail('transport');
      script.onload = () => {
        win.clearTimeout(timer);
        resolve();
      };
      doc.head.appendChild(script);
    });
  }

  async function load() {
    const [primary, fallback] = sources;
    try { await request(primary); }
    catch (error) {
      // If the archive could not be reached, try the copy beside reader.js. After any
      // other error, do not load a second copy over the first.
      if (!fallback || error?.cause !== 'transport' || win.SocratiqStudy) throw error;
      await request(fallback);
    }
  }

  // Share the version-checked lazy bundle. PDF generation needs its library
  // but must not open the chat, initialize a workspace or request AI help.
  async function api() {
    if (!win.SocratiqStudy) {
      loading ??= load().finally(() => { loading = null; });
      await loading;
    }
    return matchingStudy(win.SocratiqStudy);
  }

  return {
    // A source link on another page asks for a passage that only Study tools can find.
    // A shared message link opens Study tools directly to display the shared message.
    async followSourceLink() {
      const params = new URLSearchParams(win.location.search);
      if (params.has('shared_messages')) {
        await (await api()).open();
        return;
      }
      if (params.has('scroll-to') || params.has('scrollTo')) await (await api()).ready;
    },
    async open() { await (await api()).open(); },
    async reportPDF(report, profile) { return (await api()).reportPDF(report, profile); },
  };
}
