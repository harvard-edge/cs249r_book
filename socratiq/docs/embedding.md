# Embed SocratiQ in a static book

The reader and Study tools ship as a pair. The smaller reader starts on page
load. It fetches the larger Study tools file only when a learner opens Study
tools or downloads a reading report. Keep both files in the same directory, so
that the book can move to a different address without changes. Only
`mlsysbook.ai` also keeps an archive of older versions, which the reader tries
first.

## Build and verify

Run these commands from the repository’s `socratiq/` directory with Node 22.
Installing dependencies and browser binaries requires a network connection.
The final page can run locally without an internet connection.

```sh
npm ci
npm run build:reader
npm run build:vite
npm run package:component
node scripts/package-component.mjs --verify dist/component
npx playwright install chromium
node --test tests/component.test.mjs
```

Copy the entire `dist/component/` directory into your site. It contains
`reader.js`, `study.js` and `release.json`. The last file records the
package version, schema version, byte lengths and SHA-256 digests. The verification command rejects missing, changed or extra files. Keep an
independent copy of the trusted manifest when distributing a release.
Digests detect transfer errors but cannot establish who published a file.

> **Custom AI gateway note:** If you host your own Cloudflare Worker gateway instead of `mlsysbook.ai`, update `SOCRATIQ_API_BASE` in `src/shared/provider-config.js` *before* running `npm run build:vite` so both `reader.js` and `study.js` compile with your gateway URL.

## Try a local chapter

Create `dist/vol1/example/` and save the following as `index.html` inside
that directory. The component test runs this exact example. Its content
policy limits network requests to the local site. The example allows
inline styles for the reader and embedded fonts for math.

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data: blob:; connect-src 'self'">
  <title>Serving a model</title>
  <style>
    body { margin: auto; max-width: 44rem; padding: 1rem 1rem 6rem;
           color: #19283f; background: white; font: 18px/1.6 Georgia, serif; }
    h1, h2 { line-height: 1.2; }
  </style>
  <script defer src="../../component/reader.js" data-volume="vol1"></script>
</head>
<body>
  <main id="quarto-document-content">
    <h1>Serving a model</h1>
    <section class="level2" id="sec-latency">
      <h2>Latency</h2>
      <p>Latency measures how long a request takes to complete.</p>
    </section>
    <section class="level2" id="sec-throughput">
      <h2>Throughput</h2>
      <p>Throughput measures how many requests a system completes per unit of time.</p>
    </section>
  </main>
</body>
</html>
```

Run `python3 -m http.server 8080 --bind 127.0.0.1 --directory dist` and
open [the sample chapter](http://127.0.0.1:8080/vol1/example/). A local
HTTP server gives the browser a consistent storage origin and lets it
load the Study tools module. Mark the first section as read, reload the
page and open **My progress**. The mark should persist. Select **Ask
SocratiQ** and open **Study tools** to check the second bundle.

## Integrate with your host

- Load `reader.js` once as a deferred classic script. Serve both JavaScript
  files with a JavaScript media type. Keep the path segment `vol1` in sync
  with `data-volume`. The volume home is `/vol1/` beneath your site prefix.
- Give each section a stable `sec-` anchor and a direct `h2` heading.
  Changing the path or anchor changes its identity in local progress.
  Quarto’s quiz filter supplies the book’s authored checks. Sections
  without those callouts offer self-assessed recall.
- Host unrelated books on distinct origins. Learners on the same origin
  share browser storage, including volume-scoped progress. Changing the
  origin, browser profile or port changes the visible storage. Back up
  progress before moving.
- The local example supports reading, recall and saved progress. Model
  requests require an approved service and a network connection. The
  example blocks those requests. Never ship a provider key in HTML.
  Review the [gateway setup](../cloudflare/README.md) before enabling AI.
- To use your own gateway, add its full address to the script tag, for
  example `data-endpoint="https://example.org/api/socratiq/ai/stream"`. Allow your
  site in the gateway's `ALLOWED_ORIGINS`, and allow the gateway in the
  `connect-src` rule of your page's content security policy. The attribute sets
  the address for the reader only. Study tools keep the address in
  `src/shared/provider-config.js`.
- Deploy the files together. A versioned directory and a single update
  to the script URL prevent cached files from mixing releases. Keep the
  previous directory for rollback. For the book’s deployment workflow,
  see the [release guide](releases.md).
