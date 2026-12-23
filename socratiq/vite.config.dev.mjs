import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vite';
import {version} from './vite.version.mjs';
import tailwindcss from 'tailwindcss';

const root = fileURLToPath(new URL('.', import.meta.url));
const fixture = '/test_website/encryption_textbook';
const fixtureFile = new URL('./test_website/encryption_textbook/index.html', import.meta.url);
const routes = new Set([fixture, fixture + '/', fixture + '/index.html']);
const headers = {
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Opener-Policy': 'same-origin',
};

export default defineConfig({
  define: {'import.meta.env.SOCRATIQ_STUDY_VERSION': JSON.stringify(version)},
  root: resolve(root, 'src_shadow'),
  optimizeDeps: {entries: [resolve(root, 'src_shadow/js/index.js')]},
  server: {
    host: '127.0.0.1',
    port: 4175,
    open: process.stdout.isTTY && process.env.BROWSER !== 'none'
      ? fixture + '/index.html?socratiq=true' : false,
    headers,
    fs: {allow: ['src_shadow', 'src_shared', 'node_modules'].map(dir => resolve(root, dir))},
  },
  resolve: {alias: {'@': resolve(root, 'src_shadow')}},
  css: {
    modules: {generateScopedName: '[name]__[local]___[hash:base64:5]'},
    postcss: {plugins: [tailwindcss(resolve(root, 'tailwind.config.cjs'))]},
  },
  worker: {format: 'es'},
  plugins: [{
    name: 'serve-study-fixture',
    configureServer(server) {
      // Only this checked-in demo lives outside Vite's module roots. Never
      // derive a filesystem path from the request, even for a local fixture.
      server.middlewares.use(async (req, res, next) => {
        const path = req.url?.split('?')[0];
        if (path === '/favicon.ico') return res.writeHead(204).end();
        if (!routes.has(path)) return next();
        try {
          const source = await readFile(fixtureFile, 'utf8');
          const html = await server.transformIndexHtml(path,
            source.replace('../../src_shadow/js/index.js', '/js/index.js'));
          res.writeHead(200, {...headers, 'Content-Type': 'text/html; charset=utf-8'});
          res.end(html);
        } catch (error) {
          next(error);
        }
      });
    },
  }],
});
