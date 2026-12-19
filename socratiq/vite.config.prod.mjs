// vite.config.prod.mjs - Production configuration with all build optimizations
import { defineConfig } from 'vite';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { viteSingleFile } from 'vite-plugin-singlefile';
import tailwindcss from 'tailwindcss';
import {componentVersion, version} from './vite.version.mjs';
import {woff2MathFonts} from './vite.fonts.mjs';
import { copyFileSync, mkdirSync } from 'fs';

const root = fileURLToPath(new URL('.', import.meta.url));

export default defineConfig({
  define: {'import.meta.env.SOCRATIQ_STUDY_VERSION': JSON.stringify(version)},
  root: 'src_shadow',
  
  // Production build configuration
  build: {
    outDir: '../dist_vite',
    emptyOutDir: true,
    target: 'esnext',
    assetsInlineLimit: 100000000,
    chunkSizeWarningLimit: 100000000,
    cssCodeSplit: false,
    rollupOptions: {
      input: {
        main: resolve(root, 'src_shadow/js/index.js'),
      },
      output: {
        entryFileNames: 'bundle.js',
        assetFileNames: 'assets/[name][extname]',
        minify: {
          compress: {
            treeshake: {
              manualPureFunctions: ['console.log', 'console.debug', 'console.time', 'console.timeEnd'],
            },
          },
        },
      },
      external: [],
    },
    write: true,
    minify: true,
    sourcemap: false,
    worker: {
      format: 'es',
      plugins: [],
      rollupOptions: {
        output: {
          format: 'iife'
        },
      },
    },
  },
  
  // Preview configuration
  preview: {
    port: 4175,
  },
  
  // Resolve aliases
  resolve: {
    alias: {
      '@': resolve(root, './src_shadow'),
    },
  },
  
  // CSS configuration
  css: {
    modules: {
      generateScopedName: '[name]__[local]___[hash:base64:5]',
    },
    postcss: {
      plugins: [tailwindcss(resolve(root, 'tailwind.config.cjs'))],
    },
  },
  
  // Worker configuration
  worker: {
    format: 'es',
    plugins: () => [],
  },
  
  // Production plugins
  plugins: [
    componentVersion(), woff2MathFonts(),
    {
      name: 'copy-study-bundles',
      writeBundle() {
        // Both consumers must receive the same build. A failed copy fails the release.
        const source = resolve(root, 'dist_vite/bundle.js');
        for (const [folder, filename] of [
          ['../binder/tools/scripts/socratiQ', 'bundle.js'],
          ['../books/shared/assets/scripts/socratiq', 'study.js'],
        ]) {
          const destination = resolve(root, folder);
          mkdirSync(destination, {recursive: true});
          copyFileSync(source, resolve(destination, filename));
        }
      },
    },
    {
      name: 'configure-response-headers',
      configureServer: (server) => {
        server.middlewares.use((_req, res, next) => {
          // Headers for WASM support
          res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
          res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
          res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
          
          // Additional headers for WASM files
          if (_req.url && _req.url.endsWith('.wasm')) {
            res.setHeader('Content-Type', 'application/wasm');
            res.setHeader('Access-Control-Allow-Origin', '*');
            res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
            res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
          }
          
          next();
        });
      },
    },
    // Single file plugin for production builds
    viteSingleFile({
      useRecommendedBuildConfig: true,
      inlinePattern: [
        '**/*.{js,css,html,wasm}',
      ],
      removeViteModuleLoader: true,
      enforceInline: true,
    }),
    {
      name: 'configure-wasm',
      transform(code, id) {
        if (id.endsWith('.wasm')) {
          return {
            code: `export default "${code}";`,
            map: null
          };
        }
      },
      load(id) {
        if (id.endsWith('.wasm')) {
          return `export default "${id}";`;
        }
      }
    }
  ],
});
