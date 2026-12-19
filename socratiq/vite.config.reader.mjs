import {defineConfig} from 'vite';
import {fileURLToPath} from 'node:url';
import {componentVersion} from './vite.version.mjs';
import {woff2MathFonts} from './vite.fonts.mjs';

export default defineConfig({
  plugins: [componentVersion(), woff2MathFonts()],
  build: {
    outDir: '../books/shared/assets/scripts/socratiq',
    emptyOutDir: false,
    lib: {
      entry: fileURLToPath(new URL('./src_reader/index.js', import.meta.url)),
      name: 'SocratiqReader', formats: ['iife'], fileName: () => 'reader.js',
    },
    target: 'es2022',
  },
});
