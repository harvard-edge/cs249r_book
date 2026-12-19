import {readFileSync} from 'node:fs';

export const {version} = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8'));

// The minifier removes input banners. Stamp entries after minification so
// packaging can reject a stale reader or a mismatched Study build.
export function componentVersion() {
  return {
    name: 'socratiq-version',
    enforce: 'post',
    generateBundle(_, bundle) {
      for (const chunk of Object.values(bundle)) {
        if (chunk.type === 'chunk' && chunk.isEntry) {
          chunk.code = '/*! SocratiQ ' + version + ' */\n' + chunk.code;
        }
      }
    },
  };
}
