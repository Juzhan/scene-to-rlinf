import {build} from 'esbuild';
import {globSync, readFileSync, writeFileSync} from 'node:fs';
await build({entryPoints: ['index.js'], bundle: true, minify: true, format: 'esm',
  outfile: '../vendor/code-editor.js', legalComments: 'none'});
const licenses = globSync('node_modules/**/LICENSE*').filter(path => !path.includes('esbuild')).sort();
writeFileSync('../vendor/code-editor.LICENSE.txt', licenses.map(path =>
  path.slice('node_modules/'.length) + '\n\n' + readFileSync(path, 'utf8')).join('\n\n'));
