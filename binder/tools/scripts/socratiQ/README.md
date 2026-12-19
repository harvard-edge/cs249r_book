# SocratiQ compatibility bundle

`bundle.js` is the legacy copy of the Study tools build. Its source lives in
[`socratiq/src_shadow/`](../../../../socratiq/src_shadow/). Keep this directory
for existing consumers. Make changes in the source tree and rebuild from
`socratiq/` using `npm run build:vite`. The build also writes the same bytes to
`books/shared/assets/scripts/socratiq/study.js`.

All four book volumes load the smaller `reader.js` from the shared scripts
directory. The reader loads its sibling `study.js` when a learner opens
Study tools. Build the reader with `npm run build:reader`. The SocratiQ
validation workflow checks both shared files and the compatibility copy
against the source builds.

See the [component guide](../../../../socratiq/README.md) for local development,
testing and release instructions.
