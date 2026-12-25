// Keep the browser API, help panel and release artifacts on the same version.
import metadata from '../../package.json' with {type: 'json'};
export const version = metadata.version;
