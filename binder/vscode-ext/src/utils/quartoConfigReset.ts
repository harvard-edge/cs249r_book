/**
 * Helpers for resetting Quarto config YAML (uncomment all chapter/appendix entries).
 * Delegates to the binder: ./binder/binder reset <format> [--vol1|--vol2|--vol3|--vol4|--all]
 */

import type { BuildFormat, VolumeId } from '../types';

/** Reset command for one format and one volume (e.g. "reset pdf --vol1"). */
export function getQuartoResetCommand(format: BuildFormat, volume: VolumeId): string {
  return `./binder/binder reset ${format} --${volume}`;
}

/** Reset command for all formats and all volumes (used by "Reset Quarto config"). */
export function getQuartoResetAllFormatsCommand(): string {
  return './binder/binder reset all';
}

/** Prefix to run before a build so config is uncommented: reset then build. */
export function withQuartoResetPrefix(
  format: BuildFormat,
  volume: VolumeId,
  buildCommand: string,
): string {
  return `${getQuartoResetCommand(format, volume)} && ${buildCommand}`;
}
