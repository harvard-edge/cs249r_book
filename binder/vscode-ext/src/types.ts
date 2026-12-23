export type VolumeId = 'vol1' | 'vol2' | 'vol3' | 'vol4';
export type BuildFormat = 'html' | 'pdf' | 'epub';
export type ChapterOrderSource = 'auto' | 'pdf' | 'epub' | 'html' | 'pdfCopyedit';

export const VOLUME_IDS: readonly VolumeId[] = ['vol1', 'vol2', 'vol3', 'vol4'];

export const VOLUME_LABELS: Record<VolumeId, string> = {
  vol1: 'Volume I',
  vol2: 'Volume II',
  vol3: 'Volume III',
  vol4: 'Volume IV',
};

export interface ChapterInfo {
  name: string;
  volume: VolumeId;
  dirPath: string;
  displayName: string;
}

export interface VolumeInfo {
  id: VolumeId;
  label: string;
  chapters: ChapterInfo[];
}

export interface PrecommitHook {
  id: string;
  label: string;
  command: string;
}

export interface PrecommitFileFixer {
  id: string;
  label: string;
  hookId: string;
}

export interface ActionDef {
  id: string;
  label: string;
  command: string;
  icon?: string;
}

export interface QmdFileContext {
  volume: VolumeId;
  chapter: string;
}
