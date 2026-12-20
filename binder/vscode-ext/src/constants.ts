import { PrecommitHook, ActionDef, PrecommitFileFixer } from './types';

// =============================================================================
// Pre-commit hooks (fallback catalog when .pre-commit-config.yaml is unavailable)
// =============================================================================

export const PRECOMMIT_CHECK_HOOKS: PrecommitHook[] = [
  // Generic & Repo Guards
  { id: 'codespell', label: 'Generic: Check for common misspellings', command: 'pre-commit run codespell --all-files' },
  { id: 'check-json', label: 'Generic: Validate JSON syntax', command: 'pre-commit run check-json --all-files' },
  { id: 'check-yaml', label: 'Generic: Validate YAML syntax', command: 'pre-commit run check-yaml --all-files' },
  { id: 'check-shared-mirrors', label: 'Repo: Verify shared asset mirrors are in sync', command: 'pre-commit run check-shared-mirrors --all-files' },
  { id: 'check-stray-files', label: 'Repo: Block scratch files, OS junk, and machine-local paths', command: 'pre-commit run check-stray-files --all-files' },
  { id: 'check-internal-links', label: 'Repo: Validate internal markdown links + anchors', command: 'pre-commit run check-internal-links --all-files' },
  { id: 'taxonomy-check', label: 'Taxonomy: Validate LinkML metamodel, graph, coverage, and agreement', command: 'pre-commit run taxonomy-check --all-files' },
  { id: 'mlsysim-check-registry-gates', label: 'MLSysIM: constants allowlist + no legacy imports + appendix verify', command: 'pre-commit run mlsysim-check-registry-gates --all-files' },
  // Bibliography & Case Studies
  { id: 'book-check-bib', label: 'Bib: Validate against §5 (semantic)', command: 'pre-commit run book-check-bib --all-files' },
  { id: 'book-check-bib-verify', label: 'Bib: Cryptographic ledger verification (SHA-256)', command: 'pre-commit run book-check-bib-verify --all-files' },
  { id: 'book-check-case-studies', label: 'Book: check case studies name a source that resolves (bib edits)', command: 'pre-commit run book-check-case-studies --all-files' },
  // Consolidated & Specialized Book Validators
  { id: 'book-check-cli-contract', label: 'Book: check Binder CLI command contract', command: 'pre-commit run book-check-cli-contract --all-files' },
  { id: 'book-check-all', label: 'Book: run all chapter, figure, notation, code, and style checks', command: 'pre-commit run book-check-all --all-files' },
  { id: 'book-check-images', label: 'Book: check image files (formats, SVG XML)', command: 'pre-commit run book-check-images --all-files' },
  { id: 'book-check-figure-print-scale-all', label: 'Book: matplotlib figure print scale, all volumes (style or plotter changed)', command: 'pre-commit run book-check-figure-print-scale-all --all-files' },
  { id: 'book-check-units-physics', label: 'MLSysIM: check physics-engine unit conversion tests', command: 'pre-commit run book-check-units-physics --all-files' },
  { id: 'book-check-epub', label: 'Book: check EPUB source hygiene', command: 'pre-commit run book-check-epub --all-files' },
];

export const PRECOMMIT_FIXER_HOOKS: PrecommitHook[] = [
  { id: 'trailing-whitespace', label: 'Generic: Trim trailing whitespace', command: 'pre-commit run trailing-whitespace --all-files' },
  { id: 'end-of-file-fixer', label: 'Generic: Fix end-of-file newlines', command: 'pre-commit run end-of-file-fixer --all-files' },
  { id: 'bib-apply-mechanical', label: 'Bib: Apply safe §5 mechanical fixes', command: 'pre-commit run bib-apply-mechanical --all-files' },
  { id: 'bibtex-tidy', label: 'Bib: Tidy bibtex files (format)', command: 'pre-commit run bibtex-tidy --all-files' },
  { id: 'mdformat', label: 'Book: Format quarto markdown', command: 'pre-commit run mdformat --all-files' },
  { id: 'book-format-all', label: 'Book: format QMD (python, blanks, lists, percent-tables, mitpress-terms, prettify)', command: 'pre-commit run book-format-all --all-files' },
  { id: 'book-cleanup-artifacts', label: 'Book: Clean build artifacts (manual)', command: 'pre-commit run --hook-stage manual book-cleanup-artifacts --all-files' },
];

export const PRECOMMIT_QMD_FILE_FIXERS: PrecommitFileFixer[] = [
  { id: 'mdformat-current-file', label: 'Format Quarto Markdown', hookId: 'mdformat' },
  { id: 'book-format-all-current-file', label: 'Format QMD (Python, Blanks, Lists, Tables, Terms)', hookId: 'book-format-all' },
];

// =============================================================================
// Publish actions (MIT Press build pipeline — shell scripts stay standalone)
// =============================================================================

export const PUBLISH_ACTIONS: ActionDef[] = [
  { id: 'mit-press-vol1', label: 'MIT Press Vol1', command: 'bash books/shared/scripts/mit_press/mit-press-release.sh --vol1', icon: 'rocket' },
  { id: 'mit-press-vol2', label: 'MIT Press Vol2', command: 'bash books/shared/scripts/mit_press/mit-press-release.sh --vol2', icon: 'rocket' },
  { id: 'mit-press-vol1-copyedit', label: 'MIT Press Vol1 (Copy-edit)', command: 'bash books/shared/scripts/mit_press/mit-press-release.sh --vol1 --copyedit', icon: 'rocket' },
  { id: 'extract-figures-vol1', label: 'Extract Figures Vol1', command: './binder/binder info figures --vol1 --format markdown', icon: 'file-media' },
  { id: 'extract-figures-vol2', label: 'Extract Figures Vol2', command: './binder/binder info figures --vol2 --format markdown', icon: 'file-media' },
  { id: 'extract-figures-vol3', label: 'Extract Figures Vol3', command: './binder/binder info figures --vol3 --format markdown', icon: 'file-media' },
  { id: 'extract-figures-vol4', label: 'Extract Figures Vol4', command: './binder/binder info figures --vol4 --format markdown', icon: 'file-media' },
];

// =============================================================================
// Maintenance actions (all via binder)
// =============================================================================

export const MAINTENANCE_ACTIONS: ActionDef[] = [
  { id: 'clean', label: 'Clean Build Artifacts', command: './binder/binder clean', icon: 'trash' },
  { id: 'doctor', label: 'Doctor (Health Check)', command: './binder/binder doctor', icon: 'heart' },
  { id: 'glossary', label: 'Show Glossary Paths', command: './binder/binder fix glossary paths', icon: 'book' },
  { id: 'compress-images', label: 'Compress Images (Dry Run)', command: './binder/binder fix images compress --all --smart-compression', icon: 'file-media' },
  { id: 'repo-health', label: 'Repo Health Check', command: './binder/binder fix repo-health', icon: 'pulse' },
  { id: 'bib-list', label: 'Bib: List All', command: './binder/binder bib list', icon: 'list-unordered' },
  { id: 'bib-clean-dry', label: 'Bib: Clean (Dry Run)', command: './binder/binder bib clean --dry-run', icon: 'eye' },
  { id: 'bib-sync', label: 'Bib: Sync (Clean + Update)', command: './binder/binder bib sync', icon: 'sync' },
];

// =============================================================================
// Binder check actions (all 28 ValidateCommand.GROUPS + all — via binder)
// =============================================================================

export const CHECK_ACTIONS: ActionDef[] = [
  { id: 'check-all', label: 'Check: All', command: './binder/binder check all', icon: 'shield' },
  { id: 'check-cli', label: 'Check: CLI Contract', command: './binder/binder check cli', icon: 'terminal' },
  { id: 'check-refs', label: 'Check: Refs', command: './binder/binder check refs', icon: 'link' },
  { id: 'check-labels', label: 'Check: Labels', command: './binder/binder check labels', icon: 'search' },
  { id: 'check-headers', label: 'Check: Headers', command: './binder/binder check headers', icon: 'symbol-structure' },
  { id: 'check-bib', label: 'Check: Bibliography', command: './binder/binder check bib', icon: 'book' },
  { id: 'check-footnotes', label: 'Check: Footnotes', command: './binder/binder check footnotes', icon: 'note' },
  { id: 'check-figures', label: 'Check: Figures', command: './binder/binder check figures', icon: 'file-media' },
  { id: 'check-markup', label: 'Check: Markup', command: './binder/binder check markup', icon: 'warning' },
  { id: 'check-prose', label: 'Check: Prose', command: './binder/binder check prose', icon: 'whole-word' },
  { id: 'check-punctuation', label: 'Check: Punctuation', command: './binder/binder check punctuation', icon: 'quote' },
  { id: 'check-numbers', label: 'Check: Numbers', command: './binder/binder check numbers', icon: 'symbol-numeric' },
  { id: 'check-math', label: 'Check: Math', command: './binder/binder check math', icon: 'symbol-math' },
  { id: 'check-structure', label: 'Check: Structure', command: './binder/binder check structure', icon: 'list-tree' },
  { id: 'check-code', label: 'Check: Code', command: './binder/binder check code', icon: 'code' },
  { id: 'check-tables', label: 'Check: Tables', command: './binder/binder check tables', icon: 'table' },
  { id: 'check-listings', label: 'Check: Listings', command: './binder/binder check listings', icon: 'file-code' },
  { id: 'check-index', label: 'Check: Index', command: './binder/binder check index', icon: 'list-ordered' },
  { id: 'check-images', label: 'Check: Images', command: './binder/binder check images', icon: 'device-camera' },
  { id: 'check-json', label: 'Check: JSON', command: './binder/binder check json', icon: 'json' },
  { id: 'check-units', label: 'Check: Units', command: './binder/binder check units', icon: 'beaker' },
  { id: 'check-notation', label: 'Check: Notation', command: './binder/binder check notation', icon: 'symbol-variable' },
  { id: 'check-spelling', label: 'Check: Spelling', command: './binder/binder check spelling', icon: 'spell-check' },
  { id: 'check-epub', label: 'Check: EPUB', command: './binder/binder check epub', icon: 'book' },
  { id: 'check-pdf', label: 'Check: PDF', command: './binder/binder check pdf', icon: 'file-pdf' },
  { id: 'check-registry', label: 'Check: Registry', command: './binder/binder check registry', icon: 'database' },
  { id: 'check-sources', label: 'Check: Sources', command: './binder/binder check sources', icon: 'references' },
  { id: 'check-references', label: 'Check: References', command: './binder/binder check references', icon: 'library' },
  { id: 'check-content', label: 'Check: Content', command: './binder/binder check content', icon: 'file-text' },
];

// =============================================================================
// Binder info actions (book statistics and extraction — all via binder)
// =============================================================================

export const INFO_ACTIONS: ActionDef[] = [
  { id: 'info-stats', label: 'Info: Book Stats', command: './binder/binder info stats', icon: 'graph' },
  { id: 'info-stats-vol1', label: 'Info: Stats Vol1', command: './binder/binder info stats --vol1 --by-chapter', icon: 'graph' },
  { id: 'info-stats-vol2', label: 'Info: Stats Vol2', command: './binder/binder info stats --vol2 --by-chapter', icon: 'graph' },
  { id: 'info-stats-vol3', label: 'Info: Stats Vol3', command: './binder/binder info stats --vol3 --by-chapter', icon: 'graph' },
  { id: 'info-stats-vol4', label: 'Info: Stats Vol4', command: './binder/binder info stats --vol4 --by-chapter', icon: 'graph' },
  { id: 'info-figures', label: 'Info: Figure List', command: './binder/binder info figures', icon: 'file-media' },
  { id: 'info-concepts', label: 'Info: Key Concepts', command: './binder/binder info concepts', icon: 'lightbulb' },
  { id: 'info-headers', label: 'Info: Section Headers', command: './binder/binder info headers', icon: 'symbol-structure' },
  { id: 'info-acronyms', label: 'Info: Acronyms', command: './binder/binder info acronyms', icon: 'text-size' },
];
