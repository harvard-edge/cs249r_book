"""Markdown, div, and callout markup, and the syntax of JSON files."""

from binder.topics.markup import (
    callout_schema,
    callout_title_case,
    callout_title_hygiene,
    callouts,
    cross_chapter_callout_ref,
    div_fences,
    dropcaps,
    json_syntax,
    list_spacing,
    patterns,
    prose_leaks,
    raw_tex_inline_value,
    unclosed_html_comments,
)

CHECKS = (
    patterns.CHECK,
    prose_leaks.CHECK,
    list_spacing.CHECK,
    div_fences.CHECK,
    callouts.CHECK,
    callout_title_hygiene.CHECK,
    callout_title_case.CHECK,
    unclosed_html_comments.CHECK,
    cross_chapter_callout_ref.CHECK,
    raw_tex_inline_value.CHECK,
    callout_schema.CHECK,
    dropcaps.CHECK,
    json_syntax.CHECK,
)
