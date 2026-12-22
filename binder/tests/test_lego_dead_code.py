from binder.cli.checks.lego_dead_code import audit_file


def _write(tmp_path, body, prose=""):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        "\n```{python}\n# LEGO\n"
        + body
        + "\n```\n\n"
        + prose
        + "\n",
        encoding="utf-8",
    )
    return chapter


def test_ignores_wrapped_keyword_arguments(tmp_path):
    chapter = _write(
        tmp_path,
        "class Example:\n"
        "    n = 1_000_000\n"
        "    # ┌── 4. OUTPUT (Formatting) ─────────────────────────────────\n"
        "    value_str = fmt_count(\n"
        "        n,\n"
        "        scale='M',\n"
        "        precision=0,\n"
        "        scale_style='word',\n"
        "    )\n",
        "Value: `{python} Example.value_str`.",
    )

    assert audit_file(chapter) == []


def test_flags_unused_output_variable(tmp_path):
    chapter = _write(
        tmp_path,
        "class Example:\n"
        "    # ┌── 4. OUTPUT (Formatting) ─────────────────────────────────\n"
        "    value_str = fmt(1)\n",
    )

    violations = audit_file(chapter)
    assert [v.code for v in violations] == ["lego_dead_code"]
    assert violations[0].message == (
        "Exported LEGO variable `Example.value_str` is never used in prose."
    )


def test_numbered_stage_headers_do_not_require_a_lego_banner(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        "```{python}\n# │ Goal: explain storage\nclass Capacity:\n"
        "    # ┌── 1. LOAD (Constants)\n    available = 4\n"
        "    # ┌── 2. EXECUTE\n    used = available / 2\n"
        "    # ┌── 3. GUARD\n    check(used == 2)\n"
        "    # ┌── 4. OUTPUT\n    used_str = fmt(used)\n```\n"
    )
    assert [issue.code for issue in audit_file(chapter)] == ["lego_dead_code"]
    chapter.write_text(chapter.read_text() + "Storage used: `{python} Capacity.used_str`.\n")
    assert audit_file(chapter) == []


def _write_with_quiz(tmp_path, reference, emit='emit_quiz("quiz.json", globals())'):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        "---\nquiz: quiz.json\n---\n\n```{python}\n# LEGO\nclass Example:\n"
        "    # ┌── 4. OUTPUT (Formatting) ─────────────────────────────────\n"
        f"    value_str = fmt(1)\n\n{emit}\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "quiz.json").write_text('{"question": "Is it `{python} ' + reference + '`?"}', encoding="utf-8")
    return chapter


def test_quiz_reference_counts_as_use(tmp_path):
    assert audit_file(_write_with_quiz(tmp_path, "Example.value_str")) == []


def test_undefined_quiz_reference_is_reported(tmp_path):
    violations = audit_file(_write_with_quiz(tmp_path, "Example.typo_str"))
    assert {v.code for v in violations} == {"lego_quiz_reference", "lego_dead_code"}


def test_quiz_references_need_an_emit_cell(tmp_path):
    violations = audit_file(_write_with_quiz(tmp_path, "Example.value_str", emit=""))
    assert [v.code for v in violations] == ["lego_quiz_reference"]
