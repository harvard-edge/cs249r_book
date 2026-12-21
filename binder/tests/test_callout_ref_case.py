from types import SimpleNamespace

from binder.cli.commands.validate import ValidateCommand


def _command(tmp_path, body):
    (tmp_path / "chapter.qmd").write_text(body, encoding="utf-8")
    return ValidateCommand(
        config_manager=SimpleNamespace(book_dir=tmp_path),
        chapter_discovery=None,
    )


def _codes(tmp_path, body):
    return [i.code for i in _command(tmp_path, body)._run_callout_ref_case(tmp_path).issues]


def test_accepted_forms_pass(tmp_path):
    body = "\n".join(
        [
            "The estimate in napkin math \\ref{nbk-a} holds.",
            "The bound holds (napkin math \\ref{nbk-a}).",
            "Napkin math \\ref{nbk-a} shows the ridge point.",
            "The fix followed (war story \\ref{ws-b}), and case study \\ref{cs-c} agrees.",
            "War story \\ref{ws-b} ends in a recall.",
            "**Data efficiency**: Napkin math \\ref{nbk-a} reports the ratio.",
            "- [ ] **Data efficiency**: Napkin math \\ref{nbk-a} reports the ratio.",
            "The invariant holds (principle \\ref{pri-d}).",
            "",
            "Systems perspective \\ref{psp-e} adds the nuance.",
            "",
            "## Napkin Math \\ref{nbk-a} in a heading is heading-case's job",
            "[^fn-x]: Napkin math \\ref{nbk-a} derives it.",
        ]
    )
    assert _codes(tmp_path, body) == []


def test_every_wrong_form_is_flagged(tmp_path):
    body = "\n".join(
        [
            "The estimate in Napkin Math \\ref{nbk-a} holds.",
            "The bound holds (War Story \\ref{ws-b}).",
            "The estimate in notebook \\ref{nbk-a} holds.",
            "The estimate in Napkin math \\ref{nbk-a} holds.",
            "The fix followed (Example \\ref{exmp-c}).",
            "",
            "napkin math \\ref{nbk-a} shows the ridge point.",
            "",
            "Systems Perspective \\ref{psp-e} adds the nuance.",
        ]
    )
    assert _codes(tmp_path, body) == [
        "callout_ref_title_case",
        "callout_ref_title_case",
        "callout_ref_retired_noun",
        "callout_ref_mid_sentence_capital",
        "callout_ref_mid_sentence_capital",
        "callout_ref_sentence_start_lowercase",
        "callout_ref_title_case",
    ]


def test_code_cells_are_skipped(tmp_path):
    body = "\n".join(
        [
            "```{python}",
            "# │ Context: Notebook \\ref{nbk-a} and Napkin Math \\ref{nbk-a}.",
            "```",
        ]
    )
    assert _codes(tmp_path, body) == []


def test_xref_case_reads_checkbox_label_as_sentence_start(tmp_path):
    body = "- [ ] **Setup**: @Fig-a shows it.\n- [x] **Setup**: @fig-b shows it.\n"
    issues = _command(tmp_path, body)._run_xref_sentence_start_case(tmp_path).issues
    assert [i.code for i in issues] == ["xref_sentence_start_case"]
