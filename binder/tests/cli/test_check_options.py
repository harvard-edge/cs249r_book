"""A command-line option reaches the check that reads it."""

from argparse import Namespace

import pytest

from binder.topics.bib import verify
from binder.topics.check import Check
from binder.topics.code import inline, lego_prose_literals
from binder.topics.concepts import maps
from binder.topics.math import attr_leaks
from binder.topics.pdf import verify as pdf_verify
from binder.topics.refs import cross_refs, duplicates, orphans
from binder.topics.registry import CHECKS
from binder.topics.contracts import check as contracts

FORMS = [
    (attr_leaks.CHECK, {"include_lightbox": True}, attr_leaks.WITH_LIGHTBOX),
    (inline.CHECK, {"check_patterns": True}, inline.WITH_PATTERNS),
    (lego_prose_literals.CHECK, {"strict": True}, lego_prose_literals.STRICT),
    (verify.CHECK, {"offline": True}, verify.OFFLINE),
    (contracts.CHECK, {"strict": True}, contracts.STRICT),
    (maps.CHECK, {"validate_taxonomy": False}, maps.WITHOUT_TAXONOMY),
    (cross_refs.CHECK, {"citations_in_code": True}, cross_refs.IN_CODE),
    (cross_refs.CHECK, {"citations_in_raw": True}, cross_refs.IN_RAW),
    (cross_refs.CHECK, {"citations_in_raw": True, "citations_in_code": True}, cross_refs.CHECK),
]


@pytest.mark.parametrize("check, options, form", FORMS)
def test_options_choose_the_form(check: Check, options, form):
    assert check.with_options(vars(Namespace(**options))) is form


@pytest.mark.parametrize("check", [check for check in CHECKS if check.with_options])
def test_without_options_a_check_is_unchanged(check: Check):
    assert check.with_options({"strict": False, "all_types": False}) is check


@pytest.mark.parametrize(
    "options, kinds",
    [
        ({"figures": True}, ["Figure"]),
        ({"tables": True, "sections": True}, ["Table", "Section"]),
    ],
)
def test_label_checks_read_the_kinds_asked_for(options, kinds):
    for check in (duplicates.CHECK, orphans.CHECK):
        assert check.with_options(options).find_across.keywords == {"kinds": kinds}
    assert "Section" in orphans.CHECK.with_options({"all_types": True}).find_across.keywords["kinds"]


def test_the_pdf_check_reads_the_log_it_is_given(tmp_path):
    form = pdf_verify.CHECK.with_options({"pdf_log": str(tmp_path / "a.log")})
    assert form.find.keywords == {"log": tmp_path / "a.log"}


def test_every_check_with_options_is_tested():
    tested = {check.report_name for check, _, _ in FORMS} | {
        duplicates.CHECK.report_name, orphans.CHECK.report_name, pdf_verify.CHECK.report_name}
    assert tested == {check.report_name for check in CHECKS if check.with_options}
