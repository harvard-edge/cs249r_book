"""A correct entry passes, and a wrong title, author, year, or page does not."""

from binder.cli.core import bib_compare, bib_parser


def compare(entry: str, evidence: dict, **resolved) -> list[str]:
    parsed, _ = bib_parser.parse_bib(entry)
    return bib_compare.compare_entry_to_source(parsed[0], {"evidence": evidence, "fields": {}, **resolved})[1]


def test_site_name_around_a_page_title_is_ignored() -> None:
    entry = "@misc{a,\n  title = {{AI} and Compute},\n  author = {{OpenAI}},\n}"
    page = {"domain": "openai.com", "page_title": "AI and compute | OpenAI"}
    assert compare(entry, page) == []
    assert compare(entry, {**page, "page_title": "AI and compute | A Different Study"})
    assert compare(entry, {**page, "page_title": "Safety and policy | OpenAI"})
    declared = {"domain": "x.dev", "page_title": "AI and compute - The Long Form Weekly"}
    assert compare(entry, declared)
    assert compare(entry, declared, site_name="The Long Form Weekly") == []


def test_pdf_must_print_the_title_and_first_author() -> None:
    entry = "@misc{a,\n  title = {Trained Ternary Quantization},\n  author = {Zhu, Chenzhuo and Han, Song},\n}"
    page = {"domain": "openreview.net", "page_title": ""}
    assert compare(entry, page, pdf_text="TRAINED TERNARY\nQUANTIZATION\nChenzhuo Zhu, Song Han") == []
    assert compare(entry, page, pdf_text="Trained Ternary Quantization\nA. Other")
    assert compare(entry, page, pdf_text="Trained Binary Networks\nChenzhuo Zhu")


def test_first_page_only_and_earlier_preprint_year() -> None:
    entry = (
        "@article{a,\n  title = {LoRA},\n  author = {Hu, Edward},\n  year = {2022},\n"
        "  journal = {Transactions on Tests},\n  pages = {137--150},\n}"
    )
    base = {"canonical_title": "LoRA", "canonical_authors": ["Hu, Edward"]}
    assert compare(entry, {**base, "canonical_year": 2022, "canonical_pages": "137"}) == []
    assert compare(entry, {**base, "canonical_year": 2022, "canonical_pages": "138"})
    assert compare(entry, {**base, "canonical_year": 2022, "canonical_pages": "137-149"})
    assert compare(entry, {**base, "canonical_authors": ["Hu, Edward", "Shen, Yelong"]})
    assert compare(entry, {**base, "source": "arxiv", "canonical_year": 2021}) == []
    assert compare(entry, {**base, "source": "arxiv", "canonical_year": 2017})
    assert compare(entry, {**base, "source": "arxiv", "canonical_year": 2023})
    assert compare(entry, {**base, "source": "crossref", "canonical_year": 2021})
    preprint = entry.replace("Transactions on Tests", "arXiv preprint arXiv:2106.09685")
    assert compare(preprint, {**base, "source": "arxiv", "canonical_year": 2021})


def test_subtitle_kept_in_its_own_field() -> None:
    entry = "@book{a,\n  title = {Engineering a Safer World: Systems Thinking Applied to Safety},\n}"
    assert compare(entry, {"canonical_title": "Engineering a Safer World"})
    full = {"canonical_title": "Engineering a Safer World", "canonical_subtitle": "Systems Thinking Applied to Safety"}
    assert compare(entry, full) == []


def test_name_suffix_and_markup_in_a_record() -> None:
    entry = "@article{a,\n  title = {{L}-Diversity in Practice},\n  author = {Daum\\'{e} III, Hal},\n}"
    record = {"canonical_title": "<i>L</i>-Diversity in Practice", "canonical_authors": ["III, Hal Daumé"]}
    assert compare(entry, record)
    assert compare(entry, {**record, "canonical_authors": ["Daumé III, Hal"]}) == []
