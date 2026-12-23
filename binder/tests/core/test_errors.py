"""How an unexpected error is described to the author."""


def test_describe_exception_names_type_message_and_raise_site():
    from binder.cli.core.errors import describe_exception

    try:
        {}["missing"]
    except KeyError as error:
        text = describe_exception(error)
    assert text.startswith("KeyError: 'missing' (at binder/tests/core/test_errors.py:")
    assert text.endswith("in test_describe_exception_names_type_message_and_raise_site)")
    assert describe_exception(ValueError()) == "ValueError"
