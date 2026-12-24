from enum import IntEnum
import sys
import warnings
from contextlib import contextmanager

class ExitCode(IntEnum):
    """Semantic exit codes for CLI automation."""
    SUCCESS = 0
    BAD_INPUT = 1      # Syntax Error, Typo, Validation Failure
    PHYSICS_FAIL = 2   # Out of Memory, Pipeline Starved (Hardware Limitation)
    SLA_FAIL = 3       # P99 too high, TCO over budget (Business Limitation)

def exit_with_code(code: ExitCode, message: str = ""):
    if message:
        # Errors ALWAYS go to stderr to protect stdout data in CI pipelines
        print(message, file=sys.stderr)
    sys.exit(code.value)

@contextmanager
def error_shield(output_format: str = "text"):
    """
    Context manager to catch exceptions, format them properly via renderers,
    and exit with the correct semantic code. Promotes DRY principles.
    """
    from mlsysim.core.exceptions import OOMError, SLAViolation
    from pydantic import ValidationError
    from mlsysim.cli.renderers import captured_warnings, print_error, print_warning
    
    raised = warnings.catch_warnings(record=True)
    captured_warnings.set(seen := raised.__enter__())
    try:
        yield
    except OOMError as e:
        print_error("Physics Violation (Out of Memory)", str(e), output_format=output_format)
        exit_with_code(ExitCode.PHYSICS_FAIL)
    except SLAViolation as e:
        print_error("SLA Violation", str(e), output_format=output_format)
        exit_with_code(ExitCode.SLA_FAIL)
    except ValidationError as e:
        # Format Pydantic errors cleanly
        msg = "\n".join([f"- {'.'.join(map(str, err['loc'])) or 'plan'}: {err['msg']} (Input: {err.get('input')})" for err in e.errors()])
        print_error("Schema Validation Error", msg, output_format=output_format)
        exit_with_code(ExitCode.BAD_INPUT)
    except ValueError as e:
        print_error("Bad Input", str(e), output_format=output_format)
        exit_with_code(ExitCode.BAD_INPUT)
    except Exception as e:
        print_error("Evaluation Error", str(e), output_format=output_format)
        exit_with_code(ExitCode.BAD_INPUT)
    finally:
        raised.__exit__(None, None, None)
        captured_warnings.set([])
        for message in dict.fromkeys(str(item.message) for item in seen):
            print_warning(message)
