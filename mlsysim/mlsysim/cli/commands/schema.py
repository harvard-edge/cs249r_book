import typer
import json
from typing import Optional
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, resolve_output_format
from mlsysim.cli.schemas import MlsysPlanSchema
from mlsysim.hardware.types import HardwareNode
from mlsysim.models.registry import _WORKLOAD_TYPES
from pydantic.json_schema import models_json_schema
from mlsysim.cli.exceptions import ExitCode, error_shield, exit_with_code

def _workload_file_schema() -> dict:
    """Include the YAML loader's type tags and references alongside model fields."""
    refs, schema = models_json_schema(
        [(cls, "validation") for cls in _WORKLOAD_TYPES.values()], title="Workload YAML"
    )
    schema["anyOf"] = list(refs.values())
    for tag, cls in _WORKLOAD_TYPES.items():
        ref = refs[cls, "validation"]["$ref"]
        properties = schema["$defs"][ref.rsplit("/", 1)[-1]]["properties"]
        properties["__type__"] = {"const": tag}
        properties["__key__"] = {"type": "string"}

    # The loader also accepts a named provenance record in place of its mapping.
    provenance = schema["$defs"]["Metadata"]["properties"]["provenance"]
    provenance["anyOf"].append({"type": "string", "pattern": "^@prov:[A-Za-z_][A-Za-z_0-9]*$"})
    return schema


def schema_main(
    ctx: typer.Context,
    type: str = typer.Option("plan", "--type", "-t", help="Which schema to export ('plan', 'hardware', 'workload')"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=f"{OUTPUT_FORMAT_HELP}; schema always emits JSON"),
):
    """Export the JSON Schema for mlsysim configuration files (for IDE autocompletion)."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json"})

    with error_shield(output_format=output_format):
        schema_type = type.lower()
        if schema_type == "hardware":
            schema_json = HardwareNode.model_json_schema()
        elif schema_type == "workload":
            schema_json = _workload_file_schema()
        elif schema_type == "plan":
            schema_json = MlsysPlanSchema.model_json_schema()
        else:
            raise ValueError(
                f"Unknown schema type: '{type}'. Valid options are 'plan', 'hardware', or 'workload'."
            )

        print(json.dumps(schema_json, indent=2, allow_nan=False))
    exit_with_code(ExitCode.SUCCESS)
