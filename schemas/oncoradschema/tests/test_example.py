"""Test that the examples validate."""

from pathlib import Path

import pytest
from mesa_types import TrainingExample
from oncoradschema.prompt_builder import PromptBuilder
from oncoradschema.schema import OncoRadModel


def test_example_validates() -> None:
    """Test that the canonical example validates against the schema."""
    builder = PromptBuilder()

    example_str = builder._load("examples", "example.json")
    example_data = TrainingExample.model_validate_json(example_str)

    validated = OncoRadModel.model_validate(example_data.output)

    assert validated is not None
    assert validated.is_radiology_report is True


@pytest.mark.parametrize(
    "path",
    sorted((Path(__file__).parents[1] / "examples").glob("*.json")),
    ids=lambda path: path.name,
)
def test_further_example_validates(path: Path) -> None:
    """Test that each further example validates against the schema."""
    example_data = TrainingExample.model_validate_json(path.read_text())

    assert OncoRadModel.model_validate(example_data.output) is not None
