"""Shared fixtures for the finetune test suite.

Holds the cross-file stubs (prompt builder, a parseable config file, and the
trainer factory fixtures) so the HF and MLX trainer tests can share them.
"""

import tarfile
import textwrap
from pathlib import Path
from typing import Any, Protocol
from unittest.mock import MagicMock

import pytest
from mesa_types.base_model import BaseModelRecords
from pytest_mock import MockerFixture

from finetune.hf_trainer import HuggingFaceLoRATrainer
from finetune.mlx_trainer import MLXLoRATrainer
from finetune.trainer import LoRATrainer
from fixtures import SchemaFixture
from utils.prompt import BasePromptBuilder


class PromptBuilderFixture(BasePromptBuilder):
    """Minimal prompt builder whose main prompt is a known constant."""

    def __init__(self) -> None:
        pass

    def build_main_prompt(self, parameters: dict[str, str] | None = None) -> str:
        return "foo"


# A minimal neutral config that satisfies FinetuneConfig. base_model is "baz" so
# trainer assertions on self.base_model stay simple; the lora/mlx values are picked
# to make the translator maths in test_config easy to check (alpha/rank = 2.0).
CONFIG_YAML = textwrap.dedent(
    """\
    training:
      base_model: baz
      epochs: 2
      learning_rate: 0.0002
      batch_size: 4
      max_seq_length: 2048
      lora:
        rank: 8
        alpha: 16
        dropout: 0.05
        target_modules: [q_proj, k_proj]
    """
)


@pytest.fixture
def config_path(tmp_path: Path) -> str:
    """Write the minimal neutral config to a temp file and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG_YAML)
    return str(path)


class LoRATrainerFixture(LoRATrainer):
    """Expose the base trainer's protected methods for direct testing."""

    def make_job_id(self, description: str) -> str:
        return self._make_job_id(description)

    @staticmethod
    def load_base_model_records() -> BaseModelRecords:
        return LoRATrainer._load_base_model_records()

    def fetch_base_model(self) -> str:
        return self._fetch_base_model()

    def prepare_training_data(self, output_file: str) -> str:
        return self._prepare_training_data(output_file)

    def upload_model_folder(self, target_folder: str, model_card: Any) -> None:
        return self._upload_model_folder(target_folder, model_card)

    @staticmethod
    def download(region: str, bucket: str, file_path: Path, prefix: str) -> Path:
        return LoRATrainer._download(region, bucket, file_path, prefix)

    @staticmethod
    def add_model_card_and_license(
        tar: tarfile.TarFile, model_card_bytes: bytes
    ) -> None:
        return LoRATrainer._add_model_card_and_license(tar, model_card_bytes)

    @staticmethod
    def upload_archive(
        region: str, archive_path: Path, bucket: str, model_name: str, force: bool
    ) -> None:
        return LoRATrainer._upload_archive(
            region, archive_path, bucket, model_name, force
        )

    @staticmethod
    def archive_and_upload(
        region: str,
        target_path: Path,
        model_name: str,
        model_identifier: str,
        model_card_bytes: bytes,
        bucket: str,
        force: bool,
    ) -> None:
        return LoRATrainer._archive_and_upload(
            region,
            target_path,
            model_name,
            model_identifier,
            model_card_bytes,
            bucket,
            force,
        )

    def publish(self, target_folder: str, model_card: Any, push_public: bool) -> None:
        return self._publish(target_folder, model_card, push_public)


class HuggingFaceLoRATrainerFixture(HuggingFaceLoRATrainer):
    """Expose private path attributes for assertions."""

    def get_job_id(self) -> str:
        return self.job_id

    def get_s3_input_path(self) -> str:
        return self.s3_input_path

    def get_s3_output_path(self) -> str:
        return self.s3_output_path

    def get_s3_full_output_path(self) -> str:
        return self.s3_full_output_path


class TrainerFactory(Protocol):
    def __call__(self, **overrides: Any) -> HuggingFaceLoRATrainerFixture: ...


class MLXTrainerFactory(Protocol):
    def __call__(self, **overrides: Any) -> MLXLoRATrainer: ...


class BaseTrainerFactory(Protocol):
    def __call__(self, **overrides: Any) -> LoRATrainerFixture: ...


@pytest.fixture
def make_trainer(config_path: str) -> TrainerFactory:
    """Factory returning a HuggingFaceLoRATrainerFixture with sensible defaults.

    Override any constructor arg via keyword, e.g. ``make_trainer(description="x")``.
    Defaults to the shared parseable ``config_path``.
    """

    def _make(**overrides: Any) -> HuggingFaceLoRATrainerFixture:
        kwargs: dict[str, Any] = {
            "schema": SchemaFixture,
            "prompt_builder": PromptBuilderFixture(),
            "training_batch_names": ["bar"],
            "config_path": config_path,
            "aws_config": {"bucket": "qux", "region": "quux", "role": "corge"},
            "model_name": "foo",
            "description": "foo",
            "instance_type": "foo.bar1.2baz",
            "instance_count": 1,
            "transformers_version": "1.23",
            "pytorch_version": "1.2",
            "py_version": "foo123",
        }
        kwargs.update(overrides)
        return HuggingFaceLoRATrainerFixture(**kwargs)

    return _make


@pytest.fixture
def make_mlx_trainer(config_path: str) -> MLXTrainerFactory:
    """Factory returning an MLXLoRATrainer with sensible defaults.

    Override any constructor arg via keyword, e.g. ``make_mlx_trainer(quantize="q4")``.
    """

    def _make(**overrides: Any) -> MLXLoRATrainer:
        kwargs: dict[str, Any] = {
            "schema": SchemaFixture,
            "prompt_builder": PromptBuilderFixture(),
            "training_batch_names": ["bar"],
            "config_path": config_path,
            "aws_config": {"bucket": "qux", "region": "quux", "role": "corge"},
            "model_name": "foo",
            "description": "foo",
            "work_dir": "data/finetune/models",
        }
        kwargs.update(overrides)
        return MLXLoRATrainer(**kwargs)

    return _make


@pytest.fixture
def make_base_trainer(config_path: str) -> BaseTrainerFactory:
    """Factory returning a LoRATrainerFixture with sensible defaults.

    Override any constructor arg via keyword, e.g. ``make_base_trainer(model_name="x")``.
    """

    def _make(**overrides: Any) -> LoRATrainerFixture:
        kwargs: dict[str, Any] = {
            "schema": SchemaFixture,
            "prompt_builder": PromptBuilderFixture(),
            "training_batch_names": ["bar"],
            "config_path": config_path,
            "aws_config": {"bucket": "qux", "region": "quux", "role": "corge"},
            "model_name": "foo",
            "description": "foo",
        }
        kwargs.update(overrides)
        return LoRATrainerFixture(**kwargs)

    return _make


@pytest.fixture(autouse=True)
def base_model_records(mocker: MockerFixture) -> MagicMock:
    return mocker.patch.object(
        LoRATrainer,
        "_load_base_model_records",
        return_value=BaseModelRecords(models={"baz": "qux"}),
    )


@pytest.fixture
def fetched_base_model(mocker: MockerFixture) -> MagicMock:
    return mocker.patch.object(
        LoRATrainer, "_fetch_base_model", return_value="/foo/baz"
    )
