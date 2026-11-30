"""
mlx_trainer.py

Orchestrate LoRA fine-tuning locally on Apple Silicon using the mlx_lm CLIs.
"""

import logging
import math
import re
import shutil
import signal
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from mesa_types.model_card import ModelCard
from pydantic import BaseModel

from finetune.config import FinetuneConfig
from finetune.trainer import LoRATrainer
from utils.prompt import BasePromptBuilder

logger = logging.getLogger(__name__)


class MLXLoRATrainer(LoRATrainer):
    """Orchestrate LoRA fine-tuning locally on Apple Silicon using mlx_lm.

    Args:
        schema: Pydantic schema class for validation.
        prompt_builder: Prompt builder instance.
        training_batch_names: List of S3 training batch folder names.
        config_path: Path to the neutral ``config.yaml`` holding training parameters.
        aws_config: AWS configuration dict with ``bucket``, ``region``, ``role``
            (``role`` is unused for local training).
        model_name: Model name used for the model card and the uploaded archive.
        description: Job description, used for naming and the working directory.
        work_dir: Local working/output root. Defaults to ``data/finetune/models``.
        quantize: Optional MLX quantisation for ``convert`` (``None`` | ``"q4"`` | ``"q8"``).
        config: Pre-loaded config, bypassing ``config_path``. Used when rebuilding a
            trainer from a serialised spec; defaults to loading ``config_path``.

    Attributes:
        MLX_LM_VALIDATED_VERSION (str): The mlx_lm version whose checkpoint/iters
            semantics the resume logic is validated against. ``_inject_resume``
            fails fast on a mismatch, since another version could invalidate the
            iters arithmetic.
        CHECKPOINT_PATTERN (re.Pattern[str]): Matches mlx_lm's periodic checkpoint
            filenames ``{it:07d}_adapters.safetensors`` and captures the iteration
            count; the unnumbered final ``adapters.safetensors`` is excluded.
    """

    MLX_LM_VALIDATED_VERSION = "0.31.3"
    CHECKPOINT_PATTERN = re.compile(r"^(\d+)_adapters\.safetensors$")

    def __init__(
        self,
        schema: type[BaseModel],
        prompt_builder: BasePromptBuilder,
        training_batch_names: list[str],
        config_path: str,
        aws_config: dict[str, str],
        model_name: str,
        description: str,
        work_dir: str = "data/finetune/models",
        quantize: str | None = None,
        config: FinetuneConfig | None = None,
    ):
        super().__init__(
            schema,
            prompt_builder,
            training_batch_names,
            config_path,
            aws_config,
            model_name,
            description,
            config,
        )
        self.work_dir = work_dir
        self.quantize = quantize
        self._resolve_paths()

        # neutral config (loaded by the base) drives training; iters derives from
        # num_samples at _write_config time
        self.num_samples: int | None = None

    def _resolve_paths(self) -> None:
        # local working paths under {work_dir}/{model_name}/{job_id}/
        self.model_folder = f"{self.work_dir}/{self.model_name}/{self.job_id}"
        self.data_dir = f"{self.model_folder}/data"
        self.adapter_dir = f"{self.model_folder}/adapter"
        self.target_dir = f"{self.model_folder}/target"
        self.mlx_dir = f"{self.model_folder}/mlx"
        self.resolved_config_path = f"{self.model_folder}/mlx_lora_config.resolved.yaml"

    def to_dict(self) -> dict[str, Any]:
        """Serialise the trainer's state, extending the base with MLX fields.

        Returns:
            dict[str, Any]: The trainer state, ready for ``json.dumps``.

        """
        return {
            **super().to_dict(),
            "work_dir": self.work_dir,
            "quantize": self.quantize,
            "num_samples": self.num_samples,
        }

    @classmethod
    def _constructor_kwargs(cls, data: dict[str, Any]) -> dict[str, Any]:
        return {
            **super()._constructor_kwargs(data),
            "work_dir": data["work_dir"],
            "quantize": data["quantize"],
        }

    def _restore_runtime(self, data: dict[str, Any]) -> None:
        super()._restore_runtime(data)
        self.num_samples = data["num_samples"]
        self._resolve_paths()

    def prepare_data(self) -> str:
        """Prepare training data into a local directory for mlx_lm.

        Returns:
            Path to the local data directory.
        """
        logger.info(f"Preparing training data for job: {self.job_id}")

        data_path = Path(self.data_dir)
        data_path.mkdir(parents=True, exist_ok=True)

        train_jsonl = data_path / "train.jsonl"
        if not train_jsonl.exists():
            self._prepare_training_data(str(train_jsonl))

        # mlx trains by iters (derived from sample count); count non-empty lines
        self.num_samples = sum(
            1 for line in train_jsonl.read_text().splitlines() if line.strip()
        )

        logger.info(f"Prepared {self.num_samples} training samples in: {self.data_dir}")
        return self.data_dir

    def _write_config(self, data_dir: str) -> str:
        """Write a resolved mlx_lm config for this run.

        Args:
            data_dir: The prepared training-data directory.

        Returns:
            Path to the resolved config file.
        """
        if self.num_samples is None:
            raise ValueError(
                "prepare_data must run before _write_config (num_samples unset)"
            )
        config = self.config.to_mlx_config(self.num_samples)
        config["model"] = self._fetch_base_model()
        config["data"] = data_dir
        config["adapter_path"] = self.adapter_dir

        resolved_path = Path(self.resolved_config_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved_path, "w") as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)

        logger.info(f"Wrote resolved config to: {self.resolved_config_path}")
        return self.resolved_config_path

    def setup(self) -> str:
        """Prepare data and write the resolved config, ready for training.

        Returns:
            Path to the resolved mlx_lm YAML config.
        """
        return self._write_config(self.prepare_data())

    def has_adapter(self) -> bool:
        """Check whether training has saved an adapter, as a checkpoint or the final one.

        Returns:
            bool: True if the adapter folder holds any adapter file.

        """
        return any(Path(self.adapter_dir).glob("*adapters.safetensors"))

    def _latest_checkpoint(self) -> tuple[Path, int] | None:
        # get most recently modified checkpoint file, and extract iteration number from it
        checkpoints = [
            (path, int(match.group(1)))
            for path in Path(self.adapter_dir).glob("*_adapters.safetensors")
            if (match := MLXLoRATrainer.CHECKPOINT_PATTERN.match(path.name))
        ]
        return max(checkpoints, key=lambda item: item[0].stat().st_mtime, default=None)

    @staticmethod
    def _resume_lr_schedule(
        schedule: dict[str, Any],
        grad_accumulation_steps: int,
        completed: int,
        remaining_iters: int,
    ) -> dict[str, Any]:
        """Re-parameterise a cosine_decay (+ warmup) schedule to continue a crashed run.

        Args:
            schedule: The resolved config's current ``lr_schedule`` dict.
            grad_accumulation_steps: From the resolved config, to convert
                ``completed``/``remaining_iters`` (raw training iterations)
                into optimizer-update units.
            completed: Raw training iterations run since ``schedule`` itself
                started counting from step 0
            remaining_iters: Raw training iterations left to run.

        Returns:
            dict[str, Any]: A replacement ``lr_schedule`` dict.

        Raises:
            ValueError: If the schedule isn't the ``cosine_decay`` shape
                ``to_mlx_config`` emits.

        """
        if schedule.get("name") != "cosine_decay":
            raise ValueError(
                "resume only supports continuing a cosine_decay lr_schedule, "
                f"found {schedule.get('name')!r}"
            )
        initial_lr, schedule_steps, *extra_args = schedule["arguments"]
        end = extra_args[0] if extra_args else 0.0
        warmup_steps = schedule.get("warmup", 0)
        # https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/tuner/trainer.py#L255-L259,L322
        update = completed // grad_accumulation_steps

        if warmup_steps and update < warmup_steps + 1:
            # https://github.com/ml-explore/mlx/blob/v0.31.2/python/mlx/optimizers/schedulers.py#L131-L156
            seed = min(update, warmup_steps) * initial_lr / warmup_steps
            return {
                "name": "cosine_decay",
                "arguments": [initial_lr, schedule_steps, end],
                "warmup": warmup_steps - update,
                "warmup_init": seed,
            }

        # https://github.com/ml-explore/mlx/blob/v0.31.2/python/mlx/optimizers/schedulers.py#L91-L126
        local = update - (warmup_steps + 1 if warmup_steps else 0)
        # https://github.com/ml-explore/mlx/blob/v0.31.2/python/mlx/optimizers/schedulers.py#L61-L86
        decay = 0.5 * (
            1 + math.cos(math.pi / schedule_steps * min(local, schedule_steps))
        )
        seed = end + decay * (initial_lr - end)
        remaining_updates = max(1, remaining_iters // grad_accumulation_steps)
        return {"name": "cosine_decay", "arguments": [seed, remaining_updates, end]}

    def _inject_resume(
        self, config_path: str, checkpoint: Path, completed: int, remaining_iters: int
    ) -> None:
        if version("mlx-lm") != self.MLX_LM_VALIDATED_VERSION:
            raise RuntimeError(
                f"resume validated for mlx-lm {self.MLX_LM_VALIDATED_VERSION}, found "
                f"{version('mlx-lm')}; re-verify resume semantics before bumping"
            )
        config = yaml.safe_load(Path(config_path).read_text())
        config["resume_adapter_file"] = str(checkpoint)
        if (schedule := config.get("lr_schedule")) is not None:
            config["lr_schedule"] = self._resume_lr_schedule(
                schedule,
                config.get("grad_accumulation_steps", 1),
                completed,
                remaining_iters,
            )
        config["iters"] = remaining_iters
        Path(config_path).write_text(yaml.safe_dump(config, sort_keys=False))

    def train(self, config_path: str, max_retries: int = 3) -> None:
        """Run mlx_lm LoRA training, retrying transient GPU aborts.

        Args:
            config_path: Path to the resolved mlx_lm YAML config.
            max_retries: Maximum number of attempts. Defaults to 3.

        Raises:
            subprocess.CalledProcessError: If training fails non-transiently or
                retries are exhausted.
        """
        logger.info("Launching mlx_lm.lora training")
        original_iters = yaml.safe_load(Path(config_path).read_text())["iters"]
        completed = 0
        for attempt in range(1, max_retries + 1):
            command = ["mlx_lm.lora", "--config", config_path]
            returncode = subprocess.run(command).returncode
            if returncode == 0:
                logger.info("mlx_lm.lora training complete")
                return
            checkpoint = self._latest_checkpoint()
            if (
                returncode != -signal.SIGABRT
                or checkpoint is None
                or attempt == max_retries
            ):
                raise subprocess.CalledProcessError(returncode, command)
            checkpoint_path, segment = checkpoint
            completed += segment
            logger.warning(
                f"GPU abort (attempt {attempt}/{max_retries}); "
                f"resuming from {checkpoint_path.name}"
            )
            self._inject_resume(
                config_path, checkpoint_path, segment, original_iters - completed
            )

    def resume_train(self, config_path: str) -> None:
        """Continue training a crashed run from its latest checkpoint.

        Args:
            config_path: Path to the resolved mlx_lm YAML config.

        Raises:
            ValueError: If no checkpoint exists to resume from.
        """
        checkpoint = self._latest_checkpoint()
        if checkpoint is None:
            raise ValueError(f"no checkpoint to resume from in {self.adapter_dir}")
        checkpoint_path, completed = checkpoint
        self._inject_resume(
            config_path,
            checkpoint_path,
            completed,
            yaml.safe_load(Path(config_path).read_text())["iters"] - completed,
        )
        self.train(config_path)

    def cleanup(self) -> None:
        """Delete the run's working folder, including all local checkpoints."""
        logger.info(f"Removing working folder: {self.model_folder}")
        shutil.rmtree(self.model_folder, ignore_errors=True)

    def run(self) -> str:
        """Prepare data, write the resolved config, and train.

        Returns:
            The job ID.
        """
        logger.info(f"Starting training job: {self.job_id}")
        self.train(self.setup())
        logger.info(f"Job complete: {self.job_id}")
        return self.job_id

    def fuse(self, target_folder: str) -> bool:
        """Fuse (merge) the LoRA adapter into the base model.

        Args:
            target_folder: Folder to save the fused model to.

        Returns:
            True if fuse successful.
        """
        if Path(f"{target_folder}/model.safetensors").exists():
            return True
        logger.info("Fusing adapter with base model via mlx_lm.fuse")
        subprocess.run(
            [
                "mlx_lm.fuse",
                "--model",
                self._fetch_base_model(),
                "--adapter-path",
                self.adapter_dir,
                "--save-path",
                target_folder,
            ],
            check=True,
        )
        return True

    def convert(self, target_folder: str, mlx_folder: str) -> bool:
        """Optionally convert the fused model to MLX format.

        Args:
            target_folder: Folder containing the fused (HF-format) model.
            mlx_folder: Folder to save the MLX-format model to.

        Returns:
            True if conversion successful.
        """
        logger.info("Converting fused model to MLX format via mlx_lm.convert")
        cmd = [
            "mlx_lm.convert",
            "--hf-path",
            target_folder,
            "--mlx-path",
            mlx_folder,
        ]
        if self.quantize:
            cmd.extend(["-q", self.quantize])
        subprocess.run(cmd, check=True)
        return True

    def fuse_model(self, model_card: ModelCard) -> str:
        """Fuse, optionally convert, and write the model card beside the fused model.

        Args:
            model_card (ModelCard): Model card metadata.

        Returns:
            str: Folder holding the fused model and its model card.

        """
        target_folder = Path(self.target_dir)
        target_folder.mkdir(parents=True, exist_ok=True)
        if not self.fuse(str(target_folder)):
            raise ValueError("fusing with base model failed")
        if self.quantize is not None:
            mlx_folder = Path(self.mlx_dir)
            mlx_folder.mkdir(parents=True, exist_ok=True)
            if not self.convert(str(target_folder), str(mlx_folder)):
                raise ValueError("converting to MLX format failed")
        (target_folder / "model_card.yml").write_bytes(model_card.to_yaml_bytes())
        return str(target_folder)

    def publish(self, model_card: ModelCard, push_public: bool = False) -> None:
        """Upload the fused model to the build bucket.

        Args:
            model_card (ModelCard): Model card metadata.
            push_public (bool): Also upload the public tarball. Defaults to False.

        """
        self._publish(self.target_dir, model_card, push_public)

    def post_process(self, model_card: ModelCard, push_public: bool = False) -> None:
        """Fuse, optionally convert, and upload the fine-tuned model.

        Args:
            model_card (ModelCard): Model card metadata.
            push_public (bool): Also upload the public tarball. Defaults to False.

        """
        self.fuse_model(model_card)
        self.publish(model_card, push_public)
