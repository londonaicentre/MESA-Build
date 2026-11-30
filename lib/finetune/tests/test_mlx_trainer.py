import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest
import yaml
from pytest_mock import MockerFixture

from conftest import MLXTrainerFactory
from finetune.config import FinetuneConfig
from finetune.mlx_trainer import MLXLoRATrainer
from finetune.trainer import LoRATrainer


@pytest.fixture(autouse=True)
def install_schema_package_mock(mocker: MockerFixture) -> MagicMock:
    return mocker.patch("finetune.trainer.SchemaResolver.install_schema_package")


def _patch_job_id_datetime(mocker: MockerFixture) -> MagicMock:
    mock_datetime: MagicMock = mocker.patch("finetune.trainer.datetime")
    mock_datetime.now.return_value.strftime.return_value = "20260101-120000"
    return mock_datetime


@dataclass
class PrepareDataMocks:
    training_data_handler: MagicMock
    path: MagicMock
    logger: MagicMock


@dataclass
class WriteConfigMocks:
    to_mlx_config: MagicMock
    yaml: MagicMock


@dataclass
class RunMocks:
    prepare_data: MagicMock
    write_config: MagicMock
    train: MagicMock
    print: MagicMock


@dataclass
class FuseModelMocks:
    path: MagicMock
    fuse: MagicMock
    convert: MagicMock


@dataclass
class PublishMocks:
    _upload_model_folder: MagicMock
    _archive_and_upload: MagicMock


@dataclass
class PostProcessMocks:
    fuse_model: MagicMock
    publish: MagicMock


@dataclass
class TrainMocks:
    subprocess_run: MagicMock
    latest_checkpoint: MagicMock
    inject_resume: MagicMock
    logger: MagicMock


@pytest.fixture
def subprocess_run(mocker: MockerFixture) -> MagicMock:
    return mocker.patch("finetune.mlx_trainer.subprocess.run")


@pytest.fixture
def prepare_data_mocks(mocker: MockerFixture) -> PrepareDataMocks:
    mock_path: MagicMock = mocker.patch("finetune.mlx_trainer.Path")
    train_jsonl: MagicMock = mock_path.return_value.__truediv__.return_value
    # train_jsonl.read_text() -> three non-empty lines; absent by default so the
    # idempotency guard falls through to a real S3 prepare
    train_jsonl.read_text.return_value = "a\nb\nc\n"
    train_jsonl.exists.return_value = False
    return PrepareDataMocks(
        mocker.patch("finetune.trainer.TrainingDataHandler.prepare"),
        mock_path,
        mocker.patch("finetune.mlx_trainer.logger"),
    )


@pytest.fixture
def write_config_mocks(mocker: MockerFixture) -> WriteConfigMocks:
    # Real filesystem writes happen under tmp_path (the test passes work_dir=tmp_path),
    # so only the translator and the YAML dump are mocked.
    return WriteConfigMocks(
        mocker.patch.object(
            FinetuneConfig, "to_mlx_config", return_value={"model": "baz"}
        ),
        mocker.patch("finetune.mlx_trainer.yaml.safe_dump"),
    )


@pytest.fixture
def run_mocks(mocker: MockerFixture) -> RunMocks:
    return RunMocks(
        mocker.patch.object(
            MLXLoRATrainer, "prepare_data", return_value="data/finetune/models/foo/data"
        ),
        mocker.patch.object(
            MLXLoRATrainer, "_write_config", return_value="resolved.yaml"
        ),
        mocker.patch.object(MLXLoRATrainer, "train"),
        mocker.patch("builtins.print"),
    )


@pytest.fixture
def fuse_model_mocks(mocker: MockerFixture) -> FuseModelMocks:
    return FuseModelMocks(
        mocker.patch("finetune.mlx_trainer.Path"),
        mocker.patch.object(MLXLoRATrainer, "fuse", return_value=True),
        mocker.patch.object(MLXLoRATrainer, "convert", return_value=True),
    )


@pytest.fixture
def publish_mocks(mocker: MockerFixture) -> PublishMocks:
    return PublishMocks(
        mocker.patch.object(LoRATrainer, "_upload_model_folder"),
        mocker.patch.object(LoRATrainer, "_archive_and_upload"),
    )


@pytest.fixture
def post_process_mocks(mocker: MockerFixture) -> PostProcessMocks:
    return PostProcessMocks(
        mocker.patch.object(MLXLoRATrainer, "fuse_model"),
        mocker.patch.object(MLXLoRATrainer, "publish"),
    )


@pytest.fixture
def train_mocks(mocker: MockerFixture) -> TrainMocks:
    return TrainMocks(
        mocker.patch("finetune.mlx_trainer.subprocess.run"),
        mocker.patch.object(MLXLoRATrainer, "_latest_checkpoint"),
        mocker.patch.object(MLXLoRATrainer, "_inject_resume"),
        mocker.patch("finetune.mlx_trainer.logger"),
    )


@pytest.fixture
def model_card() -> MagicMock:
    mock: MagicMock = MagicMock()
    mock.model_name = "foo"
    mock.major = 1
    mock.minor = 2
    mock.patch = 3
    return mock


class TestConstructor:
    # __init__ side effects: job_id, the derived local work paths, base_model from config, and
    # num_samples starting unset (it is filled in by prepare_data). datetime mocked for job_id.
    def test_init_sets_job_id(
        self, mocker: MockerFixture, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        _patch_job_id_datetime(mocker)
        assert make_mlx_trainer(description="grault").job_id == "20260101-120000-grault"

    def test_init_sets_local_paths(
        self, mocker: MockerFixture, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        _patch_job_id_datetime(mocker)
        trainer: MLXLoRATrainer = make_mlx_trainer(
            model_name="foo", description="bar", work_dir="work"
        )
        folder = "work/foo/20260101-120000-bar"
        assert trainer.model_folder == folder
        assert trainer.data_dir == f"{folder}/data"
        assert trainer.adapter_dir == f"{folder}/adapter"
        assert trainer.target_dir == f"{folder}/target"
        assert trainer.mlx_dir == f"{folder}/mlx"
        assert trainer.resolved_config_path == f"{folder}/mlx_lora_config.resolved.yaml"

    def test_restore_runtime_recomputes_paths_with_saved_job_id(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        original: MLXLoRATrainer = make_mlx_trainer(model_name="foo", work_dir="work")
        rebuilt: MLXLoRATrainer = MLXLoRATrainer.from_json(original.to_json())
        assert rebuilt.job_id == original.job_id
        assert rebuilt.model_folder == f"work/foo/{original.job_id}"

    def test_init_loads_base_model_from_config(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        assert make_mlx_trainer().base_model == "baz"

    def test_init_num_samples_unset(self, make_mlx_trainer: MLXTrainerFactory) -> None:
        assert make_mlx_trainer().num_samples is None


class TestPrepareData:
    # Delegates to TrainingDataHandler.prepare, records num_samples from the line count, and
    # returns the local data dir. TrainingDataHandler/Path/line-count mocked.
    @pytest.mark.usefixtures("fetched_base_model")
    def test_calls_training_data_handler_prepare(
        self, prepare_data_mocks: PrepareDataMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(
            training_batch_names=["batch-a"],
            aws_config={"bucket": "foo-bar", "region": "foo-bar-1", "role": "x"},
            description="foo",
            work_dir="work",
        )
        trainer.prepare_data()
        prepare_data_mocks.training_data_handler.assert_called_once_with(
            schema=trainer.schema,
            prompt_builder=trainer.prompt_builder,
            training_batch_names=["batch-a"],
            base_model="/foo/baz",
            max_seq_length=2048,
            bucket="foo-bar",
            s3_prefix="trainingdata",
            output_file=str(
                prepare_data_mocks.path.return_value.__truediv__.return_value
            ),
            region="foo-bar-1",
            shuffle=True,
        )

    @pytest.mark.usefixtures("fetched_base_model")
    def test_sets_num_samples_from_line_count(
        self, prepare_data_mocks: PrepareDataMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer()
        trainer.prepare_data()
        assert trainer.num_samples == 3

    @pytest.mark.usefixtures("fetched_base_model")
    def test_returns_data_dir(
        self, prepare_data_mocks: PrepareDataMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(description="foo", work_dir="work")
        assert trainer.prepare_data() == trainer.data_dir

    def test_existing_data_skips_prepare(
        self, prepare_data_mocks: PrepareDataMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        prepare_data_mocks.path.return_value.__truediv__.return_value.exists.return_value = True
        make_mlx_trainer().prepare_data()
        prepare_data_mocks.training_data_handler.assert_not_called()


class TestWriteConfig:
    # _write_config requires num_samples (else raises), injects the data/adapter paths into the
    # resolved config, and returns its path. to_mlx_config/yaml mocked; uses tmp_path for writes.
    def test_raises_when_num_samples_unset(
        self, write_config_mocks: WriteConfigMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer()
        with pytest.raises(ValueError, match="prepare_data must run before"):
            trainer._write_config("data/dir")

    @pytest.mark.usefixtures("fetched_base_model")
    def test_injects_data_and_adapter_path(
        self,
        tmp_path: Path,
        write_config_mocks: WriteConfigMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(
            description="foo", work_dir=str(tmp_path)
        )
        trainer.num_samples = 5
        trainer._write_config(f"{tmp_path}/foo/data")
        write_config_mocks.to_mlx_config.assert_called_once_with(5)
        dumped = write_config_mocks.yaml.call_args[0][0]
        assert dumped["model"] == "/foo/baz"
        assert dumped["data"] == f"{tmp_path}/foo/data"
        assert dumped["adapter_path"] == trainer.adapter_dir

    @pytest.mark.usefixtures("fetched_base_model")
    def test_returns_resolved_config_path(
        self,
        tmp_path: Path,
        write_config_mocks: WriteConfigMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(
            description="foo", work_dir=str(tmp_path)
        )
        trainer.num_samples = 5
        assert (
            trainer._write_config(f"{tmp_path}/foo/data")
            == trainer.resolved_config_path
        )


def _write_resolved_config(
    tmp_path: Path, iters: int = 1000, lr_schedule: dict[str, object] | None = None
) -> str:
    config: dict[str, object] = {"iters": iters}
    if lr_schedule is not None:
        config["lr_schedule"] = lr_schedule
    path = tmp_path / "resolved.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


class TestTrain:
    # train() shells out to `mlx_lm.lora --config <path>`, retrying only a SIGABRT (GPU victim) from the latest checkpoint. subprocess.run / checkpoint / inject mocked.
    def test_success_calls_subprocess_once(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(tmp_path)
        train_mocks.subprocess_run.return_value = MagicMock(returncode=0)
        make_mlx_trainer().train(config)
        train_mocks.subprocess_run.assert_called_once_with(
            ["mlx_lm.lora", "--config", config]
        )
        train_mocks.inject_resume.assert_not_called()

    @staticmethod
    def _returncodes(*codes: int) -> list[MagicMock]:
        return [MagicMock(returncode=code) for code in codes]

    def test_sigabrt_retries_from_checkpoint(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(tmp_path, 1000)
        train_mocks.latest_checkpoint.return_value = (
            Path("0000100_adapters.safetensors"),
            100,
        )
        train_mocks.subprocess_run.side_effect = TestTrain._returncodes(
            -signal.SIGABRT, 0
        )
        make_mlx_trainer().train(config)
        train_mocks.inject_resume.assert_called_once_with(
            config, Path("0000100_adapters.safetensors"), 100, 900
        )
        assert train_mocks.subprocess_run.call_count == 2

    def test_second_sigabrt_passes_local_not_cumulative_completed(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(tmp_path, 1000)
        train_mocks.latest_checkpoint.side_effect = [
            (Path("0000100_adapters.safetensors"), 100),
            (Path("0000050_adapters.safetensors"), 50),
        ]
        train_mocks.subprocess_run.side_effect = TestTrain._returncodes(
            -signal.SIGABRT, -signal.SIGABRT, 0
        )
        make_mlx_trainer().train(config, max_retries=3)
        assert train_mocks.inject_resume.call_args_list == [
            call(config, Path("0000100_adapters.safetensors"), 100, 900),
            call(config, Path("0000050_adapters.safetensors"), 50, 850),
        ]

    def test_non_sigabrt_does_not_retry(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        train_mocks.latest_checkpoint.return_value = (
            Path("0000100_adapters.safetensors"),
            100,
        )
        train_mocks.subprocess_run.return_value = MagicMock(returncode=1)
        with pytest.raises(subprocess.CalledProcessError):
            make_mlx_trainer().train(_write_resolved_config(tmp_path))
        train_mocks.inject_resume.assert_not_called()

    def test_sigabrt_without_checkpoint_raises(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        train_mocks.latest_checkpoint.return_value = None
        train_mocks.subprocess_run.return_value = MagicMock(returncode=-signal.SIGABRT)
        with pytest.raises(subprocess.CalledProcessError):
            make_mlx_trainer().train(_write_resolved_config(tmp_path))

    def test_exhausts_retries_and_raises(
        self,
        tmp_path: Path,
        train_mocks: TrainMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        train_mocks.latest_checkpoint.return_value = (
            Path("0000100_adapters.safetensors"),
            100,
        )
        train_mocks.subprocess_run.return_value = MagicMock(returncode=-signal.SIGABRT)
        with pytest.raises(subprocess.CalledProcessError):
            make_mlx_trainer().train(_write_resolved_config(tmp_path), max_retries=2)
        assert train_mocks.subprocess_run.call_count == 2


@pytest.mark.integration
class TestHasAdapter:
    @pytest.fixture
    def trainer(
        self, tmp_path: Path, make_mlx_trainer: MLXTrainerFactory
    ) -> MLXLoRATrainer:
        trainer: MLXLoRATrainer = make_mlx_trainer(work_dir=str(tmp_path))
        Path(trainer.adapter_dir).mkdir(parents=True)
        return trainer

    def test_has_adapter_no_adapter_returns_false(
        self, trainer: MLXLoRATrainer
    ) -> None:
        (Path(trainer.adapter_dir) / "adapter_config.json").touch()
        assert not trainer.has_adapter()

    def test_has_adapter_missing_folder_returns_false(
        self, make_mlx_trainer: MLXTrainerFactory, tmp_path: Path
    ) -> None:
        assert not make_mlx_trainer(work_dir=str(tmp_path)).has_adapter()

    @pytest.mark.parametrize(
        "name", ["adapters.safetensors", "0000100_adapters.safetensors"]
    )
    def test_has_adapter_final_or_checkpoint_returns_true(
        self, trainer: MLXLoRATrainer, name: str
    ) -> None:
        (Path(trainer.adapter_dir) / name).touch()
        assert trainer.has_adapter()


class TestLatestCheckpoint:
    @pytest.fixture
    def trainer(
        self, tmp_path: Path, make_mlx_trainer: MLXTrainerFactory
    ) -> MLXLoRATrainer:
        trainer: MLXLoRATrainer = make_mlx_trainer(work_dir=str(tmp_path))
        Path(trainer.adapter_dir).mkdir(parents=True)
        return trainer

    def test_none_when_no_checkpoints(self, trainer: MLXLoRATrainer) -> None:
        assert trainer._latest_checkpoint() is None

    def test_picks_newest_by_mtime(self, trainer: MLXLoRATrainer) -> None:
        older = Path(trainer.adapter_dir) / "0012800_adapters.safetensors"
        newer = Path(trainer.adapter_dir) / "0000100_adapters.safetensors"
        older.write_text("x")
        os.utime(older, (1000, 1000))
        newer.write_text("x")
        os.utime(newer, (2000, 2000))
        assert trainer._latest_checkpoint() == (newer, 100)

    def test_ignores_unnumbered_final_adapter(self, trainer: MLXLoRATrainer) -> None:
        (Path(trainer.adapter_dir) / "adapters.safetensors").write_text("x")
        assert trainer._latest_checkpoint() is None


class TestInjectResume:
    @pytest.fixture
    def version_mock(self, mocker: MockerFixture) -> MagicMock:
        return mocker.patch(
            "finetune.mlx_trainer.version",
            return_value=MLXLoRATrainer.MLX_LM_VALIDATED_VERSION,
        )

    def test_writes_resume_file_and_iters(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(tmp_path, 1000)
        make_mlx_trainer()._inject_resume(
            config, Path("0000100_adapters.safetensors"), 100, 900
        )
        written = yaml.safe_load(Path(config).read_text())
        assert written["resume_adapter_file"] == "0000100_adapters.safetensors"
        assert written["iters"] == 900

    def test_version_mismatch_raises(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        version_mock.return_value = "0.99.0"
        with pytest.raises(RuntimeError, match="resume validated for mlx-lm"):
            make_mlx_trainer()._inject_resume(
                _write_resolved_config(tmp_path),
                Path("0000100_adapters.safetensors"),
                100,
                900,
            )

    def test_unsupported_schedule_name_raises(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(
            tmp_path, 1000, {"name": "exponential_decay", "arguments": [2e-4, 0.9]}
        )
        with pytest.raises(ValueError, match="only supports continuing a cosine_decay"):
            make_mlx_trainer()._inject_resume(
                config, Path("0000100_adapters.safetensors"), 100, 900
            )

    def test_no_schedule_untouched(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(tmp_path, 1000)
        make_mlx_trainer()._inject_resume(
            config, Path("0000100_adapters.safetensors"), 100, 900
        )
        assert "lr_schedule" not in yaml.safe_load(Path(config).read_text())

    def test_resume_mid_warmup_continues_same_ramp(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(
            tmp_path,
            1000,
            {"name": "cosine_decay", "arguments": [2e-4, 1000], "warmup": 50},
        )
        make_mlx_trainer()._inject_resume(
            config, Path("0000020_adapters.safetensors"), 20, 980
        )
        schedule = yaml.safe_load(Path(config).read_text())["lr_schedule"]
        assert schedule["warmup"] == 30
        assert schedule["warmup_init"] == pytest.approx(20 / 50 * 2e-4)
        assert schedule["arguments"] == [2e-4, 1000, 0.0]

    def test_resume_mid_decay_seeds_fresh_cosine_to_remaining_iters(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(
            tmp_path,
            1000,
            {"name": "cosine_decay", "arguments": [2e-4, 1000]},
        )
        make_mlx_trainer()._inject_resume(
            config, Path("0000500_adapters.safetensors"), 500, 500
        )
        schedule = yaml.safe_load(Path(config).read_text())["lr_schedule"]
        expected_seed = 0.5 * (1 + 0) * 2e-4
        assert schedule["arguments"] == pytest.approx([expected_seed, 500, 0.0])
        assert "warmup" not in schedule

    def test_resume_respects_grad_accumulation_steps(
        self,
        tmp_path: Path,
        version_mock: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        config = _write_resolved_config(
            tmp_path,
            800,
            {"name": "cosine_decay", "arguments": [2e-4, 1000], "warmup": 50},
        )
        config_data = yaml.safe_load(Path(config).read_text())
        config_data["grad_accumulation_steps"] = 4
        Path(config).write_text(yaml.safe_dump(config_data))
        make_mlx_trainer()._inject_resume(
            config, Path("0000200_adapters.safetensors"), 200, 600
        )
        schedule = yaml.safe_load(Path(config).read_text())["lr_schedule"]
        assert schedule["warmup"] == 0
        assert schedule["warmup_init"] == pytest.approx(2e-4)


class TestResumeTrain:
    def test_injects_then_trains(
        self, tmp_path: Path, mocker: MockerFixture, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        config = _write_resolved_config(tmp_path, 15000)
        mocker.patch.object(
            MLXLoRATrainer,
            "_latest_checkpoint",
            return_value=(Path("0012800_adapters.safetensors"), 12800),
        )
        inject: MagicMock = mocker.patch.object(MLXLoRATrainer, "_inject_resume")
        train: MagicMock = mocker.patch.object(MLXLoRATrainer, "train")
        make_mlx_trainer().resume_train(config)
        # remaining iters = original (15000) - completed (12800)
        inject.assert_called_once_with(
            config, Path("0012800_adapters.safetensors"), 12800, 2200
        )
        train.assert_called_once_with(config)

    def test_no_checkpoint_raises(
        self, mocker: MockerFixture, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        mocker.patch.object(MLXLoRATrainer, "_latest_checkpoint", return_value=None)
        with pytest.raises(ValueError, match="no checkpoint to resume from"):
            make_mlx_trainer().resume_train("c.yaml")


class TestCleanup:
    def test_removes_model_folder(
        self, mocker: MockerFixture, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        rmtree: MagicMock = mocker.patch("finetune.mlx_trainer.shutil.rmtree")
        trainer: MLXLoRATrainer = make_mlx_trainer()
        trainer.cleanup()
        rmtree.assert_called_once_with(trainer.model_folder, ignore_errors=True)


class TestRun:
    # Orchestration: run() chains prepare_data -> _write_config -> train and returns the job_id.
    # The three steps mocked; datetime mocked for the job_id assertion.
    def test_orchestrates_prepare_write_train(
        self, run_mocks: RunMocks, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        make_mlx_trainer().run()
        run_mocks.prepare_data.assert_called_once()
        run_mocks.write_config.assert_called_once_with("data/finetune/models/foo/data")
        run_mocks.train.assert_called_once_with("resolved.yaml")

    def test_returns_job_id(
        self,
        mocker: MockerFixture,
        run_mocks: RunMocks,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        _patch_job_id_datetime(mocker)
        trainer: MLXLoRATrainer = make_mlx_trainer(description="foo")
        assert trainer.run() == "20260101-120000-foo"


class TestFuse:
    # Two branches: an already-fused target short-circuits without shelling out; otherwise fuse()
    # runs `mlx_lm.fuse` with the right args. Path.exists and subprocess.run mocked.
    def test_existing_model_returns_true_without_subprocess(
        self,
        subprocess_run: MagicMock,
        mocker: MockerFixture,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        mocker.patch("finetune.mlx_trainer.Path.exists", return_value=True)
        assert make_mlx_trainer().fuse("target")
        subprocess_run.assert_not_called()

    @pytest.mark.usefixtures("fetched_base_model")
    def test_calls_mlx_lm_fuse(
        self,
        subprocess_run: MagicMock,
        mocker: MockerFixture,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        mocker.patch("finetune.mlx_trainer.Path.exists", return_value=False)
        trainer: MLXLoRATrainer = make_mlx_trainer(description="foo", work_dir="work")
        trainer.fuse("target")
        subprocess_run.assert_called_once_with(
            [
                "mlx_lm.fuse",
                "--model",
                "/foo/baz",
                "--adapter-path",
                trainer.adapter_dir,
                "--save-path",
                "target",
            ],
            check=True,
        )


class TestConvert:
    # quantize branch: convert() omits the -q flag when quantize is None, appends it otherwise.
    # subprocess.run mocked.
    def test_without_quantize(
        self, subprocess_run: MagicMock, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        make_mlx_trainer(quantize=None).convert("target", "mlx")
        subprocess_run.assert_called_once_with(
            ["mlx_lm.convert", "--hf-path", "target", "--mlx-path", "mlx"], check=True
        )

    def test_with_quantize_appends_flag(
        self, subprocess_run: MagicMock, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        make_mlx_trainer(quantize="q4").convert("target", "mlx")
        subprocess_run.assert_called_once_with(
            ["mlx_lm.convert", "--hf-path", "target", "--mlx-path", "mlx", "-q", "q4"],
            check=True,
        )


class TestSerialise:
    def test_to_dict_extends_with_mlx_fields(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(work_dir="work", quantize="q4")
        trainer.num_samples = 7
        data = trainer.to_dict()
        assert data["work_dir"] == "work"
        assert data["quantize"] == "q4"
        assert data["num_samples"] == 7

    def test_from_json_round_trips_mlx_fields(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        rebuilt: MLXLoRATrainer = MLXLoRATrainer.from_json(
            make_mlx_trainer(
                description="bar", work_dir="work", quantize="q8"
            ).to_json()
        )
        assert rebuilt.work_dir == "work"
        assert rebuilt.quantize == "q8"
        assert rebuilt.model_folder == f"work/foo/{rebuilt.job_id}"
        assert rebuilt.adapter_dir == f"work/foo/{rebuilt.job_id}/adapter"

    def test_from_json_restores_num_samples(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer()
        trainer.num_samples = 42
        assert MLXLoRATrainer.from_json(trainer.to_json()).num_samples == 42

    def test_from_json_round_trips_none_fields(
        self, make_mlx_trainer: MLXTrainerFactory
    ) -> None:
        rebuilt: MLXLoRATrainer = MLXLoRATrainer.from_json(
            make_mlx_trainer(quantize=None).to_json()
        )
        assert rebuilt.quantize is None
        assert rebuilt.num_samples is None


class TestFuseModel:
    def test_fuse_model_fused_returns_target_folder(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        assert make_mlx_trainer().fuse_model(model_card) == str(
            fuse_model_mocks.path.return_value
        )
        fuse_model_mocks.fuse.assert_called_once_with(
            str(fuse_model_mocks.path.return_value)
        )

    def test_fuse_model_fused_writes_model_card(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        make_mlx_trainer().fuse_model(model_card)
        fuse_model_mocks.path.return_value.__truediv__.assert_called_once_with(
            "model_card.yml"
        )
        fuse_model_mocks.path.return_value.__truediv__.return_value.write_bytes.assert_called_once_with(
            model_card.to_yaml_bytes.return_value
        )

    def test_fuse_model_fuse_fails_raises_value_error(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        fuse_model_mocks.fuse.return_value = False
        with pytest.raises(ValueError, match="fusing with base model failed"):
            make_mlx_trainer().fuse_model(model_card)

    def test_fuse_model_no_quantize_does_not_convert(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        make_mlx_trainer(quantize=None).fuse_model(model_card)
        fuse_model_mocks.convert.assert_not_called()

    def test_fuse_model_quantize_calls_convert(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        make_mlx_trainer(quantize="q4").fuse_model(model_card)
        fuse_model_mocks.convert.assert_called_once()

    def test_fuse_model_convert_fails_raises_value_error(
        self,
        fuse_model_mocks: FuseModelMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        fuse_model_mocks.convert.return_value = False
        with pytest.raises(ValueError, match="converting to MLX format failed"):
            make_mlx_trainer(quantize="q4").fuse_model(model_card)


class TestPublish:
    def test_publish_default_uploads_target_folder(
        self,
        publish_mocks: PublishMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer()
        trainer.publish(model_card)
        publish_mocks._upload_model_folder.assert_called_once_with(
            trainer.target_dir, model_card
        )
        publish_mocks._archive_and_upload.assert_not_called()

    def test_publish_push_public_calls_archive_and_upload(
        self,
        publish_mocks: PublishMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        trainer: MLXLoRATrainer = make_mlx_trainer(
            model_name="grault",
            aws_config={"bucket": "baz", "region": "qux", "role": "x"},
        )
        trainer.publish(model_card, True)
        publish_mocks._archive_and_upload.assert_called_once_with(
            "qux",
            Path(trainer.target_dir),
            "grault",
            model_card.model_identifier,
            model_card.to_yaml_bytes.return_value,
            "aicentre-nlpteam-mesa-public",
            False,
        )


class TestPostProcess:
    def test_post_process_model_card_fuses_then_publishes(
        self,
        post_process_mocks: PostProcessMocks,
        model_card: MagicMock,
        make_mlx_trainer: MLXTrainerFactory,
    ) -> None:
        manager: MagicMock = MagicMock()
        manager.attach_mock(post_process_mocks.fuse_model, "fuse_model")
        manager.attach_mock(post_process_mocks.publish, "publish")
        make_mlx_trainer().post_process(model_card, True)
        assert manager.mock_calls == [
            call.fuse_model(model_card),
            call.publish(model_card, True),
        ]
