import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from mesa_types.base_model import BaseModelReport
from pytest_mock import MockerFixture

from basemodelchecker_runner.__main__ import run


@dataclass
class RunMocks:
    check: MagicMock
    record: MagicMock


@pytest.fixture
def run_mocks(mocker: MockerFixture) -> RunMocks:
    return RunMocks(
        check=mocker.patch("basemodelchecker_runner.__main__.BaseModelChecker.check"),
        record=mocker.patch("basemodelchecker_runner.__main__.BaseModelChecker.record"),
    )


@pytest.fixture
def check_arguments(tmp_path: Path) -> list[str]:
    return [
        "mesa-build-check-base-model",
        "check",
        "--folder",
        "/foo",
        "--repo-id",
        "bar/baz",
        "--revision",
        "qux",
        "--report",
        str(tmp_path / "report.json"),
    ]


@pytest.mark.integration
class TestRun:
    def test_run_check_without_findings_writes_report(
        self,
        run_mocks: RunMocks,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        check_arguments: list[str],
    ) -> None:
        report: BaseModelReport = BaseModelReport(
            repo_id="bar/baz", revision="qux", findings=[]
        )
        run_mocks.check.return_value = report
        monkeypatch.setattr(sys, "argv", check_arguments)

        run()

        run_mocks.check.assert_called_once_with(Path("/foo"), "bar/baz", "qux")
        assert (
            BaseModelReport.model_validate_json((tmp_path / "report.json").read_text())
            == report
        )

    def test_run_check_with_findings_writes_report_and_exits(
        self,
        run_mocks: RunMocks,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        check_arguments: list[str],
    ) -> None:
        report: BaseModelReport = BaseModelReport(
            repo_id="bar/baz", revision="qux", findings=["quux"]
        )
        run_mocks.check.return_value = report
        monkeypatch.setattr(sys, "argv", check_arguments)

        with pytest.raises(SystemExit, match="bar/baz has findings"):
            run()
        assert (
            BaseModelReport.model_validate_json((tmp_path / "report.json").read_text())
            == report
        )

    def test_run_record_records_report(
        self, run_mocks: RunMocks, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        report: BaseModelReport = BaseModelReport(
            repo_id="bar/baz", revision="qux", findings=[]
        )
        (tmp_path / "report.json").write_text(report.model_dump_json())
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mesa-build-check-base-model",
                "record",
                "--report",
                str(tmp_path / "report.json"),
                "--records-file",
                "/corge.yaml",
            ],
        )

        run()

        run_mocks.record.assert_called_once_with(report, Path("/corge.yaml"))
