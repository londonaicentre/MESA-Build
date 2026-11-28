import logging
from pathlib import Path

from mesa_types.base_model import BaseModelReport
from pydantic import BaseModel
from pydantic_settings import BaseSettings, CliApp, CliSubCommand, SettingsConfigDict
from utils.base_model_checker import BaseModelChecker


class Check(BaseModel):
    folder: Path
    repo_id: str
    revision: str
    report: Path

    def cli_cmd(self) -> None:
        """Check a downloaded base model, writing its report and failing on any finding."""
        report: BaseModelReport = BaseModelChecker.check(
            self.folder, self.repo_id, self.revision
        )
        self.report.write_text(report.model_dump_json())
        if report.findings:
            raise SystemExit(f"{report.repo_id} has findings: {report.findings}")


class Record(BaseModel):
    report: Path
    records_file: Path

    def cli_cmd(self) -> None:
        """Add a base model whose report has no findings to the record."""
        BaseModelChecker.record(
            BaseModelReport.model_validate_json(self.report.read_text()),
            self.records_file,
        )


class BaseModelCheckerRunner(BaseSettings):
    model_config = SettingsConfigDict(
        cli_kebab_case=True, cli_prog_name="mesa-build-check-base-model"
    )

    check: CliSubCommand[Check]
    record: CliSubCommand[Record]

    def cli_cmd(self) -> None:
        """Run the chosen subcommand."""
        CliApp.run_subcommand(self)


def run() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )
    CliApp.run(BaseModelCheckerRunner)


if __name__ == "__main__":
    run()
