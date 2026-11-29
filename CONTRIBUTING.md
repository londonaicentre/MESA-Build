# Contributing to MESA

This guide covers MESA-Build and every other MESA repository, each of which links to it from its own contributing guide.
Everyone is welcome to contribute suggestions to MESA (bug reports, feature ideas and documentation fixes), and maintainers also contribute code through the workflow under [Development](#development).
Note that MESA-Build and some other repos like it are developed for the MESA team's own use, so suggestions are considered but may not get a quick response.

## Ways to contribute

Open an issue on the repository a suggestion concerns (e.g. [londonaicentre/MESA-Build](https://github.com/londonaicentre/MESA-Build/issues)) to report a bug, suggest a feature or point out a documentation problem.
A suggestion describes the change in words or pseudocode, as the licence grants no right to modify the software.

## What happens to code you share

Code shared in an issue or pull request is never merged or copied, due to licensing restrictions.
A maintainer writes any change independently, crediting the suggestion.
An NHS organisation that wants to contribute code directly can agree terms for it by emailing <gstt.ai-centre@nhs.net>.

## Ideas are given freely

Suggestions, and any code shared with them, are not treated as confidential, and sharing one creates no obligation to implement it, credit it beyond what is described here, or pay for it.

## Data

Issues, pull requests and examples contain no personal or sensitive data (e.g. patient records or real clinical text, even de-identified), credentials or model weights.
Examples are synthetic instead.

## Generative AI

Contributions are led solely by their human authors, who may use generative tools but direct the work, understand every line and are accountable for it, so that each change is owned by a person who can explain and maintain it.
Commits never name an agent as a co-author (e.g. in a `Co-Authored-By` trailer) and are never made by an agent acting alone.
Leading the work means the practice [VibeCert](https://vibecert.github.io) scores: questioning generated output, applying the project's guidelines to it, amending what is wrong, requesting it in units small enough to review and running the project's checks over it.

## Reporting a bug

A bug report gives the version in use (or the commit, for a repository without releases), what was done, what was expected and what happened instead.

## Suggesting a feature

A feature suggestion explains why it is needed and how it might work.

## Security

A security vulnerability is reported by email to <gstt.ai-centre@nhs.net>, never in an issue.

## Credit

A suggestion that is implemented is credited by GitHub handle in the pull request that implements it, in the release notes (for a repository with releases) and in an Acknowledgements section of the README.
To be left out, say so on the issue.

## Conduct

Be respectful and constructive, as maintainers may hide or close anything that is not.

## Development

### Setup

A repository, or each package in a repository with several (e.g. MESA-Build's `lib/utils`), is a uv project, set up from its folder with `uv sync` and any further steps its README gives (e.g. a submodule or dependency group).

### Tests and checks

Every change passes the checks its repository's workflows run, such as linting and formatting (`ruff`), type checking (`ty`, or `mypy` in some MESA packages) and tests (`pytest`), and a repository with a `Makefile` runs them with `make test`.
A test sits in the project's `tests/`, in a file named `test_<module name>.py`.

### Notebooks

A notebook is committed with every cell's output cleared, which the `nbstripout` filter in a repository's `.gitattributes` does on commit once `uv run nbstripout --install` has set it up in the clone.

### Workflow

Each change starts from an issue, either an existing one or one opened for the change, which can be a sub-issue of an existing issue when it tackles part of that issue's problem.
The change is made on a branch named after it (e.g. `feat/add-foo` for `feat: add foo`).
Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0-beta.4/) (`<type>(<optional scope>): <description>`), in lower case with a subject of at most 50 characters, and are scoped to the package they change in a repository with several (e.g. `fix(utils): ...`).
An issue's title is plain rather than following that convention (e.g. `Add foo export`, or `Foo breaks bar` for a bug).
A pull request targets `main`, has a title in the same form as a commit message, references its issue (e.g. `Closes #12`) and is squash merged with GitHub's default message.

### Versioning and releases

A published package is versioned following [semantic versioning](https://semver.org/): a fix is bumped with `uv version --bump patch`, a feature with `uv version --bump minor` and a breaking change with `uv version --bump major` (or `minor` while the version is `0.y.z`).
A change that breaks a package's users (e.g. a renamed schema field, or a change to the mesa-runtime client API that MESA-Build and MESA-Docsynth use) is breaking.
A pull request that changes a published package bumps its version from the package's folder, which a check enforces.
Merging it tags the release (`v<X.Y.Z>`, or `<package>-v<X.Y.Z>` in a repository with several packages), publishes the package (e.g. to PyPI) and publishes a GitHub Release with generated notes, to which a maintainer adds a line crediting any suggestion it implements.

### Review

A maintainer reviews each pull request, and each suggestion gets a response on its issue.
