"""Checks of .github/scripts/dependabot_commit_message.py, which writes the commit message of Dependabot updates.

The workflow .github/workflows/dependabot-merge.yml squash-merges the Dependabot pull requests with the message
written by this script, so a mistake here would end up in the history of main, which can't be rewritten (see
CONTRIBUTING.md, "Repository settings"). The reference messages below are those of the Dependabot merges written by
hand before the workflow existed (commits 07710a6 and 25b7c03), so the script must reproduce them exactly.

The script is not part of the h4lat package and .github/ is not a Python package, so it is loaded from its path.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "dependabot_commit_message.py"

# Load the script as a module named dependabot_commit_message: spec_from_file_location describes how to import a
# file that is not on the import path, and exec_module runs it (its main() only runs under __name__ == "__main__").
# The module is registered in sys.modules before running it, as a normal import does: the dataclass decorator of the
# script looks its module up there.
_spec = importlib.util.spec_from_file_location("dependabot_commit_message", SCRIPT)
dcm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dcm
_spec.loader.exec_module(dcm)


def precommit_config(black, ruff):
    """Return a .pre-commit-config.yaml like the one of the repository, with the given hook revisions."""
    return f"""repos:
  # Black: opinionated code formatter
  - repo: https://github.com/psf/black
    rev: {black}
    hooks:
      - id: black

  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: {ruff}
    hooks:
      - id: ruff-check # "ruff check"
        args: [--fix]
"""


def workflow(checkout, setup_python, extra=""):
    """Return a workflow file with the given versions of actions/checkout and actions/setup-python."""
    return f"""name: tests
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{checkout} # get the repository
      - uses: actions/setup-python@{setup_python}
        with:
          python-version: "3.13"
      - uses: ./local-action
      - uses: docker://alpine:3.20
  test:
    steps:
      - uses: actions/checkout@{checkout}
{extra}"""


def message(changes):
    """Return the full commit message (title, empty line, bullets) for a list of changes."""
    title, body = dcm.commit_message(changes)
    return f"{title}\n\n{body}"


## The messages of the history ##


def test_message_of_07710a6():
    """The update of ruff alone gives the message merged as 07710a6, character for character."""
    changes = dcm.file_changes(
        ".pre-commit-config.yaml", precommit_config("26.10.1", "v0.17.2"), precommit_config("26.10.1", "v0.17.6")
    )
    assert message(changes) == (
        "Update ruff to 0.17.6 in pre-commit\n"
        "\n"
        "- .pre-commit-config.yaml: ruff-pre-commit v0.17.2 -> v0.17.6 (Dependabot)"
    )


def test_message_of_25b7c03():
    """The update of black and ruff gives the title and the Dependabot bullet merged as 25b7c03.

    The two other bullets of 25b7c03 describe the changes made by hand for black 26: the workflow never merges a pull
    request with such changes, and leaves those bullets to the maintainer.
    """
    changes = dcm.file_changes(
        ".pre-commit-config.yaml", precommit_config("25.1.0", "v0.11.6"), precommit_config("26.10.1", "v0.17.2")
    )
    assert message(changes) == (
        "Update black to 26.10.1 and ruff to 0.17.2 in pre-commit\n"
        "\n"
        "- .pre-commit-config.yaml: black 25.1.0 -> 26.10.1 and ruff-pre-commit v0.11.6 -> v0.17.2 (Dependabot)"
    )


## Reading the files ##


def test_precommit_revs():
    """Each hook repository gets its revision; local hooks are skipped, a frozen hash shows its version."""
    text = precommit_config("26.10.1", "v0.17.6") + """  - repo: local
    hooks:
      - id: pytest
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: 0123456789abcdef0123456789abcdef01234567  # frozen: v1.15.0
"""
    assert dcm.precommit_revs(text) == {
        "https://github.com/psf/black": "26.10.1",
        "https://github.com/astral-sh/ruff-pre-commit": "v0.17.6",
        "https://github.com/pre-commit/mirrors-mypy": "v1.15.0",
    }
    assert dcm.precommit_revs("") == {}


def test_action_refs():
    """Tags, branch references with "/" and commit hashes with a version comment are read; local actions are not."""
    text = workflow("v7", "v7") + (
        "      - uses: pypa/gh-action-pypi-publish@release/v1\n"
        "      - uses: dependabot/fetch-metadata@0123456789abcdef0123456789abcdef01234567 # v2.4.0\n"
        "      - uses: github/codeql-action/init@v3\n"
        "      - uses: 'actions/cache@v4'\n"
    )
    assert dcm.action_refs(text) == {
        "actions/checkout": "v7",  # used twice with the same version: listed once
        "actions/setup-python": "v7",
        "pypa/gh-action-pypi-publish": "release/v1",
        "dependabot/fetch-metadata": "v2.4.0",
        "github/codeql-action/init": "v3",
        "actions/cache": "v4",
    }


def test_action_used_with_two_versions():
    """An action used with two versions in one file keeps both, so that the update of either is seen."""
    old = workflow("v6", "v7", extra="      - uses: actions/checkout@v7\n")
    assert dcm.action_refs(old)["actions/checkout"] == "v6, v7"


def test_real_files_of_the_repository():
    """The files of the repository are read: the hooks of .pre-commit-config.yaml, and actions/checkout everywhere."""
    hooks = dcm.precommit_revs((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    assert set(hooks) == {"https://github.com/psf/black", "https://github.com/astral-sh/ruff-pre-commit"}
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "actions/checkout" in dcm.action_refs(path.read_text(encoding="utf-8")), path.name


def test_file_kind():
    """Only .pre-commit-config.yaml and the YAML files of .github/workflows/ hold dependencies."""
    assert dcm.file_kind(".pre-commit-config.yaml") == "pre-commit"
    assert dcm.file_kind(".github/workflows/tests.yml") == "github-actions"
    assert dcm.file_kind(".github/workflows/old.yaml") == "github-actions"
    assert dcm.file_kind(".github/dependabot.yml") is None
    assert dcm.file_kind("src/h4lat/cg_calculator.py") is None


## Writing the message ##


def test_github_actions_message():
    """One bullet per workflow file, and each action named once in the title, with its "v"."""
    changes = dcm.file_changes(".github/workflows/publish.yml", workflow("v7", "v7"), workflow("v8", "v7"))
    changes += dcm.file_changes(".github/workflows/tests.yml", workflow("v7", "v7"), workflow("v8", "v8"))
    assert message(changes) == (
        "Update actions/checkout to v8 and actions/setup-python to v8 in the GitHub Actions workflows\n"
        "\n"
        "- .github/workflows/publish.yml: actions/checkout v7 -> v8 (Dependabot)\n"
        "- .github/workflows/tests.yml: actions/checkout v7 -> v8 and actions/setup-python v7 -> v8 (Dependabot)"
    )


def test_many_dependencies_are_counted_in_the_title():
    """With more than two dependencies, the title gives their number and the bullet lists them, as "a, b and c"."""
    changes = [
        dcm.Change(".github/workflows/publish.yml", "github-actions", name, "v7", "v8")
        for name in ("actions/checkout", "actions/setup-python", "actions/upload-artifact")
    ]
    assert message(changes) == (
        "Update 3 actions in the GitHub Actions workflows\n"
        "\n"
        "- .github/workflows/publish.yml: actions/checkout v7 -> v8, actions/setup-python v7 -> v8 and "
        "actions/upload-artifact v7 -> v8 (Dependabot)"
    )


def test_tool_names_and_title_versions():
    """The title drops "-pre-commit" and "mirrors-" from tool names, and the "v" of a version but not of a branch."""
    changes = [
        dcm.Change(
            ".pre-commit-config.yaml", "pre-commit", "https://github.com/pre-commit/mirrors-mypy", "v1.14.0", "v1.15.0"
        ),
        dcm.Change(
            ".pre-commit-config.yaml",
            "pre-commit",
            "https://github.com/acme/lint-pre-commit.git",
            "main",
            "release/v2",
        ),
    ]
    title, body = dcm.commit_message(changes)
    assert title == "Update mypy to 1.15.0 and lint to release/v2 in pre-commit"
    assert body == (
        "- .pre-commit-config.yaml: mirrors-mypy v1.14.0 -> v1.15.0 and lint-pre-commit main -> release/v2 "
        "(Dependabot)"
    )


def test_no_change():
    """A file without any version change, or of another kind, gives no change and an empty message."""
    config = precommit_config("26.10.1", "v0.17.6")
    assert dcm.file_changes(".pre-commit-config.yaml", config, config.replace("ruff-check", "ruff")) == []
    assert dcm.file_changes("README.md", "a", "b") == []
    assert dcm.commit_message([]) == ("", "")


@pytest.mark.parametrize(
    "items, expected",
    [([], ""), (["a"], "a"), (["a", "b"], "a and b"), (["a", "b", "c"], "a, b and c")],
)
def test_join_words(items, expected):
    """Words are joined as in an English sentence, without a serial comma."""
    assert dcm.join_words(items) == expected


## The command line, on a real git repository ##


def git(folder, *args):
    """Run a git command in `folder`, with a fixed identity so that commits work on any machine (and in CI)."""
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        cwd=folder,
        check=True,
        capture_output=True,
    )


def run_script(folder, *args):
    """Run the script in `folder` and return the finished process (stdout and stderr as text)."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=folder, capture_output=True, text=True, encoding="utf-8"
    )


def test_command_line(tmp_path):
    """--base/--head compare two commits: the message is printed, and --json also reports other changed files."""
    # A repository with the two kinds of files, then a commit that updates ruff and actions/checkout, adds a
    # workflow and changes a file that holds no dependency
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (tmp_path / ".pre-commit-config.yaml").write_text(precommit_config("26.10.1", "v0.17.2"), encoding="utf-8")
    (workflows / "tests.yml").write_text(workflow("v7", "v7"), encoding="utf-8")
    (tmp_path / "README.md").write_text("h4lat\n", encoding="utf-8")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "base")
    (tmp_path / ".pre-commit-config.yaml").write_text(precommit_config("26.10.1", "v0.17.6"), encoding="utf-8")
    (workflows / "tests.yml").write_text(workflow("v8", "v7"), encoding="utf-8")
    (workflows / "new.yml").write_text(workflow("v8", "v8"), encoding="utf-8")
    (tmp_path / "README.md").write_text("h4lat, by hand\n", encoding="utf-8")
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "update")

    result = json.loads(run_script(tmp_path, "--base", "HEAD~1", "--head", "HEAD", "--json").stdout)
    assert (
        result["title"]
        == "Update ruff to 0.17.6 in pre-commit and actions/checkout to v8 in the GitHub Actions workflows"
    )
    # The bullets in the order of the title (pre-commit first), although git lists .github/ before .pre-commit…
    assert result["body"] == (
        "- .pre-commit-config.yaml: ruff-pre-commit v0.17.2 -> v0.17.6 (Dependabot)\n"
        "- .github/workflows/tests.yml: actions/checkout v7 -> v8 (Dependabot)"
    )
    assert result["unrecognised_files"] == ["README.md"]
    assert result["workflow_files_changed"] is True
    assert len(result["changes"]) == 2  # the new workflow is not an update: it has no old versions

    # Without --json: the message on stdout, the files it does not describe on stderr
    plain = run_script(tmp_path, "--base", "HEAD~1", "--head", "HEAD")
    assert plain.returncode == 0
    assert plain.stdout == f"{result['title']}\n\n{result['body']}\n"
    assert "README.md" in plain.stderr

    # Between a commit and itself nothing changed: an empty message in JSON, an error without --json
    assert json.loads(run_script(tmp_path, "--base", "HEAD", "--head", "HEAD", "--json").stdout)["title"] == ""
    assert run_script(tmp_path, "--base", "HEAD", "--head", "HEAD").returncode == 1
