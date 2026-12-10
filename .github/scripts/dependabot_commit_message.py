"""Write the commit message of a Dependabot pull request in the format of this repository.

Dependabot (.github/dependabot.yml) opens one pull request a month for the pre-commit hooks (black, ruff) and one
for the GitHub Actions used by the workflows. Their commit messages ("Bump the pre-commit group with 1 update …",
release notes, a YAML block, a Signed-off-by line) do not follow the format of this repository: a short title line,
an empty line, then one `- ` bullet per change. This script writes the message in that format from the changes
themselves, i.e. from the versions that differ between two commits, so it does not depend on how Dependabot words
its own messages. For example, the update of ruff merged as 07710a6 becomes

    Update ruff to 0.17.6 in pre-commit

    - .pre-commit-config.yaml: ruff-pre-commit v0.17.2 -> v0.17.6 (Dependabot)

The workflow .github/workflows/dependabot-merge.yml runs it after the tests of a Dependabot pull request, then
squash-merges the pull request with this message or posts the message as a comment (see CONTRIBUTING.md,
"Dependency updates"). The rules of the format are those of the Dependabot merges in the history of main:

  - pre-commit: the title names each tool (the repository name without "-pre-commit", e.g. ruff for
    astral-sh/ruff-pre-commit) and its new version without the leading "v"; the bullet names each hook repository
    with its old and new revision, as written in .pre-commit-config.yaml;
  - GitHub Actions: the title names each action (owner/name) and its new version, and there is one bullet per
    workflow file, with the old and new version of each action updated in it;
  - with more than two updated dependencies, the title only gives their number ("Update 3 actions in …"), and the
    bullets keep the details.

Only the standard library is used, so the workflow runs the script with the Python of the runner, without
installing anything. Examples, from the repository root:

  python .github/scripts/dependabot_commit_message.py --base 07710a6~1 --head 07710a6
  python .github/scripts/dependabot_commit_message.py --base origin/main --head pr/head --json

The tests are in tests/test_dependabot_commit_message.py.
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass

# The file that holds the revisions of the pre-commit hooks, and the folder of the GitHub Actions workflows. These
# are the only files that Dependabot changes in this repository (the two "package-ecosystem" entries of
# .github/dependabot.yml).
PRECOMMIT_FILE = '.pre-commit-config.yaml'
WORKFLOW_FOLDER = '.github/workflows/'

# The end of the title for each kind of file: the same words as in the history of main ("… in pre-commit")
TITLE_SUFFIX = {'pre-commit': 'in pre-commit', 'github-actions': 'in the GitHub Actions workflows'}
# How to count the dependencies in a title that only gives their number ("Update 3 hooks in pre-commit")
COUNT_NOUN = {'pre-commit': 'hooks', 'github-actions': 'actions'}
# Above this number of updated dependencies, the title gives their number instead of their names, so that it stays
# short; the bullets always list everything
MAX_NAMES_IN_TITLE = 2

# A line "- repo: https://github.com/psf/black" of .pre-commit-config.yaml (quotes allowed around the URL)
_REPO_LINE = re.compile(r'''^\s*-\s*repo:\s*['"]?(?P<repo>[^\s'"#]+)''')
# A line "rev: 26.10.1" of the same file, possibly followed by a comment such as "# frozen: v1.2.3" (written by
# `pre-commit autoupdate --freeze`, which pins the hook to a commit hash and keeps the version in the comment)
_REV_LINE = re.compile(r'''^\s*rev:\s*['"]?(?P<ref>[^\s'"#]+)['"]?\s*(?:#\s*(?P<comment>.*))?$''')
# A line "uses: actions/checkout@v7" of a workflow, possibly in a list ("- uses: …") and followed by a comment. The
# reference after "@" can contain "/" (pypa/gh-action-pypi-publish@release/v1).
_USES_LINE = re.compile(
    r'''^\s*(?:-\s*)?uses:\s*['"]?(?P<action>[^@\s'"#]+)@(?P<ref>[^\s'"#]+)['"]?\s*(?:#\s*(?P<comment>.*))?$'''
)
# A full commit hash: a dependency pinned to a commit instead of a tag
_COMMIT_HASH = re.compile(r'^[0-9a-f]{40}$')
# A version number at the start of a comment, e.g. "v4.1.1" in "# v4.1.1" or "1.2.3" in "# frozen: 1.2.3"
_VERSION_IN_COMMENT = re.compile(r'^(?:frozen:\s*)?(?P<version>v?\d[\w.\-+]*)')


@dataclass(frozen=True)
class Change:
    """One dependency whose version differs between the two commits, in one file.

    Attributes
    ----------
    file : str
        Path of the file, relative to the root of the repository (e.g. ".pre-commit-config.yaml").
    kind : str
        "pre-commit" for a hook of .pre-commit-config.yaml, "github-actions" for an action used by a workflow.
    name : str
        The dependency as the file names it: the URL of the hook repository, or owner/name of the action.
    old, new : str
        The version before and after the update, as written in the file (e.g. "v0.17.2", "26.10.1", "v7").
    """

    file: str
    kind: str
    name: str
    old: str
    new: str


def _display_version(ref, comment):
    """Return the version to show for a reference found in a file.

    A dependency is usually pinned to a tag (v7, 26.10.1), which is shown as it is. A dependency pinned to a commit
    hash, for security, usually carries its version in a comment (`@<hash> # v4.1.1`): that version is shown instead
    of the 40-character hash, which would mean nothing to a reader of the commit message.

    Parameters
    ----------
    ref : str
        The reference written after "@" (actions) or "rev:" (pre-commit).
    comment : str or None
        The comment at the end of the line, without the "#", if there is one.

    Returns
    -------
    str
        The version to write in the commit message.
    """
    if _COMMIT_HASH.match(ref) and comment:
        match = _VERSION_IN_COMMENT.match(comment.strip())
        if match:
            return match['version']
    return ref


def _add_version(versions, name, version):
    """Record that the dependency `name` is used with `version`, keeping each version once and in order.

    A workflow can use the same action several times (actions/checkout in every job), normally with the same version.
    The versions of a dependency are kept as a list, so that a file that uses two different versions of it (e.g.
    during a migration) still shows both instead of only the last one.
    """
    versions.setdefault(name, [])
    if version not in versions[name]:
        versions[name].append(version)


def precommit_revs(text):
    """Read the revision of each hook repository of a .pre-commit-config.yaml file.

    The file is read line by line instead of with a YAML parser, so that the script needs only the standard library:
    every "- repo: URL" line opens a hook repository, and the next "rev: …" line gives its revision. Repositories
    without a revision ("repo: local", "repo: meta") are skipped.

    Parameters
    ----------
    text : str
        Content of the file ("" if the file does not exist).

    Returns
    -------
    dict of str to str
        The URL of each hook repository mapped to its revision, in the order of the file.
    """
    versions = {}
    repo = None  # the repository whose "rev:" line is expected next
    for line in text.splitlines():
        repo_match = _REPO_LINE.match(line)
        if repo_match:
            repo = repo_match['repo']
            continue
        rev_match = _REV_LINE.match(line)
        if rev_match and repo is not None:
            _add_version(versions, repo, _display_version(rev_match['ref'], rev_match['comment']))
            repo = None  # one revision per repository: ignore any later "rev:" until the next "- repo:"
    return {name: ', '.join(found) for name, found in versions.items()}


def action_refs(text):
    """Read the version of each action used by a GitHub Actions workflow file.

    Every "uses: owner/name@ref" line is an action. Local actions ("uses: ./path") and Docker images
    ("uses: docker://…") have no version that Dependabot updates here, so they are skipped.

    Parameters
    ----------
    text : str
        Content of the workflow file ("" if the file does not exist).

    Returns
    -------
    dict of str to str
        Each action (owner/name, or owner/name/path for an action in a subfolder) mapped to its version, in the
        order of the file. An action used with several versions in the same file gets them all, separated by ", ".
    """
    versions = {}
    for line in text.splitlines():
        match = _USES_LINE.match(line)
        if not match or match['action'].startswith(('./', 'docker://')):
            continue
        _add_version(versions, match['action'], _display_version(match['ref'], match['comment']))
    return {name: ', '.join(found) for name, found in versions.items()}


def file_kind(path):
    """Return the kind of dependencies a file holds: "pre-commit", "github-actions", or None for any other file."""
    if path == PRECOMMIT_FILE:
        return 'pre-commit'
    if path.startswith(WORKFLOW_FOLDER) and path.endswith(('.yml', '.yaml')):
        return 'github-actions'
    return None


def file_changes(path, old_text, new_text):
    """List the dependencies whose version differs between two versions of one file.

    Parameters
    ----------
    path : str
        Path of the file, relative to the root of the repository; it decides how the file is read (see `file_kind`).
    old_text, new_text : str
        Content of the file before and after the update.

    Returns
    -------
    list of Change
        One entry per dependency present in both versions with a different version, in the order of the new file.
        Dependencies added or removed are not version updates and are left out (Dependabot never adds or removes
        any). The list is empty for a file of another kind.
    """
    kind = file_kind(path)
    if kind is None:
        return []
    read = precommit_revs if kind == 'pre-commit' else action_refs
    old, new = read(old_text), read(new_text)
    return [
        Change(file=path, kind=kind, name=name, old=old[name], new=version)
        for name, version in new.items()
        if name in old and old[name] != version
    ]


def join_words(items):
    """Join words as in an English sentence, without a serial comma: "a", "a and b", "a, b and c"."""
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _repository_name(url):
    """Return the name of a hook repository from its URL: "https://github.com/psf/black" -> "black"."""
    return url.rstrip('/').removesuffix('.git').rsplit('/', 1)[-1]


def _tool_name(url):
    """Return the name of the tool of a hook repository, as the titles of the history write it.

    Hook repositories are often named after the tool with a "-pre-commit" suffix (astral-sh/ruff-pre-commit) or,
    for the mirrors kept by pre-commit itself, with a "mirrors-" prefix (pre-commit/mirrors-mypy): both are removed,
    so that the title says "ruff" or "mypy".
    """
    name = _repository_name(url)
    return name.removesuffix('-pre-commit').removeprefix('mirrors-')


def _title_version(version):
    """Return a version without the leading "v" of a tag, as in the titles of the history ("v0.17.6" -> "0.17.6").

    Only a "v" followed by a digit is removed, so that a branch name such as "release/v1" stays as it is. Actions keep
    their "v" (see `commit_message`), because "actions/checkout to 8" would not read as a version.
    """
    return re.sub(r'^v(?=\d)', '', version)


def _title_item(change):
    """Return the part of the title for one change: "ruff to 0.17.6" or "actions/checkout to v8"."""
    if change.kind == 'pre-commit':
        return f'{_tool_name(change.name)} to {_title_version(change.new)}'
    return f'{change.name} to {change.new}'


def _bullet_item(change):
    """Return the part of a bullet for one change, e.g. "ruff-pre-commit v0.17.2 -> v0.17.6"."""
    name = _repository_name(change.name) if change.kind == 'pre-commit' else change.name
    return f'{name} {change.old} -> {change.new}'


def commit_message(changes):
    """Write the title and the body of the commit message for a list of changes.

    Parameters
    ----------
    changes : list of Change
        The version updates, as returned by `file_changes` for each changed file.

    Returns
    -------
    title : str
        The first line of the message, e.g. "Update ruff to 0.17.6 in pre-commit". "" if there is no change.
    body : str
        The bullets, one per changed file, each ending with "(Dependabot)". "" if there is no change.
    """
    if not changes:
        return '', ''

    # Title: for each kind of file (pre-commit, then GitHub Actions), the updated dependencies, each named once even
    # when several workflow files update it to the same version
    title_parts = []
    for kind in TITLE_SUFFIX:
        items = []
        for change in changes:
            item = _title_item(change)
            if change.kind == kind and item not in items:
                items.append(item)
        if not items:
            continue
        if len(items) > MAX_NAMES_IN_TITLE:
            title_parts.append(f'{len(items)} {COUNT_NOUN[kind]} {TITLE_SUFFIX[kind]}')
        else:
            title_parts.append(f'{join_words(items)} {TITLE_SUFFIX[kind]}')
    title = 'Update ' + join_words(title_parts)

    # Body: one bullet per file, with the changes of that file in the order of the file. The files come in the same
    # order as the title (pre-commit, then the workflows), each kind in the order of `changes`: Python dictionaries
    # keep the order in which the keys are added.
    per_file = {}
    for kind in TITLE_SUFFIX:
        for change in changes:
            if change.kind == kind:
                per_file.setdefault(change.file, []).append(_bullet_item(change))
    body = '\n'.join(f'- {path}: {join_words(items)} (Dependabot)' for path, items in per_file.items())
    return title, body


def _git(*args):
    """Run a git command in the current folder and return its output (raises CalledProcessError if it fails)."""
    return subprocess.run(['git', *args], check=True, capture_output=True, text=True, encoding='utf-8').stdout


def _file_at(revision, path):
    """Return the content of a file at a git revision, or "" if the file does not exist there (added or deleted)."""
    # "git show REV:PATH" prints the file as it is in that commit. It fails if the file does not exist there, which is
    # not an error here: an added file simply has no old versions.
    result = subprocess.run(['git', 'show', f'{revision}:{path}'], capture_output=True, text=True, encoding='utf-8')
    return result.stdout if result.returncode == 0 else ''


def describe(base, head):
    """Compare two git revisions and write the commit message of the update between them.

    Parameters
    ----------
    base : str
        The revision before the update: for a pull request, the commit of main it starts from
        (`git merge-base origin/main HEAD`), so that later commits on main are not counted as part of it.
    head : str
        The revision after the update: the last commit of the pull request.

    Returns
    -------
    dict
        title, body
            The commit message (see `commit_message`); both "" if no version changed.
        changes
            Every version update found, as dictionaries with the fields of `Change`.
        unrecognised_files
            The changed files that hold no dependency this script knows: their changes are not described by the
            message, so the workflow does not merge such a pull request automatically.
        workflow_files_changed
            Whether a file of .github/workflows/ changed. The token of a workflow can't merge such a change.
    """
    # The files that differ between the two commits. --no-renames lists a renamed file as one deleted and one added
    # file, so that every path can be read with `git show` at the revision where it exists.
    paths = _git('diff', '--name-only', '--no-renames', base, head).splitlines()
    changes = []
    unrecognised = []
    for path in paths:
        if file_kind(path) is None:
            unrecognised.append(path)
            continue
        changes.extend(file_changes(path, _file_at(base, path), _file_at(head, path)))
    title, body = commit_message(changes)
    return {
        'title': title,
        'body': body,
        'changes': [asdict(change) for change in changes],
        'unrecognised_files': unrecognised,
        'workflow_files_changed': any(file_kind(path) == 'github-actions' for path in paths),
    }


def main(argv=None):
    """Command-line entry point: print the commit message, or a JSON summary with --json (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--base', required=True, help='git revision before the update (e.g. the merge base with main)')
    parser.add_argument('--head', required=True, help='git revision after the update (the head of the pull request)')
    parser.add_argument(
        '--json',
        action='store_true',
        help='print title, body, changes, unrecognised_files, workflow_files_changed as JSON (for the workflow)',
    )
    args = parser.parse_args(argv)

    result = describe(args.base, args.head)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    if not result['title']:
        print('No version update found between the two revisions.', file=sys.stderr)
        return 1
    print(f"{result['title']}\n\n{result['body']}")
    if result['unrecognised_files']:
        # On stderr, so that the message on stdout can still be copied or redirected as it is
        print(f"Not described by the message: {', '.join(result['unrecognised_files'])}", file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
