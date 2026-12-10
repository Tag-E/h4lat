# Contributing to h4lat

Thank you for your interest in h4lat. Questions, bug reports and suggestions are welcome, also about the
physics and the group theory behind the package.

## Questions and bug reports

Open an [issue](https://github.com/Tag-E/h4lat/issues/new/choose). The forms ask for what is needed to
reproduce a problem:

- the h4lat version (`python -c "import h4lat; print(h4lat.__version__)"`), the Python version and the
  operating system;
- a short piece of code that shows the problem, with the output you get and the one you expected.

If you think a CG coefficient, an operator, a kinematic factor or a C-parity is wrong, please say how you checked
it (a reference, a hand calculation, another code). This is the most useful information for physics issues.

## Development setup

```bash
git clone https://github.com/Tag-E/h4lat.git
cd h4lat
python -m venv .venv && source .venv/bin/activate   # Python ≥ 3.11
pip install -e ".[dev]"                               # the package in editable mode, all extras and pytest
pip install pre-commit && pre-commit install          # format and lint at every commit
```

## Tests and code style

```bash
python -m pytest                              # whole suite, about 5 minutes
python -m pytest -k "not symbolic_sum"        # skips the slowest test (about 2 of the 5 minutes)
python -m pytest tests/test_cg_correctness.py # after any change to the generators, the CG algorithm or the data
python -m pytest tests/test_honeycomb.py      # the honeycomb group against the tables of arXiv:2611.21543
pre-commit run --all-files                    # black + ruff, configured in pyproject.toml
```

The tests run on GitHub for every push and pull request (Python 3.11 to 3.14). Tests that need LaTeX are
skipped when `latexmk` / `pdflatex` are not installed.

The code is formatted with black (line length 119, single quotes kept) and checked with ruff. Every module,
class and function has a numpy-style docstring, and comments explain the physics and anything that is not
obvious. The code should be readable by someone who knows neither the libraries nor the group theory.

## Things that are easy to break

- **The bundled data** (`src/h4lat/data/`) are never edited by hand. They are regenerated with
  `python scripts/regenerate_data.py {elements,cg,operators,all} [--group honeycomb]`, which computes into
  `regenerated_data/`, copies only the files whose content changed, and reports shifted operator IDs. When one
  stage changes, regenerate every stage after it (group matrices → CG coefficients → operators). The honeycomb
  group is built from the H(4) matrices: a change to the H(4) generators changes both groups.
- **Operator IDs** are hard-coded in `get_op_selection` and `get_paper_operators`: IDs of the H(4) database, and
  of the honeycomb one for the operators read with `Operator_from_database(id, group="honeycomb")`. Any change to
  the content or the order of an operator database must update them (use the shift report of
  `regenerate_data.py`), and the wiki must note the change for existing users (a dated note on the page concerned,
  e.g. "Operator database").
- **`examples/paper_operators.ipynb`** shows the source of `get_paper_operators`, and a test checks that they
  match. Edit both together, and keep the operator tables inside their `# fmt: off` / `# fmt: on` region.
- **New public names** must be imported in `src/h4lat/__init__.py` and listed in `__all__`.

`CLAUDE.md` describes the architecture and these invariants in more detail.

## Documentation (wiki)

The documentation is the [wiki](https://github.com/Tag-E/h4lat/wiki). Its pages are the Markdown files of the
`wiki/` folder: edit them there, in a pull request like the code. At every push to `main` that changes `wiki/`, the
workflow `.github/workflows/wiki.yml` copies the folder to the wiki (a separate git repository), so changes made in
the web editor of the wiki are overwritten.

- The file name is the page name: `Operator-database.md` is the page "Operator database". `_Sidebar.md` and
  `_Footer.md` are shown on every page; add every new page to `_Sidebar.md`.
- Link to wiki pages with full URLs, `https://github.com/Tag-E/h4lat/wiki/Page-Name#section`: GitHub documents only
  those for Markdown wikis. The section is the heading in lower case, with spaces replaced by `-` and punctuation
  removed.
- Write inline math as `` $`{…}`$ ``, with the braces: GitHub renders math with MathJax 4, which otherwise lets the
  browser split a formula over two lines at an operator (=, +, ⊗, …), e.g. in a table cell. Plain `$…$` can be broken
  by Markdown characters such as `_` and `*`. Write display math in a ` ```math ` block, outside lists and quotes,
  and keep formulas out of bold text.
- GitHub refuses some macros and shows "The following macros are not allowed: …" instead of the formula: write
  `\mathrm{Tr}`, not `\operatorname{Tr}`. MathJax has no `\slashed`: write `\gamma_\rho p_\rho`.
- Don't write version numbers in the wiki: they would be one more place to update at every release.
- `python -m pytest tests/test_wiki.py` checks the links, the sidebar, the names of h4lat used in the pages, and the
  math: delimiters, braces, refused macros and placement. Check the rendering on the wiki after the merge.

The wiki has to be set up once (maintainer): in *Settings → General → Features*, tick *Wikis* and *Restrict editing
to collaborators only*; open the *Wiki* tab and save a first page with any content, which creates the wiki
repository (the workflow replaces the page); then run the workflow (*Actions → wiki → Run workflow*), or push a change
to `wiki/`.

## Pull requests

For anything larger than a small fix, please open an issue first, so we can agree on the approach. A pull
request should pass the tests and pre-commit, and update the wiki (`wiki/`), the README, the CLI help, the example
notebooks and `CHANGELOG.md` (section "Unreleased") when it changes what users see.

Commit messages have a short title line, an empty line, then one `- ` bullet per change.

By contributing, you agree that your contribution is licensed under the
[GNU General Public License v3.0 or later](LICENSE), like the rest of h4lat.

## Dependency updates (maintainer)

Dependabot (`.github/dependabot.yml`) checks once a month for new versions of the GitHub Actions used in
`.github/workflows/` and of the pre-commit hooks (black, ruff). It opens one pull request for each of the two
groups, and the tests run on it.

When the tests of a Dependabot pull request finish, the workflow `.github/workflows/dependabot-merge.yml` writes
its commit message in the usual format (`.github/scripts/dependabot_commit_message.py`), for example:

```text
Update ruff to 0.17.6 in pre-commit

- .pre-commit-config.yaml: ruff-pre-commit v0.17.2 -> v0.17.6 (Dependabot)
```

It squash-merges the pull request with this message when all of the following hold: the tests passed, every commit
is from Dependabot, and only the hook revisions in `.pre-commit-config.yaml` changed. The `lint` job runs the new
hooks on the whole code, so for these updates the tests are a complete check. After the merge it starts the tests
on `main` (a merge made by a workflow would not start them). Otherwise it leaves the pull request open with a
comment that gives the reason and the commit message, and you merge by hand with *Squash and merge*: the first line
of the message goes in the title field and the rest in the description (delete any `Co-authored-by:` line that
GitHub adds). The pull request keeps one comment, updated by each run. The cases are:

- **The tests failed.** A new black or ruff version can reformat the code or report new lint issues. Check out the
  pull request branch, run `pre-commit run --all-files` and the tests, then commit and push the changes to the same
  branch. Merge with the message of the comment, plus one bullet for each change you made. If the failure has
  nothing to do with the update, re-run the failed jobs instead: the pull request is then merged automatically.
- **Commits that are not from Dependabot**, e.g. your fix above: merge by hand, adding their bullets.
- **An update of GitHub Actions.** These are never merged automatically. The token of a workflow can't merge
  changes to `.github/workflows/`, and the tests don't run the release workflows (`publish.yml`, `catalogue.yml`),
  which use some of these actions. Since the workflows pin major versions (`@v7`), every such update is a new major
  version: read its release notes for breaking changes, then merge.

To see what the workflow would do with a pull request, open or closed, run it by hand: *Actions →
dependabot-merge → Run workflow*, with the number of the pull request. This dry run only writes the message and
the decision in the summary of the run. The automatic merge relies on the rules of `main` (see "Repository
settings"): a ruleset that required reviews or status checks before merging would stop it.

The Python dependencies in `pyproject.toml` are left out on purpose: h4lat does not pin their versions, so there
is nothing to bump.

## Repository settings (maintainer)

Some protections of the repository are GitHub settings, not files, so they are recorded here. They were set up once
on GitHub and need no maintenance:

- *Settings → Rules → Rulesets*, branch ruleset `main`: it targets the default branch, with *Restrict deletions*,
  *Block force pushes* and *Require linear history*, and an empty bypass list (a user on that list would skip all
  three rules). Commits are still pushed directly to `main`, but its history can't be rewritten or deleted, not even
  by mistake (e.g. `git push --force` from an old clone). A push that contains a merge commit is refused: run
  `git pull --rebase` and push again.
- *Settings → Rules → Rulesets*, tag ruleset `release tags`: it targets the tags `v*`, with *Restrict updates*,
  *Restrict deletions* and *Block force pushes*, and an empty bypass list. *Restrict creations* is off, since
  publishing a release creates its tag. A release tag therefore always points to the code that is on PyPI and Zenodo.
- *Settings → Environments → pypi*: deployments only from the tags `v*`, so only the release workflow can use the
  trusted publisher of PyPI.
- *Settings → General → Pull Requests*: *Allow squash merging* and *Allow rebase merging*, but not *Allow merge
  commits* (the ruleset `main` refuses them anyway), and *Automatically delete head branches*. Squash a pull request
  whose commits are only steps of one change (small fixes, and the Dependabot updates that `dependabot-merge.yml`
  does not merge itself: see "Dependency updates"), so that it becomes one commit with a message in the usual
  format. Rebase a branch whose commits are each a meaningful change, e.g. a feature developed on its own branch,
  to keep them separate on `main`: GitHub copies the commits as they are, so their messages must already have the
  usual format.
- *Settings → General → Releases*: *Enable release immutability* stays off. An immutable release is locked when it
  is published (GitHub recommends attaching all the files to a draft first), while `publish.yml` and `catalogue.yml`
  attach the package and the catalogues just after the publication. The tag ruleset already protects the tags.

If the history of `main` or a tag really has to change, set the enforcement status of the ruleset to *Disabled*, make
the change, and set it back to *Active*. A secret (password, token) pushed by mistake must be revoked in any case:
the repository is public, and rewriting the history doesn't make the secret private again.

## Making a release (maintainer)

1. Set the new `version` in `pyproject.toml`, `version` and `date-released` in `CITATION.cff`, and the
   version in the README (BibTeX entry and the `git+…@vX.Y.Z` install line).
2. In `CHANGELOG.md`, rename "Unreleased" to the new version with the date, add an empty "Unreleased"
   section above it, and update the links at the bottom.
3. Commit, push, and check that the tests pass on GitHub.
4. On GitHub, go to *Releases → Draft a new release*. Create the tag `vX.Y.Z` on `main`, use the title
   `h4lat X.Y.Z`, paste the changelog section as the notes, and publish. The tag can't be moved or deleted
   afterwards (see "Repository settings"), and PyPI never accepts the same version twice: a mistake in a published
   release is fixed with a new patch release.

Publishing the release runs `.github/workflows/publish.yml`. The workflow checks that the tag matches the
version, builds the package, uploads it to [PyPI](https://pypi.org/project/h4lat/) and attaches it to the
release. Zenodo archives the release and gives it a DOI. At the same time `.github/workflows/catalogue.yml` writes
the PDF catalogues of the whole operator databases (`h4lat-catalogue --nder 0 1 2 3`, and the same with
`--group honeycomb`) with the code of the release and attaches them to the release, a few minutes later. To add or replace the catalogue of an existing release, run that
workflow by hand: *Actions → catalogue → Run workflow*, with the tag of the release (e.g. `v0.3.0`).
