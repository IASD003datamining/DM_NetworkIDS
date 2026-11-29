# Contributing - team rules

The instructor grades **only the `main` branch** and each member's **personal commit history**.
These rules make every contribution visible and avoid conflicts.

## 1. Configure your Git identity ONCE (most important)

A commit counts for you only if its e-mail is one of the e-mails of **your** GitHub account
(the one declared to the instructor). Commits made as `Amin kbl <amine@email.com>` or
`youcef <guehazyoucef73@email.com>` are **not** linked to any declared account.

```bash
git config --global user.name  "IASD07 - First LAST"          # your real name + student code
git config --global user.email "iasd07.datamining@gmail.com"  # the e-mail of YOUR GitHub account
git config --global pull.rebase true
```

Check on GitHub: *Settings -> Emails* must list exactly this address. After your first push, open the
commit on GitHub: your avatar and login must appear (not a grey silhouette).

## 2. Daily workflow on `main`

```bash
git pull                      # always start from the latest main
# ... work only on the files you own (see README - role matrix) ...
python -m pytest -q           # never push a red test suite
git add <your files only>     # never `git add .`
git commit -m "feat(scope): what and why"
git pull                      # rebase on top of what others pushed meanwhile
git push
```

* Small, frequent commits (one logical change each). No "x", "update", "evaluation".
* Never commit someone else's work under your name, never force-push `main`.
* Notebooks: *Kernel -> Restart & Run All* before committing, so outputs and execution order are clean.
* If `git pull` reports a conflict on a file you do not own, stop and ask its owner.

## 3. Commit message convention (Conventional Commits)

`<type>(<scope>): <imperative summary>` with type in
`feat, fix, refactor, test, docs, experiment, chore, ci`.

Examples: `feat(preprocessing): add leakage-safe ColumnTransformer`,
`experiment(tuning): run 5-fold GridSearchCV for all classifiers`.
