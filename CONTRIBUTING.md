CONTRIBUTING.md# Contributing

Only the `main` branch is evaluated, together with the personal commit history of each member.
These rules keep every contribution visible and the repository reproducible.

## 1. Git identity (once per computer)

A commit is credited to a member only if its e-mail address belongs to the GitHub account declared
for the course.

```bash
git config --global user.name  "Your name"
git config --global user.email "the-email-of-your-declared-github-account@example.com"
git config --global pull.rebase true
```

Check on GitHub, in *Settings → Emails*, that this exact address is listed (`a.b@gmail.com` and
`ab@gmail.com` are different addresses for GitHub). After a push, open the commit on GitHub: your avatar
and login must appear, not a grey silhouette.

## 2. Daily workflow on `main`

```bash
git pull                       # start from the latest main
# work only on the files of your own task
python -m pytest -q            # never push a failing test suite
git add <your files only>      # never `git add .`
git commit -m "feat(scope): what and why"
git pull                       # rebase on what others pushed meanwhile
git push
```

* One logical change per commit, several commits spread over the week.
* Commit only the tasks assigned to you; never commit someone else's work.
* Never rewrite published history: no `push --force`, no `reset` on `main`.
* If `git pull` reports a conflict on a file you do not own, stop and ask its owner.
* Never commit generated or personal files: archives, Git bundles (`*.bundle`), shortcuts (`*.lnk`),
  virtual environments, IDE settings, secrets.

## 3. Notebooks

* Run *Kernel → Restart & Run All* before every commit, so that every cell is executed, in order,
  without errors.
* Commit the notebook **together with** the tables and figures it writes in `results/`.
* Notebooks import code from `src/`: computations belong in `src/` (tested), notebooks only call them
  and comment the results.

## 4. Code

* Run every command from the repository root: `python -m src.train`, `streamlit run src/app.py`,
  `python -m pytest`.
* Every new function in `src/` comes with a test in `tests/`.
* Never use the test set (KDDTest+) for training, tuning or model selection.

## 5. Commit messages (Conventional Commits)

`<type>(<scope>): <imperative summary>` with `type` among
`feat`, `fix`, `refactor`, `test`, `docs`, `experiment`, `chore`, `ci`.

Good: `feat(preprocessing): add leakage-safe ColumnTransformer` ·
`experiment(eval): evaluate tuned models on KDDTest+` · `docs(report): write the statistics chapter`

Avoid: `f`, `x`, `change`, `update`, `delete file`, `test 1`.
