# AGENTS.md: repository rules for AI coding agents

## Mission
Build **Classic ML and text analysis** as an Icode Workshop course in `course/`, for people who can read simple Python and want the classic machine learning that sits beside language models in real AI products. A learner predicts a number, predicts a label and finds groups in invented hotel bookings; prepares features without leakage; serves a model as a small API; pulls entities and sentiment out of invented emails and reviews; checks a summary for faithfulness; and decides with evidence when a classic model is enough. Every step connects a concept, check questions, working code and automated tests, and every claim in a lesson is backed by a source or a test.

## The course plan
- **Problem:** teams reach for a large language model for questions that a small classic model answers faster, cheaper and more reliably, and they cannot tell when that is.
- **Goal:** train and measure regression, classification and clustering models; prepare features without fooling yourself; serve a model; analyse text; and choose between a classic model and a language model with evidence.
- **Main terms:** regression, classification, clustering, feature and label, training and test sets, text analysis.
- **Before:** simple Python. The courses on prompt engineering and evals help and are not required.
- **Lessons:** Start here (questions, and the kind of task that answers each) → 1 regression: predict a booking's price (scikit-learn) → 2 classification and its metrics → 3 clustering guests into groups → 4 feature preparation and leakage → 5 serve a model as a small API → 6 NER on invented emails (spaCy) → 7 sentiment on invented reviews → 8 summaries with a faithfulness check → 9 classic model or language model?
- **Modules:** Module 1 · Learning from a table (steps 1.1–1.3, recap step 1.4, folders `11`–`14`); Module 2 · From model to service (feature preparation and leakage, a small API, then a recap; folders from `20`); Module 3 · Text analysis (names in emails, sentiment, faithful summaries, classic model or language model, then a recap; folders from `30`). This split is a plan, to confirm when the lesson on feature preparation is written.
- **Ends with:** a side-by-side comparison of a classic model and a language model on one task, measured on held-back data.
- **Next:** [AI governance](https://github.com/IcodeNet/icode-course-ai-governance), which tests models like these for unfair results.

## Source of truth
- This file holds durable repository rules, not chat history.
- `README.md` states what the course is and how to run it; `course/course.json` defines its modules and step order; each lesson (`course/exercises/<NN>/README.md`) defines a step's scope.
- `docs/learner-review-rubric.md` is the review the course passes before it is listed. [`docs/authoring.md`](docs/authoring.md) holds the step-numbering rule; the full authoring guide is in [icode-course-template](https://github.com/IcodeNet/icode-course-template).
- Do not invent decisions. When instructions conflict, ask rather than silently changing scope.

## Rules that never change
1. **Python first.** The one track is `python`. Lessons, starters, tests and solutions are Python. Other languages are a later, separate decision.
2. **Invented data only.** Every dataset is generated in code with a fixed seed (`course_support.bookings` and the lessons' own generators). No real hotel, person, customer, employer or organisation appears in any row, email, review, example or name. Harbour View Hotel is invented.
3. **Offline and free.** No lesson needs a network, an API key or a paid service. The lessons of Modules 1 and 2 need no model download. The planned lesson on named entity recognition uses a small spaCy model, and how it is pinned and installed is decided in that lesson's PR, before it is written. CI has no network beyond setup. Keep CI small: it runs on every pull request.
4. **British English** in every learner-facing word: colour, behaviour, organisation, catalogue, licence (noun), artefact. Code identifiers keep the libraries' own spelling.
5. **Present tense only.** Lessons, READMEs, docs, code comments, test names and UI text describe what exists now and why, as if written fresh today. Never mention history: no "was step NN", "formerly", "renamed", "replaces", "moved from", "previously", "now does X instead of Y", and no references to old commits. Name planned work only as a plan ("A later module covers text analysis"). History belongs in commit messages and PR descriptions.
6. **Explain every term** the first time a lesson uses it, in plain English: feature, label, baseline, mean absolute error, precision, recall, silhouette score, leakage and the rest. Keep the technical term; add the explanation beside it.
7. **Public repository, learner-facing content.** Course files carry no internal project names, ticket numbers, tooling names or planning references. A learner can read every word.
8. **Measure against a baseline.** Every model is judged by a number on held-back data and compared with the answer you could give with no model, never by how its output looks.
9. **No unexplained numbers.** Every threshold, seed, share or tolerance is a named constant with a comment saying what it means and whether it is a choice. Every number quoted in a lesson comes from running its `main.py`.

## Course structure
- `course/` is a standalone npm project that runs the Python course. The engine is pinned by commit in `course/icode/engine.json`; change the pin only in its own reviewed PR, after `npm test` passes on the new commit.
- The Python code of the course lives at the repository root: `pyproject.toml` pins the direct dependencies exactly, `requirements.lock` pins everything (regenerate it with `uv pip compile pyproject.toml --universal --python-version 3.12 -o requirements.lock`), and `src/course_support/` is the package the lessons import (the invented datasets). `tests/` holds the repository's own tests.
- Modules are listed in `course/course.json`. Module 0 is the introduction (step 0.1, folder `00`): it states the goal, defines the main terms and places the course on the learning path. Folder IDs: a block per module, ascending, recap last; never reuse an ID a published course has used, so gaps are fine. Each module owns the block `M0`–`M9`, where M is its number (Module 1 owns `10`–`19`, Module 2 owns `20`–`29`), and every module ends with exactly one recap step. Learners see module and step numbers (`0.1`, `1.2`), never folder IDs, so lessons and docs write a step as step 1.2. Once a course is published, keep its step IDs. Step IDs rise in order within a module; only the recap may sit out of order. Never reuse an ID a published course has used. To add a step later, pick an unused ID that keeps the order. Numbering steps with spare IDs between them (for example `10`, `12`, `14`) leaves room. See [`docs/authoring.md`](docs/authoring.md).
- Each step folder holds `lab.json` (`"runtime": "python"`, `"entry": "main.py"`), `README.md`, `problem/` (failing starter and tests) and `solution/` (passing). The test files are identical in both. Step logic stays inside its step. A step's tests are named `test_*.py`.
- Dependencies are exact versions in `pyproject.toml`. Check the versions on PyPI before each lesson that needs a new package, and update `requirements.lock` in the same PR.

## Lab lifecycle
Every hands-on step is written in this order:
1. **Lesson:** Concept, then Theory, written for someone meeting the idea for the first time.
2. **Check questions:** 3–5 questions in the format of the engine's `docs/check-questions.md`, each with an explanation of why the answer is right.
3. **Failing starter:** `problem/` with each function raising `NotImplementedError("Not implemented: <name>")`.
4. **Tests:** the specification, identical in `problem/` and `solution/`, on invented data.
5. **Solution:** `solution/` passes every test.
6. **Recap:** the module's recap step (`"isRecap": true`): what each step solved, what changes in production, check questions and Further reading.

## Data, cost and secrets
- Lessons use numpy and scikit-learn on the CPU, with small invented datasets (a few thousand rows at most) so that a test runs in seconds on a laptop.
- No lesson uses a paid provider, a cloud account or the network. The planned lesson on classic models and language models compares with a language model only through a local, free model or recorded outputs, decided in its own PR.
- Never commit credentials, API keys, tokens, connection strings or private data. Commit `.env.example` placeholders only.
- Use synthetic data only in examples, fixtures and tests. No real hotels, people, customers, employers, email addresses or phone numbers.
- All lesson text, examples and code are original. Never copy another course.

## Evidence-first delivery
- No statement without evidence. Never claim something is implemented, tested, reviewed, merged or complete without a verifiable artefact: a commit SHA, a CI run, test output or a PR.
- Distinguish planned, implemented, committed locally, pushed, CI verified and complete. A local commit is not a push; a green check proves only what it ran.
- Report the commands you ran and their results, what is untested, and any limitations.
- Check every API name against the installed version before it goes into a lesson (`python -c "import sklearn; ..."`, or the package source), and link the official documentation for it.

## Pull requests and review
- Small PRs: one lesson, one fix or one tooling change each, with CI green (`verify`, `course`, link health).
- **Independent review:** the author never reviews their own PR. An agent cannot self-certify its work; a review names who or what ran it and records its output.
- Every review includes a human-reader check of learner-facing text: no unexplained ids, numbers or codes; technical terms kept and explained in simple English.
- Every change updates the documentation it affects (README lesson table, `docs/`).
- Before a course is listed, it passes the learner review in `docs/learner-review-rubric.md`, with every finding fixed or recorded as a decision.

## Definition of done
A step is done when its lesson, check questions, starter, tests, solution and recap entry exist; `npm run validate` and `npm test` pass in `course/`; `python -m pytest`, `ruff check .` and `ruff format --check .` pass at the root; its links pass the link check; and any cost is documented.
