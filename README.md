# Classic ML and text analysis

Many useful questions about a business are not for a large language model at all. "What price will this booking pay?", "Will this guest cancel?" and "What kinds of guest do we have?" are answered faster, cheaper and more reliably by small classic models that train in a second and can be checked with simple numbers. This course teaches you to build them, measure them, and choose between them and a language model with evidence.

**The goal:** train and measure a model that predicts a number, one that predicts a label and one that finds groups; prepare their inputs without fooling yourself; serve a model as a small API; pull names, dates and feelings out of text; check a summary against its source; and decide when a classic model is enough and when a language model is worth its cost.

**Who it is for:** developers who can read simple Python and want the classic machine learning that sits beside language models in real AI products. You need no machine learning and no statistics beyond an average.

**Free and offline.** There is no account, no API key and no charge. The written lessons use [scikit-learn](https://scikit-learn.org/stable/), a free Python library for classic machine learning, on small datasets that the course generates in code, and need no model download. Every booking is invented, so no row describes a real hotel or person.

Every lesson connects a concept, the theory with links to official sources, check questions with explained answers, and a coding task with tests, in [Icode Workshop](https://github.com/IcodeNet/Icode-workshop), the course engine.

## The lessons

The examples follow an invented hotel, called Harbour View Hotel, its bookings, and later its guests' emails and reviews.

| # | Lesson | The idea | You build | Status |
|---|---|---|---|---|
| 0.1 | Start here | The goal, the main terms and the path | A check of which kind of task answers each question | Written |
| 1.1 | Regression: predict a booking's price | A linear model, a baseline, mean absolute error and R squared | A price model measured against a no-model guess | Written |
| 1.2 | Classification and its metrics | Accuracy, precision, recall and the decision threshold | A cancellation model, and the metrics written by hand | Written |
| 1.3 | Clustering guests into groups | k-means, scaling and the silhouette score | Groups of guests, profiled and named | Written |
| 2.1 | Feature preparation and leakage | Encoding, scaling and pipelines; how a test can lie | A pipeline that fits on training data only | Coming next |
| 2.2 | Serve a model as a small API | Saving a model and answering requests | A local API that predicts a cancellation | Coming next |
| 3.1 | Named entity recognition on invented emails | Finding names, places and dates with spaCy | Facts pulled out of booking emails | Coming next |
| 3.2 | Sentiment on invented reviews | Text as features, and a sentiment classifier | A review classifier with its metrics | Coming next |
| 3.3 | Summaries with a faithfulness check | What a summary may and may not say | A check that flags claims not in the source | Coming next |
| 3.4 | Classic model or language model? | Cost, speed, accuracy and control | A side-by-side comparison on one task | Coming next |

The # column is the step number that the workshop shows: the module, a dot, and the step's place in the module. Numbers for planned lessons follow the module plan and are confirmed when each is written. Each module ends with a recap step: [Module 0's](course/exercises/04/README.md) is step 0.2 and [Module 1's](course/exercises/14/README.md) is step 1.4. Each goes back over what each step solved and what changes in production, and has no hands-on.

## Where this course fits

It sits on the path to becoming an AI engineer, beside the courses on language models:

1. [Prompt engineering with local models](https://github.com/IcodeNet/icode-course-prompt-engineering): ask a model well, and measure the answers.
2. [LangChain and LangGraph](https://github.com/IcodeNet/langchain-langgraph-course): build agents that use tools.
3. [AI Agents and Evals](https://github.com/IcodeNet/icode-course-agents-evals): test an agent with golden sets (cases with trusted answers), judges and traces.
4. **This course:** classic models for numbers, labels, groups and text, and when to choose them.
5. [AI governance: fairness, explainability and compliance](https://github.com/IcodeNet/icode-course-ai-governance): test models like these for unfair results, and keep the records that the rules ask for.

None of them is required first.

## What you need

- **Python 3.12 or later**, from [python.org](https://www.python.org/downloads/).
- **Node.js 22.13 or later**, with npm. You write Python; Node.js runs Icode Workshop.
- **Git.**

## Start

```sh
git clone https://github.com/IcodeNet/icode-course-ml-text.git
cd icode-course-ml-text/course
npm run help     # shows the set-up step by step; it only looks, so run it whenever you are unsure
npm run setup    # installs the course engine and a private Python environment in course/.venv
npm run doctor   # checks the engine, Node.js, Python and the pinned packages
npm start        # opens the workshop at http://127.0.0.1:5173
```

Run every `npm` command in the `course` folder. `npm run setup` installs the exact package versions from [`requirements.lock`](requirements.lock) into a virtual environment, a private folder of Python packages, so nothing is installed system-wide. If another program already uses one of the workshop's ports, `npm start` uses the next free port and prints the address to open.

Pick a lesson, edit **Your code**, then choose **Run tests**. Your work is saved in `course/.workshop/`, which git ignores. **Reset your code to the starter** brings the starter back and keeps a backup.

Each lesson ends with a program to run yourself:

```sh
cd course
source .venv/bin/activate                          # Windows: .venv\Scripts\activate
cd .workshop/tracks/python/playgrounds/11          # the step's folder: 11 for step 1.1
python main.py
```

### Run it in the cloud (GitHub Codespaces)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/IcodeNet/icode-course-ml-text)

The dev container comes with Node.js 22, Python 3.12 and Git. When the codespace is created it runs `cd course && npm run setup`; each time a client attaches, the workshop starts and opens in a browser tab (port 5173). Keep the forwarded ports private, the default. A codespace runs under your own GitHub account and uses its monthly allowance ([how Codespaces use is measured](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces)). Stop it when you take a break. Your progress in `course/.workshop/` lives in the codespace, not in git, so pushing does not save it, and deleting the codespace deletes your progress. Before you delete it, download that folder or copy the files you want to keep.

## Course commands

From `course/`:

| Command | What it does |
|---|---|
| `npm run help` | A set-up tutorial in the terminal: shows what is done, explains each step and gives the next command. It changes nothing |
| `npm run setup` | Installs the engine and the Python environment |
| `npm run doctor` | Checks the engine, Node.js, Python and the packages |
| `npm start` | Starts the workshop |
| `npm run validate` | Checks the course structure and the check questions |
| `npm test` | Checks that every starter fails and every solution passes |
| `npm run test:tools` | Unit tests for the course's runner scripts |
| `npm run certificate -- --name "Your name"` | Issues a certificate once every coding task passes |

From the repository root, with the course's environment active:

| Command | What it does |
|---|---|
| `python -m pytest` | Tests the invented datasets in `src/course_support/` |
| `ruff check .` and `ruff format --check .` | Lint (finds likely mistakes) and checks the code layout |

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request: the link checker's unit tests and a JSON check of the manifests (`verify`), then set-up, lint, the dataset tests, the runner scripts' tests, `validate` and the engine acceptance (`course`). [`.github/workflows/links.yml`](.github/workflows/links.yml) checks external links in changed Markdown files on pull requests, and every link once a week.

## Reporting a problem

In the workshop, the flag in each step header (**Report a problem with this step**) opens a new issue with the step and versions filled in. You can also open one from [Issues](https://github.com/IcodeNet/icode-course-ml-text/issues/new/choose). Never include keys, tokens or personal data.

## Licence

[MIT](LICENSE), copyright iCode.net Limited.
