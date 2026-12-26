# Start here: the goal, the ideas and the path

## Concept

Many useful questions about a business are not for a large language model at all. "What price will this booking pay?", "Will this guest cancel?" and "What kinds of guest do we have?" are answered faster, cheaper and more reliably by classic machine learning: small models that learn from a table of past examples, train in a second on a laptop, and can be checked with simple numbers. Text has the same split. Finding the names and dates in an email, or telling whether a review is happy or angry, often needs no chatbot.

**The goal.** By the end of this course, you can train and measure a model that predicts a number, one that predicts a label, and one that finds groups; prepare its inputs without fooling yourself; serve it as a small API; pull facts and feelings out of text; check a summary against its source; and decide, with evidence, when a classic model is enough and when a language model is worth its cost.

**How it runs.** The examples follow an invented hotel, called Harbour View Hotel, and its bookings. Every booking is made up by a program with a fixed seed (the starting number of a random-number generator, so everyone gets the same rows), and no row describes a real hotel or person. Everything runs on your own computer, offline and at no cost, with [scikit-learn](https://scikit-learn.org/stable/), a free Python library for classic machine learning, and [numpy](https://numpy.org/doc/stable/), the library it uses for arrays of numbers.

```text
Module 0      start here: questions, and the kind of task that answers each one
Module 1      learning from a table: regression, classification, clustering
Module 2      from notebook to service: feature preparation and leakage, a small API
Module 3      text: names in emails, feelings in reviews, faithful summaries,
              and a classic model or a language model?
```

Modules 0 and 1 are written. Modules 2 and 3 are planned.

**What you need to know first:** simple Python (functions, lists, dictionaries and loops). You need no machine learning and no statistics beyond an average: each lesson explains the ideas it uses, and the libraries do the heavy lifting.

**New to Icode Workshop?** Watch how it works before you go on: the [short video](https://cdn.jsdelivr.net/gh/IcodeNet/Icode-workshop@bd0797be1fec09676fd2e42664b6fc4026d1062d/docs/video/workshop-how-it-works-90s.mp4) (1 minute 24 seconds) or the [full tour](https://cdn.jsdelivr.net/gh/IcodeNet/Icode-workshop@bd0797be1fec09676fd2e42664b6fc4026d1062d/docs/video/workshop-how-it-works-3min.mp4) (3 minutes 20 seconds). Both show how to read a lesson, run the tests, reset your code and compare it with the solution. They are filmed in another iCode course, so the lessons look different and the buttons are the same. The voice is AI-generated, and [captions](https://github.com/IcodeNet/Icode-workshop/tree/main/docs/video) are available.

## Theory

**Machine learning** is writing a program by showing it examples instead of writing the rules. You give it many past bookings and what happened to each, and it works out a rule, called a **model**, that it can apply to a booking it has never seen. Finding that rule from the examples is called **training** or **fitting**.

**The main terms.** Six terms come up in every lesson.

| Term | What it means | For Harbour View Hotel |
|---|---|---|
| Feature | One fact about an example that the model may use | Days booked ahead, nights, guests, room type, season |
| Label (or target) | The answer the model learns to give | The price per night, or whether the booking was cancelled |
| Regression | Learning to predict a **number** | The price per night that a booking pays |
| Classification | Learning to predict one of a few **labels** | Cancelled or not cancelled |
| Clustering | Finding **groups** in examples that have no label at all | Kinds of guest that nobody wrote down |
| Text analysis | Turning words into facts, labels or numbers | Names and dates in an email, the feeling of a review |

**Two ways to learn.** Regression and classification are **supervised** learning: every training example comes with its label, as if a supervisor had marked the answers. Clustering is **unsupervised**: there are no answers, and the model looks for examples that are alike. The first question to ask about any task is therefore what its answer looks like: a number, one of a few labels, or groups that nobody has named yet.

**Training and testing.** A model is only useful if it works on bookings it has not seen. So every lesson keeps some rows back: it trains on about 70% of the bookings (the **training set**) and measures on the other 30% (the **test set**). A model that is excellent on its training set and poor on its test set has learnt the examples by heart, which is called **overfitting**. The planned lesson on feature preparation shows how a test can still fool you, through **leakage**: information from the answer sneaking into the features.

**Text is data too.** The planned lessons of Module 3 work on invented emails and reviews. **Named entity recognition** (NER) finds names, places and dates in text. **Sentiment analysis** labels a text as positive or negative, which is classification on words. A **summary** shortens a text, and a **faithfulness check** tests that the summary says nothing the source does not. Each of these is either a classic model or a language model, and the last planned lesson compares them on cost, speed and accuracy.

**Where this course fits.** An AI engineer builds products on top of models, and the right model is often not the biggest one. This course sits on the path to becoming an AI engineer:

| Step on the path | What it adds |
|---|---|
| [Prompt engineering with local models](https://github.com/IcodeNet/icode-course-prompt-engineering) | Asking a language model well, and measuring the answers |
| [LangChain and LangGraph](https://github.com/IcodeNet/langchain-langgraph-course) | Agents: models that use tools, remember and act |
| [AI Agents and Evals](https://github.com/IcodeNet/icode-course-agents-evals) | Testing an agent with golden sets (cases with trusted answers), judges and traces |
| **This course** | Classic models for numbers, labels, groups and text, and when to choose them |
| [AI governance: fairness, explainability and compliance](https://github.com/IcodeNet/icode-course-ai-governance) | Testing a model like these for unfair results, and keeping the records that the rules ask for |

None of them is required first. The measuring habits of the evals course apply here too: every model in this course is judged by a number on held-back data, never by how its output looks.

## Check questions

```question
id: which-task-cancel
prompt: Harbour View Hotel wants to know, for each new booking, whether it will be cancelled. What kind of task is this?
options:
  - Regression, because the answer is a number
  - Classification, because the answer is one of two labels
  - Clustering, because the bookings form groups
answer: Classification, because the answer is one of two labels
explanation: >-
  The answer is "cancelled" or "not cancelled", one of a few labels, so it is classification. A model may give a
  probability on the way, and the decision is still a label. Step 1.2 builds it.
```

```question
id: which-task-price
prompt: Which question is regression?
options:
  - What price per night will this booking pay?
  - Is this review positive or negative?
  - What kinds of guest do we have?
answer: What price per night will this booking pay?
explanation: >-
  A price is a number on a continuous scale, so predicting it is regression. The review question is
  classification on text, and the kinds of guest are clustering. Step 1.1 predicts the price.
```

```question
id: why-test-set
prompt: Why does every lesson keep 30% of the bookings back and never train on them?
options:
  - To make training faster
  - To measure the model on bookings it has not seen, as it will be used
  - Because scikit-learn cannot train on more than 70% of a dataset
answer: To measure the model on bookings it has not seen, as it will be used
explanation: >-
  A model is used on new bookings, so it must be measured on bookings it did not learn from. A score on the training
  set rewards learning the examples by heart, which is called overfitting.
```

```question
id: supervised-or-not
prompt: In your own words, what is the difference between supervised and unsupervised learning?
answer: Supervised learning trains on examples that each come with the right answer, a label, and learns to give that answer for new examples. Unsupervised learning has no labels and looks for structure, such as groups of similar examples.
explanation: >-
  Regression and classification are supervised: they need a label for every training row. Clustering is
  unsupervised: nobody says which group a booking belongs to, so the groups still need a person to name and judge
  them. Step 1.3 does exactly that.
```

## Hands-on

Your first job is to match questions to tasks. `main.py` holds `TASKS`, which names each kind of task by what its answer looks like, and `QUESTIONS`, which lists five questions that the hotel asks, each with the kind of answer it needs. Write two functions, and read `test_main.py` first, because the tests are the specification:

- `task_for(answer)` returns the task whose answer looks like `answer`: `task_for("a number")` is `"regression"`. An answer that is not in `TASKS` raises a `ValueError`.
- `plan(questions)` groups the questions by task, in the order given, with every task present even when no question needs it.

Press **Run tests**. A starter fails with "Not implemented" until you write the function, so red at the start is normal. **Compare** shows your code beside the solution when you are stuck.

**Then run it.** Leave the terminal that runs `npm start` open. Open a second one, go to the `course` folder in it, and run:

```sh
source .venv/bin/activate
cd .workshop/tracks/python/playgrounds/00
python main.py
```

On Windows, activate with `.venv\Scripts\activate`. Two questions are regression, two are classification and one is clustering. **Experiment:** add the question `"Will this guest leave a positive review?"` to `QUESTIONS` with the answer `"one of a few labels"` and run it again. It is classification, on text this time, and the planned lesson on sentiment builds it.

## Recap and next

You know the goal of the course, the six terms and where it sits on the path, and you can tell from the shape of an answer which kind of task a question needs. **Next:** the Module 0 recap, then step 1.1, which answers the first question, the price per night, with a regression model, and measures it against a simple baseline.
