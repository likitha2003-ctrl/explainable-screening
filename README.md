# Explainable screening

How well can a model tell who scored 10 or more on a depression questionnaire, using only their answers about sleep, exercise, smoking, alcohol and background? And does it work equally well for everyone?

This is a study of survey data. Nothing here diagnoses, screens or advises anyone, and there is deliberately no form where you can enter your own answers.

![How well the model ranks people, by group](results/groups.png)

## Findings

The model does better than chance, but not well enough to act on. Given one person who scored 10+ and one who didn't, it ranks the right one higher about 73% of the time (ROC AUC 0.735, 95% interval 0.694 to 0.771, on 1,364 people it had never seen).

| Model | Cross-validated AUC | Test AUC | Test precision-recall AUC | Calibration error |
|---|---|---|---|---|
| Logistic regression | 0.708 | 0.720 (0.681 to 0.758) | 0.280 | 0.015 |
| XGBoost | 0.733 | 0.735 (0.694 to 0.771) | 0.312 | 0.017 |

A model that guesses at random would get a precision-recall AUC of 0.133, because 13.3% of people scored 10+. The rule, set in the code before the test set was opened, was that XGBoost had to win by at least 0.01 in cross-validation to be worth its extra complexity. It won by 0.025. On the test set the two intervals overlap a lot, so logistic regression would be a perfectly reasonable choice too.

**It works worst for people on low incomes.** They were the group most likely to score 10+ (25%, against 7% of high earners), and the model ranks them with an AUC of 0.632. For middle incomes it is 0.734. Income is one of the model's strongest inputs, so inside a group where everyone has a low income it loses much of what it was leaning on.

| Group | People | Scored 10+ | AUC | 95% interval | Share of high scorers found |
|---|---|---|---|---|---|
| Women | 712 | 16% | 0.743 | 0.697 to 0.791 | 36% |
| Men | 652 | 10% | 0.704 | 0.638 to 0.767 | 26% |
| 18 to 34 | 292 | 18% | 0.738 | 0.661 to 0.807 | 57% |
| 35 to 49 | 250 | 16% | 0.702 | 0.607 to 0.789 | 23% |
| 50 to 64 | 367 | 13% | 0.769 | 0.690 to 0.838 | 30% |
| 65 and over | 455 | 9% | 0.695 | 0.602 to 0.782 | 14% |
| Low income | 256 | 25% | 0.632 | 0.545 to 0.714 | 46% |
| Middle income | 439 | 15% | 0.734 | 0.670 to 0.795 | 38% |
| High income | 512 | 7% | 0.667 | 0.580 to 0.756 | 5% |
| Income not reported | 157 | 11% | 0.721 | 0.553 to 0.854 | 24% |

The last column shows a second problem. With one cut-off for everybody, the model finds 57% of the 18 to 34s who scored high and 5% of the high earners who did. Most of the intervals overlap, so treat small gaps between groups as noise.

Age and income move the predictions most, followed by weekday sleep, marital status and moderate exercise. That tells you what the model uses. It doesn't tell you what causes anything.

![What moves the prediction most](results/importance.png)

## Run it

```bash
uv sync
uv run python -m explainable_screening.pipeline
uv run pytest
```

The first command that needs data downloads six files from the CDC (a few MB). The whole run takes a few minutes on a laptop and writes everything in `results/`, including [report.html](results/report.html), which has three individual predictions explained.

## How it works

1. `download.py` fetches the August 2021 to August 2023 NHANES files.
2. `cleaning.py` joins them on the person number and adds up the nine questions. Codes 7 (refused) and 9 (don't know) are missing answers, and 74 of them turn up in this data. Someone who skipped any of the nine questions gets no score at all. The tests in `tests/` exist mainly to prove this.
3. `pipeline.py` sets aside a quarter of the people as the test set, tunes both models on the rest with the same folds, and only then opens the test set.
4. `calibration.py` checks whether "20% chance" really means about 20 in 100.

6,337 people have a questionnaire record; 5,455 adults answered all nine questions, and 723 of them scored 10 or more.

## What didn't work

- pandas reads a zero in these old SAS files as 5.4e-79. Nothing crashes; people who never exercise just appear to do a very small amount. `cleaning.py` turns those back into zeros, and there is a test for it.
- XGBoost was meant to earn its place clearly. It won by 0.025 in cross-validation and 0.014 on the test set, which is a small gain for a model that is much harder to explain.
- One cut-off for everyone. It finds more than half of the young adults who scored high and almost none of the high earners.

## Limits

- Everyone was surveyed once. Poor sleep and a high score can go together without either causing the other, and this model says nothing about the future.
- The survey's sampling weights are not used, so these shares describe the people in the file and not the United States.
- 882 of the 6,337 records were left out because the person wasn't an adult with nine complete answers. If people who skip questions differ from those who don't, the results miss that.
- The questionnaire score is itself a rough measure. Scoring 10+ is a common research cut-off and is not a diagnosis.
- Several groups have fewer than 50 high scorers in the test set, which is why their intervals are wide.

See [MODEL_CARD.md](MODEL_CARD.md) for what the model is and isn't for.

## Credits

Data: National Health and Nutrition Examination Survey (NHANES), August 2021 to August 2023, National Center for Health Statistics, CDC. Public domain. Code: MIT licence.
