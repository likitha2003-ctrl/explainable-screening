# Model card

## What it is

An XGBoost classifier that estimates how likely it is that a survey participant scored 10 or more on nine questions about depression. It uses 15 answers about age, sex, income, education, household, marital status, sleep, physical activity, sitting time, smoking and alcohol. It was trained on 4,091 adults from NHANES (August 2021 to August 2023) and tested on another 1,364.

## What it's for

Teaching and research: showing how to clean survey data, compare a simple and a complex model fairly, explain predictions and check results by group.

## What it isn't for

Don't use it on a person. It can't diagnose or screen, it shouldn't influence care, insurance, hiring or anything else about somebody's life, and it was never tested for those uses. It also can't tell you what would happen if someone slept more or exercised more.

## How well it does

- ROC AUC 0.735 (95% interval 0.694 to 0.771). Logistic regression gets 0.720.
- Precision-recall AUC 0.312, where random guessing gets 0.133.
- Predicted chances are off by 1.7 percentage points on average, across ten bands.
- At the cut-off used for the group table it misses most high scorers in nearly every group.

## Who it does worse for

- **People on low incomes:** AUC 0.632 (0.545 to 0.714), the lowest of any group, although they are the most likely to score high.
- **People on high incomes:** it finds 5% of those who scored 10+.
- **People aged 65 and over:** it finds 14% of them.
- **Men:** AUC 0.704, against 0.743 for women. The intervals overlap.

Race and ethnicity were not tested, and neither were disability, language or country of birth. Not testing them doesn't mean the model is fair to those groups.

## Data

Self-reported answers from one national survey in one country, collected once per person. People who refused or skipped any of the nine questions were left out. Missing lifestyle answers were filled with the middle value of the training set, plus a marker that says the answer was missing.
