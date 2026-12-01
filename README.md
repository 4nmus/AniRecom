
# AniRecom

AniRecom is an anime recommendation system written in Python.
It generates recommendations based on user preferences, previously
watched titles, ratings and feedback.

## Features

- Personalized anime recommendations
- Genre-based preference modelling
- Feedback-based recommendation updates
- Recommendation evaluation
- Automated tests

## Project structure

| File | Purpose |
|---|---|
| core.py | Main application |
| dataset_loader.py | Dataset loading |
| user_system.py | User profiles and preferences |
| evaluation.py | Recommendation evaluation |
| datasets/ | Project datasets |
| tests/ | Automated tests |

## Usage

Run the application:

```bash
python core.py
```

Select at least two liked anime titles to generate recommendations
and evaluation results.

## Evaluation

The evaluation uses a fixed random seed to hold out 20% of the
user's liked titles. The remaining titles are used to construct
the genre preference profile.

The recommendations are evaluated using:

- Precision@10
- Recall@10

## Tests

```bash
python -m unittest discover -s tests
```

## Limitations

The quality of the evaluation depends on the number of liked titles
provided by the user. Small user profiles may produce results that
are not representative of overall recommendation quality.
