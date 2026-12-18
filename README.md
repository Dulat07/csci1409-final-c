# CSCI1409 Final Project — Option C

## Task

Five-class sentiment classification of Kazakh and Russian product reviews.

## Labeling rules

- 0: Very negative — strong dissatisfaction.
- 1: Negative — overall dissatisfaction.
- 2: Neutral — balanced or neither positive nor negative.
- 3: Positive — overall satisfaction.
- 4: Very positive — strong satisfaction.

Ambiguous reviews are excluded. Duplicate reviews and personal
information are removed before publication.

## Instructor reference demonstration

This demonstration uses external reference data.

- Training data: data/reference/instructor_training_sources.txt
- Reference data: data/reference/instructor_reference_sources.txt
- Experiment log: experiments.csv
- Learning curves and confusion matrices: plots/
- Saved predictions and metrics: predictions/
- Inference demo: notebooks/instructor_inference.ipynb
- Trained weights: https://github.com/Dulat07/csci1409-final-c/releases/tag/instructor-demo-weights

## Recompute reference metrics

python evaluate_instructor_reference.py --saved-only
