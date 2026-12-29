# Compare weighted soft voting with a linear classifier

The SVM needs a calibration stage to expose probabilities. Soft voting combines these with logistic and forest probabilities in a 2 to 2 to 1 ratio. These are heuristic weights. The final average has no separate calibration step.

In the recorded Davidson split the ensemble traded hate-class recall for higher precision compared with logistic regression. The included comparator is important because a more complicated model did not lead on macro F1. See the model card for counts and limits.
