# Phase 02 — Model Comparison Guide

## 1. Logistic Regression

Logistic Regression is a linear classification algorithm used to predict the probability of a breakdown warning.

- Provides a simple and interpretable baseline.
- Uses balanced class weights to address class imbalance.
- Applies L2 regularization to control model complexity.
- Hyperparameter: `C`, which controls regularization strength.

## 2. Decision Tree

Decision Tree is a tree-based algorithm that makes predictions through a sequence of decision rules.

- Splits data based on selected feature conditions.
- Can capture nonlinear relationships between sensor readings and breakdown warnings.
- Uses balanced class weights.
- Maximum depth and minimum samples per leaf help control overfitting.

## 3. Random Forest

Random Forest combines multiple decision trees to produce a more stable prediction.

- Trains multiple trees using different samples and feature subsets.
- Supports complex relationships in sensor data.
- Uses balanced class weights.
- Important hyperparameters include number of estimators, maximum depth, minimum samples per leaf and maximum features.

## 4. Gradient Boosting

Gradient Boosting builds decision trees sequentially, with each new tree helping improve the overall model.

- Learns from errors made by previous trees.
- Can capture complex patterns in sensor measurements.
- Uses balanced sample weights during training.
- Important hyperparameters include learning rate, number of estimators, tree depth and minimum samples per leaf.

## 5. Hist Gradient Boosting

Hist Gradient Boosting is also available in the model registry as an optional model.

- Uses histogram-based learning for efficient training on larger datasets.
- Supports balanced class weights.
- Internal early stopping is disabled in the implementation.
- It is optional and is not part of the default model selection list.

## 6. Handling Class Imbalance

Breakdown events are much less frequent than normal operating observations.

The implementation addresses this challenge through:
- Balanced class weights for supported classifiers.
- Balanced sample weights for Gradient Boosting.
- A Dummy Classifier baseline for reference.
- Precision and recall monitoring to understand warning performance.

## 7. Model Validation and Evaluation

Models are evaluated using chronological, expanding-window cross-validation.

This approach helps prevent future observations from entering earlier training folds.

The main evaluation metrics are:

- **PR-AUC:** Important for evaluating rare positive breakdown cases.
- **ROC-AUC:** Measures how effectively the model separates positive and negative cases.
- **Precision:** Indicates how many predicted warnings are actually positive.
- **Recall:** Indicates how many actual positive cases are detected.
- **F1-score:** Provides a balance between precision and recall.

## 8. Model Selection

The training workflow selects the best model using mean cross-validation PR-AUC. Recall is used as a tie-breaker.

After selection:
1. The decision threshold is estimated using out-of-fold training predictions.
2. The selected pipeline is refitted on the complete training partition.
3. Final evaluation is performed on the held-out chronological test partition.
4. The fitted model, metadata and evaluation metrics are saved.

The test partition is not used for hyperparameter tuning or model selection.

## 9. Conclusion

Each model provides a different approach to predicting pump breakdown warnings. Comparing linear, tree-based and boosting algorithms helps evaluate their performance on imbalanced sensor data.

The final model is selected through training-only cross-validation rather than choosing a model based on held-out test performance.
