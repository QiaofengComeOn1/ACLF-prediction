# Predicting acute-on-chronic liver failure within 28 days of CT

1. Split Centre 1 into training and internal testing sets (70:30), stratified by outcome. Reserve Centre 2 for external testing.
2. Extract five-slice CT features from the liver, spleen, skeletal muscle, subcutaneous fat and torso fat.
3. Fit tissue-specific PCA and select the encoder, component count and fusion method by nested cross-validation in training.
4. Fit L2-penalised logistic regression (C = 0.1) with 15 clinical variables. For the full model, add 11 CT measurements and four Inception-v3 components per tissue.
5. Apply both models unchanged to each testing set.
