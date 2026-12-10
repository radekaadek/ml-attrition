# Regularised Factorization Machines for Interpretable Employee Attrition Prediction on Small Tabular Data

## Abstract

This work investigates how well a compact neural network can perform in line with a gradient boosted black box, and still be interpretable. We also assess which methods enable such a network to generalise effectively from limited information. We fit a second order Factorization Machine (a type of shallow neural network) to the IBM HR Analytics data (1,470 individuals, 16.1% left). The network comprises an embedding layer which is passed to a pairwise pooling layer and a linear layer. Network parameters are optimised using Adam to minimise the log-loss. Weight decay, i.e. ℓ2-regularisation, is independently applied to the linear and embedding layers. Embeddings are restricted to a low dimensionality. Hyper-parameters are chosen via nested cross-validation. The FM is compared to ℓ2-regularised logistic regression, an Explainable Boosting Machine (EBM), and XGBoost analysed using SHAP. Comparisons are made via 3×5-fold repeated stratified cross-validation. Significance is assessed by a corrected resampled t-test. Regularisation strongly affects the FM. Lightly regularised, it achieves ROC-AUC 0.803 but performs significantly less well than the EBM. However, the hyper-parameter-optimised FM obtains ROC-AUC 0.831, matching all baseline models (EBM 0.838, LR 0.833, XGBoost 0.824; no significant differences). The most highly regularised embedding is selected using the validation data. Consequently, the network captures only limited interaction information. All the interpretable models highlight similar key factors for leaving: working extra hours, frequent business travel, being single, poor job satisfaction, multiple previous employers and lack of stock options.

## Introduction

Businesses incur costs when employees resign. Alongside this, firms also suffer from loss of knowledge. Human resource analytics develops models to predict which staff are at high resignation risk. It is important to not only identify which individuals are at risk, but also to understand the underlying reason(s). This matters because the factors affecting retention (such as workload, salary and progression) operate on reasons, not numerical outputs. Ideally then, models used to inform human resource practice should be both interpretable and effective.

Neural networks are highly adaptable. However, HR data sets are typically both small (a couple of thousand data points) and narrow (a small number of, often low-quality, features). Large neural networks are prone to overfitting and, in addition, are not amenable to scrutiny. Rudin [1] claims that, where the consequences of an incorrect model are significant, an interpretable model should be favoured if it is as effective as a black box.

Research objectives. We investigate (i) if an interpretable, shallow neural network model, namely a Factorization Machine [2], can achieve similar predictive performance to a black box boosted tree model for resignation prediction; (ii) which generalisation techniques the FM requires for a 1,470 point data set; and (iii) if the model's explanations align with those of alternative models. Our work includes:

- construction of a PyTorch neural network implementing an FM with separate weight decay for linear and embedding layers; use of a low-rank embedding; and a nested cross-validation approach to model selection. This was compared to three baseline models using repeated cross-validation and a corrected significance test;
- demonstration that it is the level of regularisation rather than the model type that controls the out-of-sample performance of an FM;
- a precise method for additively decomposing the FM logit into feature-level contributions. Global importance values were then compared between models.

## Related Work

Factorization Machines are a type of neural network. FMs were developed by Rendle [2], and utilise a factorised inner product ⟨v_i, v_j⟩ to represent each pair-wise relationship. An FM is equivalent to a network with an embedding layer and a static bi-interaction pooling layer. Neural FMs [3] and DeepFM [4] add multi-layer perceptrons on top of this. Typically, FMs are applied to large, and sparse, recommendation data. However, there has been relatively little research concerning their application to small tabular data.

Generalisation. Weight decay constrains the magnitude of weights and so alleviates over-fitting [5]. Factorisation provides a further regularising mechanism by sharing parameters between pairs. In tree ensembles, bagging [6], shrinkage and sub-sampling serve as regularisers in the same way.

Interpretable models. Generalised additive models [7] represent the logit as a sum of feature-specific shape functions. The EBM [8], [9], [10] employs bagged, cyclically boosted, small trees to fit these functions and also includes a limited number of pairwise interaction terms. SHAP [11] is an approach for interpreting black boxes post hoc.

## Data

This work uses the IBM HR Analytics Employee Attrition dataset (Kaggle). It is a simulated data set with 1,470 employees produced by IBM data scientists. Following removal of non-informative and non-varying variables, there are 30 explanatory variables (17 quantitative/ordinal and 13 nominal). The outcome variable (Attrition) has 16.1% positive instances (237 people left the company). Both FM and LR involve standardisation of quantitative variables and one-hot encoding of nominal variables within the training fold. This produces a total of 51 inputs. Table I highlights that basic aggregate information provides powerful insights.

## Methods

### Factorization Machine network

Given input x ∈ ℝ^d, the network outputs [Equation 1]. Here p = σ(ẑ) is the sigmoid of ẑ. The bracket corresponds to the pairwise inner product terms Σ_{i<j} ⟨v_i, v_j⟩ x_i x_j. Thus the network has O(kd) complexity. Within the network, the embedding is a matrix V ∈ ℝ^(d×k). The bracket represents bi-interaction pooling [3], and b and w provide a linear skip connection. We set the initial values of w to 0 and draw each component of V from N(0, 0.05²). Full-batch Adam [12] with learning rate 0.02 is used to train the model for 200 epochs. The loss function is [Equation 2].

Generalisation. (1) Weight decay can be applied independently to the linear weights and the embedding (λ_w and λ_V respectively). This allows the model to retain main effects, whilst regularising interactions. (2) The rank of VVᵀ is restricted by the embedding dimension k. (3) Inner 3-fold cross-validated ROC-AUC is used within each outer cross-validation training fold to select hyper-parameters k ∈ {2, 4, 8}, λ_w ∈ {10⁻², 10⁻¹, 1} and λ_V ∈ {1, 10} (total 18 options). Importantly, the test fold is never used for hyper-parameter selection. (4) Repeated outer cross-validation provides a reliable and variance-aware assessment of generalisation performance.

Model interpretation. By evenly distributing the effect of a pair of variables between them, precise column-wise attributions can be obtained: [Equation 3]. A summation across the one-hot encoded columns of a nominal variable leads to an attribution for each original variable.

### Baselines

LR: logistic regression with ℓ2 regularisation (C = 0.1) using the same features as the FM. EBM: up to 10 two-way interactions, 8 outer bags (bagging [6]), using InterpretML [10]. XGBoost: 300 depth-3 trees, learning rate 0.03, row and column subsampling 0.8. Trees are explained using TreeSHAP [11]. Hyper-parameters for EBM and XGBoost were pre-specified.

### Evaluation

We perform 3×5-fold repeated stratified cross-validation (15 folds, seed 42). All models share the same train/test divisions. Evaluation metrics include ROC-AUC, PR-AUC, balanced accuracy and F1 for the top 16.1% of scores (prevalence) and precision and recall for the top 20%. To compare AUCs, we apply the Nadeau–Bengio corrected resampled t-test [13], which takes into account shared training data. For interpretation, we re-train all models on the whole dataset and derive a feature-wise normalised importance (mean absolute contribution). Rankings are then compared using Spearman's ρ. Code, results and graphics can be found in the project GitHub repository.

## Results

### Predictive performance

CV results are shown in Table II. The AUC values for the four models are all within 0.014 of one another, which is much less than the typical inter-fold standard deviation of around 0.03. Corrected significance analysis (Table III) also shows there is no significant difference between models. The largest difference, between EBM and XGBoost, is not significant (p = 0.096). Highlighting the top 20% of staff identifies 63–65% of people who leave, compared to 20% identified at random using the same method.

### Effect of regularisation on the FM

Regularisation was important. An initial FM model with a reduced range of low penalties produced an AUC of just 0.803, which was significantly poorer than that of EBM (p = 0.028). Increasing the penalties helped to reduce this difference (0.831). For the full data, nested selection identifies k = 2, a moderate linear penalty (λ_w = 0.1) and maximum embedding penalty (λ_V = 10). This suggests a near-additive model. Indeed, the largest interaction effect learnt (0.008 log-odds) is an order of magnitude smaller than the main effects. Further, all top FM interactions involve age and tenure related variables. As such, the interactions largely reflect collinearity and not behavioural interaction. This is also apparent in the tree models. Here, although EBM training AUC is high (0.93), the CV AUC is lower (0.84). Further, the most important EBM interactions relate to noisy rate variables. Given 237 positive examples, much of the model's capacity beyond additivity relates to modelling noise.

### Drivers of attrition

Across all models, OverTime is most important (11–14% of total importance, Fig. 2). The EBM shape functions (Fig. 1) are clear and predominantly monotone. OverTime contributes +1.2 log-odds (compared to −0.5 for none); travelling frequently +0.7 (−0.8 for non-travellers), 5+ previous employers +0.6 to +0.8, being single +0.4 and lack of stock options +0.3. The risk decreases with age up to the early 30s. Good environmental satisfaction is also a protective factor. Sales Representatives are amongst the most risky roles. Conversely, Research Directors and Managers are some of the least risky.

### Agreement of explanations

There are two clusters of importance. Both the tree based models (EBM and XGBoost-SHAP) have high consensus (Spearman's ρ = 0.87), with 9 of the 10 most important variables in common. Likewise, there is good consensus between the linear-in-input models (FM and LR; ρ = 0.82). Consensus is less strong between these clusters (FM and SHAP, ρ = 0.43; FM and EBM, ρ = 0.71). This demonstrates that the regularised FM neural network can be treated as a linear model with a minor low-rank adjustment. Over 10 bootstrapped re-fits, OverTime is always in the top 5 most important variables for the FM model. MaritalStatus is in the top 5 in 80% and BusinessTravel in 70%. However, variables outside the top 3 differ across re-fits.

## Conclusion

With a shallow Factorization Machine, separate weight decay and low embedding size, along with a nested approach to model selection, a model can achieve as good a result as XGBoost (AUC 0.831 vs. 0.824). It can also achieve similar results to interpretable models. Further, the log-odds can be broken down into individual feature contributions. Conclusions can be drawn from the responses to the research questions as follows.

(i) The regularised Factorization Machine can achieve a similar level of model performance to the boosted tree model. Differences between models are not statistically significant. Interpretable models can be as accurate as XGBoost. In addition, basic logistic regression is also a suitable baseline model. This holds for a relatively simple and mostly additive problem and may not always be the case.

(ii) The Factorization Machine can only be as good as the other models when heavily regularised. Without enough regularisation, it overfits and the AUC is reduced by around 0.03. Compared to the interaction structure, both weight decay and low rank were more important in determining model performance. For the current data size, tuning the regularisation parameters is more important than choosing the model type. Although deeper Factorization Machine models (such as NFM or DeepFM [3], [4]) can be employed to increase model capacity, without additional regularisation techniques (for example, dropout or early stopping) these are unlikely to function well.

(iii) The Factorization Machine produces explanations that are very similar to those of logistic regression and less so to those of the tree models. All models emphasised that overtime was the most important variable in predicting staff turnover. Other important variables include business travel, marital status, staff satisfaction, job-hopping and stock options. As these are association models, these variables should be treated as hypotheses to guide decision making. Overtime can signal understaffing and stock options can be given to staff believed to wish to continue working for the company. Age and marital status are also important and so including these in staff retention models could induce bias. Additive models emphasise these associations. Nevertheless, a thorough examination of fairness should still be conducted before applying models in practice.

There are several limitations to these conclusions. Firstly, the data is small, cross-sectional and simulated. Neither EBM nor XGBoost was tuned. Furthermore, the ideal λ_V value lies at the edge of the tested parameter space. Probability calibration was not analysed. Given the 15 inter-linked folds, there is reduced statistical power and so failure to find a statistically significant difference between models does not definitively show that they are equivalent. Further analysis of more complex Factorization Machines with increased regularisation will be explored in future work.
