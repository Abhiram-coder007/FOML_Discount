# Term Project Selection 2026

As discussed in class, please propose a project involving practical objective(s) and real-world (downloadable) dataset/s. It is expected that you have conducted internet search and employed other means of research to identify such a project and convinced yourselves (and us, later) that machine learning (ML) should be the best approach to tackle those problems. Please compile project idea and answer the following questions. If you have any questions or need assistance, feel free to reach out to the TAs.

***NOTE 1: The AI/ML topics explored during the project need not be limited to the ones covered in class.***

***NOTE 2: Projects have to be completed individually. We expect the problem statements to be different, even when the same datasets are furnished by multiple students.***

## Project Proposal

## Domain/Area of the proposed project (few words) \*

E-Commerce Analytics, Probability Calibration, and Cost-Sensitive Learning

## Provide a title/heading for the proposed project (few words) \*

Calibrated Purchase Probability and Profit-Optimal Discounting in E-Commerce

## Brief description along with motivation/relevance of the proposed project (If solved, what difference will your work make (improved understanding is an acceptable goal)? Answer while providing the full context.) \*

Online retailers currently offer the same discount to all customers. This can result in wasted discount on customers who would have purchased regardless. A Buy / No Buy model can provide some insight, but it does not provide information about the proximity of a customer to purchase. XGBoost and Random Forest can provide strong insight into a customer’s browsing behavior, but the model outputs are not well-calibrated probabilities. In this project, I will calibrate the model outputs to be well-calibrated probabilities and then use these in an expected profit model. The objective is to offer discount to customers (5%, 10%, 15%) who are on the fence about purchase in order to maximize profit. Since there are no discount responses in the data, I will use a assumed lift function to model the impact of a discount and then test this via simulation. I will also examine the sensitivity of the results to changes in the assumed model.

## Specific objectives/goals of the project (max 3 sentences) \*

1\. Build features from session-behavior and compareLogistic Regression, Random Forest, and XGBoost (with SVM and Naive Bayes as optional extras) using class-weighting and SMOTE.  2\. Calibrate model outputs into true probabilities using Platt Scaling and Isotonic Regression, evaluated via Brier Score and Expected Calibration Error (ECE). 3\. Build an expected-profit rule that picks a discount tier for each user from the calibrated probability, and compare simulated profit against no-discount and flat-discount baselines.

## Downloadable link to dataset (a project is unacceptable without this \+ we should have permission to download) \*

[https\://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip)

## Description of the dataset  \*

Contains 12,330 e-commerce sessions over one year from distinct users. It has 10 numerical features (page counts and durations for Administrative, Informational, and Product pages, plus BounceRates, ExitRates, PageValues, and SpecialDay) and 7 categorical features (Month, VisitorType, Weekend, OperatingSystems, Browser, Region, TrafficType). The target Revenue is binary (84.5% No Purchase, 15.5% Purchase).

## Why do you think the dataset should be adequate for the proposed objectives?  \*

The dataset has 12,330 shopping sessions collected over one year, each from a different user. There are 10 numerical features (page counts and time spent on Administrative, Informational, and Product pages, plus BounceRates, ExitRates, PageValues, and SpecialDay) and 7 categorical features (Month, VisitorType, Weekend, OperatingSystems, Browser, Region, TrafficType). The target is Revenue, which says whether the session ended in a purchase. About 84.5% of sessions are No Purchase and 15.5% are Purchase.

## Challenges anticipated  \*

1\. Class imbalance: with 84.5% non-buyers, a model can look accurate just by predicting No Buy every time.

2\. Distorted probabilities: tree models give uncalibrated scores, and SMOTE changes the class balance, which shifts the probabilities.

3\. Correlated and skewed features: BounceRates and ExitRates are strongly correlated (r \> 0.90), and the duration features are heavily right-skewed.

4\. Leakage and missing data: PageValues, BounceRates, and ExitRates are session-level values that may not be available when a discount decision is made, and the dataset has no discount or order-value information.

## How do you expect to meet those challenges? (Answer from an AI/ML perceptive.)

## 

## \*

I will apply a log(1+x) transform to the skewed duration features, create ratio features such as time per page, and use L1/L2 regularization to deal with correlated features. For imbalance, I will compare class-weighting with SMOTE, and I will calibrate on a validation set that was not resampled so the probabilities stay realistic. To check for leakage, I will run the models with and without PageValues, BounceRates, and ExitRates. For the missing discount data, I will state my assumptions (margin, order value, lift) clearly and run a sensitivity analysis. I will evaluate with PR-AUC, Brier Score, and ECE, and then choose discount tiers that give the highest expected profit.

