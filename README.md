# Financial Transaction Fraud Detection

**AASU · DAI311 Machine Learning Lab · Fall 2026/2027 · Topic 4**

This project compares Logistic Regression and Linear SVM on credit card payments. The goal is to catch fraud while limiting the number of genuine payments sent for review.

## Download the dataset

**The dataset used in this project is available as [creditcard.csv in the PacktPublishing/Python-Machine-Learning-Bootcamp GitHub repository](https://github.com/PacktPublishing/Python-Machine-Learning-Bootcamp/blob/main/creditcard.csv).**

The CSV is about 144 MiB, which exceeds [GitHub's 25 MiB browser upload limit](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). This repository links to the file instead of including a copy.

1. Open the **creditcard.csv** link above and select **Download raw file** or **Raw**.
2. Save the file as `creditcard.csv` in the same folder as [Fraud_Detection_Balanced.ipynb](./Fraud_Detection_Balanced.ipynb).
3. Check that the file is about 144 MiB. A tiny text file containing a Git LFS pointer will not work.

The notebook reads the local CSV directly. It expects **284,807 transactions**, **31 columns** and **492 fraud cases**. In the `Class` column, 0 means genuine and 1 means fraud.

<details>
<summary>Dataset source and file verification</summary>

The data come from the ULB Machine Learning Group and Worldline. The [original dataset is on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The project CSV was prepared from [OpenML creditcard, ID 1597, version 1](https://www.openml.org/api/v1/json/data/1597) on 12 December 2026.

The GitHub copy contains the same values in the same order. Adding double quotes around the column names and class labels in the local CSV reproduces the SHA-256 hash recorded by GitHub LFS. Either file works with the notebook.

- GitHub CSV SHA-256 — `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- Local CSV SHA-256 — `a949becdc43a8a4f16cf8eff14f375e3b24ed7f885e81cab843539943f6a168a`

</details>

## Run the notebook

The project was tested with Python 3.13.7 on Windows. For a new Python environment, run these commands from the project folder.

~~~bash
python -m pip install notebook pandas numpy matplotlib scikit-learn==1.8.0 imbalanced-learn==0.14.1 sklearn-compat==0.1.7
python -m notebook
~~~

Open `Fraud_Detection_Balanced.ipynb` and select **Kernel → Restart Kernel and Run All Cells**. Tasks 7 and 8 compare the training methods. Task 11 shows a single payment, its score, the alert decision and the true label.

## Method

- Split payments by time into roughly 60% training, 20% validation and 20% testing. Payments from the same second stay together.
- Use the 28 anonymized PCA components and `log1p(Amount)` as inputs. Fit the imputer and scaler on training data only.
- Compare class weights alone with class weights plus random oversampling. Only training payments are repeated.
- Rank models by validation Average Precision (AP). Choose the cutoff that catches the most fraud while flagging at most 0.500% of genuine validation payments. Break ties by choosing fewer false alerts. This limit is a project assumption.

## Results

**Logistic Regression with class weights** had the highest validation AP at 0.756. Adding oversampling caught no extra validation frauds for either model. The oversampling experiment came after the original test evaluation, so the table shows only the two original weighted models.

| Model | Test AP | Precision | Recall | F1 | False alerts | Missed frauds |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.747 | 24.242% | 85.333% | 0.378 | 200 | 11 |
| Linear SVM | 0.653 | 23.704% | 85.333% | 0.371 | 206 | 11 |

Both models caught **64 of 75 frauds**. Logistic Regression raised six fewer false alerts. Its 264 alerts included 200 genuine payments, so each alert still needs review. The data cover only two days, which limits what these results tell us about future payments.

