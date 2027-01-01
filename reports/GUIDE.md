# MEMBER 3 – IMPLEMENTATION AND EVALUATION GUIDE
### Group 17 – Regretters
**Project Area:** Tree-Based Supervised Learning, RL Baselines and Model Evaluation

---

## 1. Overview of Responsibilities

As Member 3, my main responsibility is to implement tree-based machine learning models, develop Reinforcement Learning (RL) baseline strategies, and evaluate the performance of all models developed by the group.

My responsibilities are divided into three main areas:

| No. | Responsibility | Description |
|---|---|---|
| 01 | Tree-Based Models | Implement Random Forest and Gradient Boosting algorithms. |
| 02 | RL Baselines | Implement Random, Weakest-Topic-First and Fixed-Order strategies. |
| 03 | Model Evaluation | Compare the performance of all three supervised models and the RL agent. |

---

## 2. Project File Structure

The following files are required for implementing Member 3's responsibilities.

| File Name | Purpose |
|---|---|
| `config.py` | Stores project configurations, dataset paths, sample sizes and random seeds. |
| `01_build_dataset.py` | Shared script used to generate the dataset from Project CodeNet. |
| `common.py` | Contains shared feature-processing functions and evaluation metrics. |
| `02_train_trees.py` | Implements and trains Random Forest and Gradient Boosting models. |
| `03_compare_models.py` | Compares the performance of all supervised learning models. |
| `simulator.py` | Simulation environment initially provided as a placeholder by Member 2. |
| `04_rl_baselines.py` | Implements RL baseline strategies and evaluates the RL agent. |
| `make_fake_data.py` | Generates fake data for testing the project without the real dataset. |

---

## 3. Environment Setup

### 3.1 Create a Git Branch

Create a separate branch for Member 3's development work.

```bash
git checkout -b feature/member3-trees-eval
```

### 3.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 3.4 Configure .gitignore

Add the following entries to `.gitignore` to prevent unnecessary files and large datasets from being uploaded to GitHub.

```text
venv/
outputs/
Project_CodeNet/
fake_codenet/
*.tar.gz
```

---

## 4. Testing Without the Real Dataset

Before downloading the actual Project CodeNet dataset, test the project using generated fake data.

### Step 1: Generate Fake Data

```bash
python make_fake_data.py
```

### Step 2: Configure the Dataset Path

For Windows PowerShell:

```powershell
$env:CODENET_DIR="fake_codenet"
```

For Linux / macOS:

```bash
export CODENET_DIR=fake_codenet
```

### Step 3: Execute the Project Scripts

```bash
python 01_build_dataset.py
python 02_train_trees.py
python 03_compare_models.py
python 04_rl_baselines.py
```

**Important:** Fake data is only intended for testing the implementation. Results obtained using fake data must not be included in the final research report.

---

## 5. Downloading the Real Dataset

The project uses the IBM Project CodeNet dataset.

**Dataset download:**

https://dax-cdn.cdn.appdomain.cloud/dax-project-codenet/1.0.0/Project_CodeNet.tar.gz

The compressed dataset is approximately 8 GB. Extracting it requires significantly more storage space.

### 5.1 Extract the Required Files

Use the following command:

```bash
tar -xzf Project_CodeNet.tar.gz --wildcards "Project_CodeNet/metadata/*" "Project_CodeNet/problem_descriptions/*" "Project_CodeNet/data/*/Python/*"
```

On Windows, remove the `--wildcards` option if the installed tar version does not support it.

If the extracted directory structure differs, update the relevant paths in the configuration files.

### 5.2 Configure Dataset Size

Set `CODENET_DIR` to the extracted `Project_CodeNet` directory.

Initially, use:

```python
MAX_USERS = 500
```

After confirming that the dataset generation process works correctly, increase the value to:

```python
MAX_USERS = 5000
```

---

## 6. Dataset Generation

Execute:

```bash
python 01_build_dataset.py
```

### 6.1 Dataset Requirements

The generated dataset must satisfy the following conditions:

1. Each row represents a user's first attempt at solving a particular programming problem.
2. Features must be calculated using historical submissions only.
3. Future submission information must not be used when generating features.
4. Users must be divided into 80% training and 20% testing groups.
5. All three group members must use the same generated `dataset.csv`.

### 6.2 Dataset Validation

After generating the dataset, verify the following:

- Check whether the dataset contains at least 5,000 rows.
- Examine the generated topic words.
- Assign meaningful names to the five identified topics.
- Investigate low parsing rates, particularly issues involving Python 2 code or incorrect file paths.

**Expected Output:**

```text
outputs/
    dataset.csv
```

---

## 7. Tree-Based Model Implementation

The main supervised learning responsibility is implementing two tree-based algorithms:

- Random Forest Classifier
- Gradient Boosting Classifier

Execute:

```bash
python 02_train_trees.py
```

### 7.1 Model Training Requirements

The implementation must follow these requirements:

1. Use 5-fold GroupKFold cross-validation.
2. Group the data according to users to prevent user-level data leakage.
3. Perform a small hyperparameter grid search.
4. Select the classification threshold using training data only.
5. Keep the test dataset completely separate during model selection.
6. Select the winning model based on cross-validation AUC rather than test-set performance.

### 7.2 Expected Output Files

```text
outputs/
    tree_results.csv
    confusion_matrix.png
    feature_importance.png
    group_scores.csv
    tree_model.joblib
```

### 7.3 Model Comparison

**Random Forest**

- Creates multiple independent decision trees.
- Combines their predictions using averaging or voting.
- Helps reduce model variance.
- Can capture complex, non-linear relationships.

**Gradient Boosting**

- Builds decision trees sequentially.
- Each new tree attempts to correct errors made by previous trees.
- Gradually improves predictive performance.
- Can capture complex relationships between features.

Both algorithms will be evaluated to identify the best-performing tree-based model.

---

## 8. Comparing All Supervised Learning Models

The project includes three supervised learning approaches developed by different group members.

| Member | Model | Learning Approach |
|---|---|---|
| Member 1 | LSTM | Deep Learning |
| Member 2 | Logistic Regression | Linear Supervised Learning |
| Member 3 | Random Forest / Gradient Boosting | Tree-Based Supervised Learning |

Member 1 and Member 2 must generate their prediction files.

Required files:

```text
outputs/preds_lstm.csv
outputs/preds_logreg.csv
```

### 8.1 Required Prediction Format

Both files must contain the following columns:

| Column | Description |
|---|---|
| `row_id` | Unique identifier for each test observation. |
| `y_true` | Actual target value. |
| `p` | Predicted probability. |
| `threshold` | Classification threshold selected using training data. |

Only test-set predictions should be included.

### 8.2 Execute Model Comparison

Once all prediction files are available, execute:

```bash
python 03_compare_models.py
```

This script compares the supervised models using consistent evaluation metrics.

---

## 9. Reinforcement Learning Baseline Evaluation

Another important responsibility is evaluating the RL agent against different baseline strategies.

Execute:

```bash
python 04_rl_baselines.py
```

Initially, the project will use the placeholder `simulator.py`.

Once Member 2 completes the actual simulation environment, replace the placeholder with the final implementation.

### 9.1 Baseline Strategies

Three baseline strategies must be implemented.

**1. Random Selection**

Selects the next learning topic randomly without considering the learner's weaknesses.

**2. Weakest-Topic-First**

Selects the topic in which the learner currently has the lowest performance.

**3. Fixed-Order Selection**

Selects learning topics according to a predefined sequence.

### 9.2 RL Agent Integration

The Q-learning or DQN policy should be integrated into the `POLICIES` collection.

Use the following function structure:

```python
policy(state, t, rng)
```

### 9.3 Fair Evaluation Requirements

To ensure a fair comparison:

- All policies must use the same learners.
- All policies must use identical random seeds.
- All policies must be evaluated under the same simulation conditions.
- The RL agent must be compared against all three baseline strategies.

The objective is to determine whether the RL agent provides better learning-topic recommendations than traditional baseline approaches.

---

## 10. Model Evaluation Metrics

The following evaluation metrics should be considered when comparing supervised learning models.

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correctly classified observations. |
| Precision | Measures how many predicted positive observations are actually positive. |
| Recall | Measures how many actual positive observations are correctly identified. |
| F1-Score | Provides a balance between precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between positive and negative classes. |

### Why F1-Score and ROC-AUC?

Accuracy can be misleading when the dataset contains imbalanced classes.

For example, a model may achieve high accuracy by predicting the majority class most of the time.

F1-score provides a balance between precision and recall, while ROC-AUC measures the model's ability to distinguish between different classes.

Therefore, both metrics are important when evaluating the supervised learning models.

---

## 11. Important Research Considerations

### 11.1 Preventing Data Leakage

Data leakage must be avoided throughout the project.

The following practices must be followed:

- Use historical submissions only when calculating features.
- Split the dataset according to users.
- Calculate `problem_ease` using training users only.
- Select classification thresholds using training data.
- Never use test-set performance to select the winning model.

These practices ensure a more reliable evaluation of the models.

### 11.2 Permutation Feature Importance

Permutation importance is used to identify the importance of individual features.

The process involves randomly shuffling the values of a particular feature and measuring the resulting decrease in model performance.

If shuffling a feature causes a significant decrease in AUC, that feature is considered important to the model.

### 11.3 Dataset Limitations

The Project CodeNet dataset has several limitations:

- CodeNet users may not represent ordinary university students.
- Topic identification depends on clustering techniques.
- The generated topics may not directly represent traditional programming concepts.
- Simulation results alone cannot prove that real students will improve their learning outcomes.

These limitations should be clearly discussed in the final report.

---

## 12. Important Points to Discuss with the Group

### 12.1 CodeNet Problem Rating

The `rating` column in CodeNet's `problem_list.csv` may be empty.

This issue has also been discussed in the following GitHub issue:

https://github.com/IBM/Project_CodeNet/issues/65

Therefore, the project implementation uses `problem_ease` instead.

This limitation should be mentioned in the final report and presentation.

### 12.2 Topic Clustering

The topics generated through clustering may not necessarily represent specific Python programming concepts such as:

- Recursion
- Strings
- Arrays
- Object-Oriented Programming

The generated clusters should be interpreted according to their actual characteristics.

### 12.3 Error Classification

Consider the following error-related observations:

- Python compilation errors are relatively uncommon.
- Runtime errors should also be considered as a separate error category.

### 12.4 Weakest-Topic-First Baseline

The Weakest-Topic-First strategy may perform very well because it directly focuses on the learner's weakest areas.

If the RL agent does not outperform this baseline, the results must be reported honestly.

The project must not claim that the RL agent is superior unless the experimental results support that conclusion.

---

## 13. GitHub Submission

After completing the implementation and testing, commit and push the changes to the dedicated Git branch.

### Step 1: Add Files

```bash
git add *.py requirements.txt GUIDE.md .gitignore
```

### Step 2: Commit Changes

```bash
git commit -m "Member 3: tree models, baselines, evaluation"
```

### Step 3: Push to GitHub

```bash
git push -u origin feature/member3-trees-eval
```

---

## 14. Final Implementation Checklist

Before considering Member 3's responsibilities complete, verify the following:

| No. | Task | Status |
|---|---|---|
| 01 | Create the Git development branch. | ☐ |
| 02 | Configure the Python virtual environment. | ☐ |
| 03 | Test the scripts using fake data. | ☐ |
| 04 | Generate the real CodeNet dataset. | ☐ |
| 05 | Validate dataset features and topic clusters. | ☐ |
| 06 | Implement Random Forest. | ☐ |
| 07 | Implement Gradient Boosting. | ☐ |
| 08 | Perform GroupKFold cross-validation. | ☐ |
| 09 | Generate feature importance and confusion matrix visualizations. | ☐ |
| 10 | Compare all three supervised learning models. | ☐ |
| 11 | Implement the three RL baseline strategies. | ☐ |
| 12 | Integrate the final RL simulator. | ☐ |
| 13 | Evaluate the RL agent against the baselines. | ☐ |
| 14 | Document results and limitations. | ☐ |
| 15 | Commit and push the completed work to GitHub. | ☐ |

---

### Expected Final Outcome

By completing these responsibilities, Member 3 will contribute:

1. Two trained tree-based supervised learning models.
2. A complete comparison of all three supervised learning approaches.
3. Three RL baseline strategies.
4. An evaluation framework for comparing the RL agent against baseline strategies.
5. Performance metrics, visualizations and experimental results.
6. A documented analysis of model performance, research limitations and findings.

**Group 17 – Regretters**  
*Trees | Baselines | Evaluation*
