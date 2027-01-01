# Member 3 Guide: Trees, Baselines and Evaluation
### Group 17 – Regretters

## Your Responsibilities

Your main responsibilities are:

1. **Random Forest + Gradient Boosting** – Supervised learning (Family B: Tree-based models).
2. **RL Baselines** – Implement random, weakest-topic-first, and fixed-order baselines.
3. **Evaluation** – Compare all three supervised models and the RL agent.

## Project Files

| File | Purpose |
|---|---|
| `config.py` | Configuration: paths, sample size, and random seed. |
| `01_build_dataset.py` | **SHARED:** Build the dataset from CodeNet and generate `outputs/dataset.csv`. |
| `common.py` | Shared features and evaluation metrics. |
| `02_train_trees.py` | Train your tree-based models. |
| `03_compare_models.py` | Compare all supervised models. |
| `simulator.py` | Placeholder (Member 2 will replace this). |
| `04_rl_baselines.py` | Implement baselines and evaluate RL. |
| `make_fake_data.py` | Only for testing the code. |

## Step 1: Environment Setup and Git Branch

Create a separate Git branch for your work:

```bash
git checkout -b feature/member3-trees-eval
```

Create and activate a Python virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

For Linux/Mac:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Add the following entries to `.gitignore`:

```text
venv/
outputs/
Project_CodeNet/
fake_codenet/
*.tar.gz
```

## Step 2: Test the Code Without the Real Dataset

First, generate fake data:

```bash
python make_fake_data.py
```

Set the dataset directory.

For Windows PowerShell:

```powershell
$env:CODENET_DIR="fake_codenet"
```

For Linux/Mac:

```bash
export CODENET_DIR=fake_codenet
```

Run the following scripts:

```bash
python 01_build_dataset.py
python 02_train_trees.py
python 03_compare_models.py
python 04_rl_baselines.py
```

**Important:** Fake dataset results must NOT be included in the final project report. Fake data is only for testing whether the code works correctly.

## Step 3: Download the Real Dataset

Download the Project CodeNet dataset.

Dataset size:
- Approximately 8 GB compressed.
- The extracted dataset will require significantly more disk space.

Download link:

https://dax-cdn.cdn.appdomain.cloud/dax-project-codenet/1.0.0/Project_CodeNet.tar.gz

Extract only the required files using Python-compatible system tar:

```bash
tar -xzf Project_CodeNet.tar.gz --wildcards "Project_CodeNet/metadata/*" "Project_CodeNet/problem_descriptions/*" "Project_CodeNet/data/*/Python/*"
```

For Windows, remove `--wildcards` if the installed tar version does not support it.

If the extracted folder names are different, update the paths in the configuration or relevant scripts.

Set `CODENET_DIR` to the `Project_CodeNet` directory.

Start with:

```text
MAX_USERS = 500
```

After confirming that everything works, increase it to:

```text
MAX_USERS = 5000
```

## Step 4: Build the Dataset

Run:

```bash
python 01_build_dataset.py
```

Important dataset requirements:

- Each row represents a user's first attempt at solving a particular problem.
- All features must be calculated using previous submissions only. This prevents data leakage.
- Split the users into 80% training and 20% testing.
- All three group members must use the exact same `dataset.csv`.

Check the following:

1. Examine the printed topic words and assign suitable names to the five topics.
2. Check whether the dataset contains at least 5,000 rows.
3. If the parsing rate is very low, investigate whether the problem is caused by Python 2 code or incorrect file paths.

## Step 5: Train the Tree-Based Models

Run:

```bash
python 02_train_trees.py
```

Training requirements:

- Use 5-fold GroupKFold cross-validation based on users.
- Perform a small hyperparameter grid search.
- Select the classification threshold using training data only.
- Keep the test set completely separate.
- Select the winning model based on cross-validation AUC, not test-set performance.

Expected output files:

```text
tree_results.csv
confusion_matrix.png
feature_importance.png
group_scores.csv
tree_model.joblib
```

## Step 6: Compare Models Developed by Other Members

Member 1 (LSTM) and Member 2 (Logistic Regression) must generate the following prediction files:

```text
outputs/preds_lstm.csv
outputs/preds_logreg.csv
```

Required columns:

| Column | Description |
|---|---|
| `row_id` | Unique test row identifier. |
| `y_true` | Actual target value. |
| `p` | Predicted probability. |
| `threshold` | Classification threshold. |

These files must contain test-set rows only.

After all prediction files are available, run:

```bash
python 03_compare_models.py
```

This script will compare all supervised models.

## Step 7: Evaluate RL Baselines

Run:

```bash
python 04_rl_baselines.py
```

Initially, use the placeholder `simulator.py`.

When Member 2 completes the actual simulator, replace the placeholder with the final implementation.

Add the Q-learning/DQN policy to the `POLICIES` collection using the following function structure:

```python
policy(state, t, rng)
```

Evaluation requirements:

- All policies must use the same learners.
- All policies must use the same random seeds.
- Compare the RL agent against all baseline strategies.

The baseline strategies are:

1. Random selection.
2. Weakest-topic-first selection.
3. Fixed-order selection.

## Step 8: Commit and Push Your Work

Add the relevant project files:

```bash
git add *.py requirements.txt GUIDE.md .gitignore
```

Commit your changes:

```bash
git commit -m "Member 3: tree models, baselines, evaluation"
```

Push your branch to GitHub:

```bash
git push -u origin feature/member3-trees-eval
```

## Report and Viva Preparation

### 1. Why Use Tree-Based Models?

Tree-based models can identify non-linear relationships between features.

They can also handle different types of features without requiring feature scaling.

### 2. Random Forest vs Gradient Boosting

**Random Forest:**
- Builds multiple independent decision trees.
- Combines their predictions through averaging or voting.
- Helps reduce variance and overfitting.

**Gradient Boosting:**
- Builds trees sequentially.
- Each new tree attempts to correct errors made by previous trees.
- Gradually improves the overall model.

### 3. Why Use F1-Score and AUC?

When the dataset contains imbalanced classes, accuracy can be misleading.

A model may achieve high accuracy simply by predicting the majority class.

Therefore:
- F1-score evaluates the balance between precision and recall.
- AUC measures how well the model distinguishes between positive and negative classes.

Both metrics provide useful information when evaluating classification models.

### 4. Data Leakage Prevention

The project must prevent data leakage through:

- Using only historical submissions to calculate features.
- Splitting the dataset based on users.
- Calculating `problem_ease` using training users only.

This ensures that the model does not gain access to information from the test data.

### 5. Permutation Feature Importance

Permutation importance measures how much model performance decreases when a particular feature is randomly shuffled.

For example, if shuffling a feature causes a significant decrease in AUC, that feature is likely important to the model.

### 6. Limitations

The project has several limitations:

- CodeNet users may not represent ordinary university students.
- Topic identification is based on clustering.
- The simulation results do not prove that real students will improve their learning outcomes.

## Important Points to Discuss with the Group

### 1. CodeNet Problem Rating

The `rating` column in CodeNet's `problem_list.csv` may be empty.

This issue has also been discussed in:

https://github.com/IBM/Project_CodeNet/issues/65

Our implementation uses `problem_ease` instead.

Mention this limitation in the project presentation and report.

### 2. Topic Clustering

The topics generated through clustering may not necessarily represent actual Python programming concepts such as recursion or strings.

Discuss how the generated topics should be interpreted.

### 3. Error Types

- Python compilation errors are relatively uncommon.
- Runtime errors should also be considered as a separate error category.

### 4. Weakest-Topic-First Baseline

The weakest-topic-first strategy may perform very well.

If the RL agent does not outperform this baseline, report the results honestly.

Do not claim that the RL agent is better if the experimental results do not support that conclusion.

This should also be addressed during the project presentation.