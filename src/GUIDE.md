# Member 3 Guide: Trees, Baselines, Evaluation (Group 17 - Regretters)

## Oyage wada kotasa
1. Random Forest + Gradient Boosting (supervised, family B/tree)
2. RL baselines: random, weakest-topic-first, fixed order
3. Evaluation: models 3ma + RL agent compare karana eka

## Files
| File | Karanne |
|---|---|
| config.py | paths, sample size, seed |
| 01_build_dataset.py | **SHARED**: CodeNet -> outputs/dataset.csv |
| common.py | features, metrics |
| 02_train_trees.py | oyage models |
| 03_compare_models.py | models okkoma compare |
| simulator.py | placeholder (Member 2 replace karanawa) |
| 04_rl_baselines.py | baselines + RL evaluation |
| make_fake_data.py | code test karanna witharai |

## Step 1: Setup + git branch
    git checkout -b feature/member3-trees-eval
    python -m venv venv
    venv\Scripts\activate          (Linux/Mac: source venv/bin/activate)
    pip install -r requirements.txt

.gitignore ekata danna: venv/  outputs/  Project_CodeNet/  fake_codenet/  *.tar.gz

## Step 2: Code eka test karanna (dataset nathuwa)
    python make_fake_data.py
    set CODENET_DIR=fake_codenet        (PowerShell: $env:CODENET_DIR="fake_codenet")
    python 01_build_dataset.py
    python 02_train_trees.py
    python 03_compare_models.py
    python 04_rl_baselines.py
Linux/Mac: export CODENET_DIR=fake_codenet
Fake data results report ekata **danna epa**.

## Step 3: Real dataset eka
Download (~8GB compressed; extract karama godak loku, disk space balanna):
https://dax-cdn.cdn.appdomain.cloud/dax-project-codenet/1.0.0/Project_CodeNet.tar.gz

Python witharak extract karanna:

    tar -xzf Project_CodeNet.tar.gz --wildcards "Project_CodeNet/metadata/*" "Project_CodeNet/problem_descriptions/*" "Project_CodeNet/data/*/Python/*"

(Windows tar eke --wildcards ain karanna.) Folder names wenas nam config/script eke path hadanna.
CODENET_DIR eka Project_CodeNet folder ekata set karanna. Mulinma MAX_USERS=500, passe 5000.

## Step 4: Dataset eka hadanna
    python 01_build_dataset.py
- Row ekak = user kenek problem ekak **palaweni parata** try karapu eka.
- Features okkoma **kalin** submissions walin witharai (leakage nae).
- Users 20% test walata. Members thundenama me dataset.csv ekama use karanna one.
- Print wena topic words balala topic 5ta nam denna.
- Check: rows 5000+ da? parse_rate godak adu nam (Python 2 code / path waradi) balanna.

## Step 5: Models train karanna
    python 02_train_trees.py
- GroupKFold (user anuwa) 5-fold, podi grid search.
- Threshold eka train data walin thorana nisa test set eka clean.
- Winner thoranne CV AUC eken, test score eken nemei.
- Outputs: tree_results.csv, confusion_matrix.png, feature_importance.png, group_scores.csv, tree_model.joblib

## Step 6: Anith members ge models compare karanna
Member 1 (LSTM), Member 2 (LogReg) outputs/preds_lstm.csv, preds_logreg.csv hadanna one.
Columns: row_id, y_true, p, threshold (test rows witharai).
    python 03_compare_models.py

## Step 7: RL baselines
    python 04_rl_baselines.py
- Member 2 ge simulator eka awama simulator.py replace karanna.
- Q-learning / DQN policy(state, t, rng) function ekak widiyata POLICIES ekata add karanna.
- Policy okkoma ekama learners, ekama seeds.

## Step 8: Commit
    git add *.py requirements.txt GUIDE.md .gitignore
    git commit -m "Member 3: tree models, baselines, evaluation"
    git push -u origin feature/member3-trees-eval

## Report / viva walata
- **Why trees?** Non-linear relationships, mixed features, scaling one nae.
- **RF vs GB:** RF = independent trees average (variance adu). GB = kalin trees wala errors hadana trees.
- **Why F1/AUC?** Classes imbalance nam accuracy mislead. Dummy model eke F1 ekath lokuwata penna puluwan, e nisa AUC ekath balanna.
- **Leakage:** past-only features, user-wise split, problem_ease train users walin witharai.
- **Permutation importance:** feature eka shuffle karama AUC kochchara wetenawada.
- **Limitations:** online-judge users samanya students nemei; topics clustering walin; simulation eken real learning improve wenawa kiyala oppu wenne nae.

## Group ekath ekka katha karanna one dewal
1. CodeNet problem_list.csv eke `rating` column eka his wenna puluwan (github.com/IBM/Project_CodeNet/issues/65). Code eke `problem_ease` use karanawa. Pitch/report eke meka sandahan karanna.
2. Clustering topics "recursion, strings" wage Python concepts wenna one nae.
3. Python wala Compile Error adui; Runtime Error ekath error type ekak widiyata ganna.
4. weakest-first baseline eka strong. RL dinuwe nathnam eka honestly report karanna (pitch eke kiyala thiyenawa).
