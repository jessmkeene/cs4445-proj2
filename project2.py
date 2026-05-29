import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
import os
import time
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler
)

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)

output_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'project2_figures')
os.makedirs(output_dir, exist_ok=True)

def save_fig(name):
    plt.savefig(os.path.join(output_dir, f"{name}.png"), bbox_inches='tight', dpi=150)
    plt.close()

##
# Loading of data
##
df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

##
# Shared encoding - classification and regression
##
##Handling bmi and smoking_status before encoding (prevent sklearn errors and OHE inside ColumnTransformer)
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
df['smoking_status'] = df['smoking_status'].replace({
    'formerly smoked': 2, 'smokes': 1, 'never smoked': 0, 'Unknown': 3
})
df['gender'] = df['gender'].replace({'Male': 2, 'Female': 1, 'Other': 0})
df['ever_married'] = df['ever_married'].replace({'Yes': 1, 'No': 0})
df['Residence_type'] = df['Residence_type'].replace({'Urban': 1, 'Rural': 0})
df = df.drop(columns=['id'])

##
# Classification Pre-processing
##
X_clf = df.drop(columns=['stroke'])
Y_clf = df['stroke'].values
#Define which columns get One Hot Encoding (OHE) vs. passthrough
nominal_cols = ['work_type'] ##unordered categories, no natural order, candidate for OHE
passthrough_cols = [c for c in X_clf.columns if c not in nominal_cols]

preprocessor_clf = ColumnTransformer(transformers=[ ##applies different transformations to different columns, then stitches results back together in one array
    ('ohe', OneHotEncoder(drop='first', sparse_output=False), nominal_cols), ##Drop first - drops one dummy col per category to avoid multicollinearity
    ('pass', 'passthrough', passthrough_cols) ##any col under passthrough flows completely unchanged
])

# 80/20 split - fit on X_train only and then transform to prevent leaking test info into training
X_train_clf, X_test_clf, Y_train_clf, Y_test_clf = train_test_split(
X_clf, Y_clf, test_size=0.2, random_state=42, stratify=Y_clf)

##Training and test sets after encoding but before scaling
##Encoding first converts everything to numbers for the scaler to work
X_train_enc = preprocessor_clf.fit_transform(X_train_clf)
X_test_enc = preprocessor_clf.transform(X_test_clf)

#Scale data
scaler_clf = StandardScaler()
x_train_c = scaler_clf.fit_transform(X_train_enc)  # matches partner's variable names
x_test_c  = scaler_clf.transform(X_test_enc)
y_train_c = Y_train_clf
y_test_c  = Y_test_clf

##
# Regression Preprocessing
##
##remove rows where bmi is N/A  (already NaN after pd.to_numeric)
df_reg = df.dropna(subset=['bmi'])
print("Regression dataset shape (bmi N/A removed):", df_reg.shape)

#Target is bmi; drop stroke since it is not the focus
X_reg = df_reg.drop(columns=['bmi', 'stroke'])
Y_reg = df_reg['bmi'].values

##work_type still needs OHE
nominal_cols_reg = ['work_type']
passthrough_cols_reg = [c for c in X_reg.columns if c not in nominal_cols_reg]

preprocessor_reg = ColumnTransformer(transformers=[
    ('ohe', OneHotEncoder(drop='first', sparse_output=False), nominal_cols_reg),
    ('pass', 'passthrough', passthrough_cols_reg)
])

# 80/20 split -> no stratify for regression
X_train_reg, X_test_reg, Y_train_reg, Y_test_reg = train_test_split(
    X_reg, Y_reg, test_size=0.2, random_state=42)

X_train_reg_enc = preprocessor_reg.fit_transform(X_train_reg)
X_test_reg_enc = preprocessor_reg.transform(X_test_reg)

scaler_reg = StandardScaler()
x_train_r = scaler_reg.fit_transform(X_train_reg_enc)
x_test_r = scaler_reg.transform(X_test_reg_enc)

#Scale target as well; regression models sensitive to output magnitude
scaler_Y_reg = StandardScaler()
y_train_r = scaler_Y_reg.fit_transform(Y_train_reg.reshape(-1, 1)).ravel()
y_test_r = scaler_Y_reg.transform(Y_test_reg.reshape(-1, 1)).ravel()

##
# CLASSIFICATION EVALUATOR
##
def evaluate_classifier(model, name, x_train, y_train, x_test, y_test):
    start_time = time.time()
    model.fit(x_train, y_train)
    train_time = time.time() - start_time

    y_pred = model.predict(x_test)

    print(f"Model: {name}")
    print(f"Training time: {train_time:.4f} seconds") #criterion 4
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}") #criterion 1
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred, zero_division=0):.4f}")
    # Some models dont have predict_proba, so we need to check if it exists before calculating ROC AUC
    if hasattr(model, "predict_proba"):
        print(f"ROC AUC: {roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}\n")

    # tree size (if applicable)
    if hasattr(model, "tree_"): #criteria 2 & 3
        print(f"Tree depth: {model.get_depth()} | Total leaves: {model.get_n_leaves()}\n")
        print(f"Total leaves: {model.get_n_leaves()}")
        print(f"[Readability]: Depth {model.get_depth()} - ", end="")
        if model.get_depth() <= 4:
            print("shallow and human readable")
        elif model.get_depth() <= 8:
            print("moderate tree depth, partially readable")
        else:
            print("deep tree, difficult to interpret manually")
    print()

##
# REGRESSION EVALUATOR
##
def evaluate_regressor(model, name, x_train, y_train, x_test, y_test, dummy_mse=None):
    start_time = time.time()
    model.fit(x_train, y_train)
    train_time = time.time() - start_time

    y_pred = model.predict(x_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    corr = np.corrcoef(y_test, y_pred)[0, 1]

    #Relative metrics
    print(f"Model: {name}")
    print(f"Training time: {train_time:.4f} seconds") #criterion 4
    print(f"Correlation Coefficient: {corr:.4f}") #criterion 1
    print(f"R^2 Score: {model.score(x_test, y_test):.4f}\n")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")

    #Relative metrics only avail when dummy baseline passed in
    if dummy_mse is not None:
        dummy_mae = mean_absolute_error(y_test, np.full_like(y_test, np.mean(y_train)))  # reuse passed dummy_mse for RSE/RRSE
        rse = mse / dummy_mse  # Relative Squared Error
        rrse = np.sqrt(rse)  # Root Relative Squared Error
        rae = mae / dummy_mae
        print(f"  Relative Squared Error:      {rse:.4f}")
        print(f"  Root Relative Squared Error: {rrse:.4f}")
        print(f"  Relative Absolute Error:     {rae:.4f}")

    if hasattr(model, "tree_"):  # criteria 2 & 3
        print(f"  Tree depth:                  {model.get_depth()}")
        print(f"  Total leaves:                {model.get_n_leaves()}")
        print(f"  [Readability]: Depth {model.get_depth()} — ", end="")
        if model.get_depth() <= 4:
            print("shallow and human-readable")
        elif model.get_depth() <= 8:
            print("moderate depth, partially readable")
        else:
            print("deep tree, difficult to interpret manually")
    print()

##
# CLASSIFICATION MODELS
##
print("=" * 60)
print("CLASSIFICATION RESULTS")
print("=" * 60)

# Dummy Classifier
dummy_clf = DummyClassifier(strategy="most_frequent")
evaluate_classifier(dummy_clf, "Dummy (Majority) Classifier", x_train_c, y_train_c, x_test_c, y_test_c)

# Decision Tree-criterion experiments
for criterion in ['gini', 'entropy']:
    dt = DecisionTreeClassifier(criterion=criterion, max_depth=None, min_samples_split=2, random_state=42)
    evaluate_classifier(dt, f"Decision Tree (criterion={criterion})", x_train_c, y_train_c, x_test_c, y_test_c)

# Decision Tree — max_depth experiments
for depth in [None, 3, 5, 10]:
    dt = DecisionTreeClassifier(criterion='gini', max_depth=depth, min_samples_split=2, random_state=42)
    evaluate_classifier(dt, f"Decision Tree (max_depth={depth})", x_train_c, y_train_c, x_test_c, y_test_c)

# Decision Tree — min_samples_split experiments
for min_split in [2, 10, 50]:
    dt = DecisionTreeClassifier(criterion='gini', max_depth=None, min_samples_split=min_split, random_state=42)
    evaluate_classifier(dt, f"Decision Tree (min_samples_split={min_split})", x_train_c, y_train_c, x_test_c, y_test_c)

# Random Forest — n_estimators experiments
for n_est in [100, 200, 500]:
    rf = RandomForestClassifier(n_estimators=n_est, max_depth=None, random_state=42)
    evaluate_classifier(rf, f"Random Forest (n_estimators={n_est})", x_train_c, y_train_c, x_test_c, y_test_c)

# Random Forest — max_depth experiments
for depth in [None, 5, 10]:
    rf = RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=42)
    evaluate_classifier(rf, f"Random Forest (max_depth={depth})", x_train_c, y_train_c, x_test_c, y_test_c)

##
# REGRESSION MODELS
##
print("=" * 60)
print("REGRESSION RESULTS")
print("=" * 60)

# Dummy Regressor — predicts mean of training target
# Fit dummy first to get baseline MSE for relative metrics
dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(x_train_r, y_train_r)
dummy_pred = dummy_reg.predict(x_test_r)
dummy_mse_val = mean_squared_error(y_test_r, dummy_pred)
evaluate_regressor(dummy_reg, "Dummy (Mean) Regressor", x_train_r, y_train_r, x_test_r, y_test_r, dummy_mse=dummy_mse_val)

# Linear Regression
lr = LinearRegression()
evaluate_regressor(lr, "Linear Regression", x_train_r, y_train_r, x_test_r, y_test_r, dummy_mse=dummy_mse_val)

# Regression Tree — max_depth experiments
for depth in [None, 3, 5, 10]:
    dt_reg = DecisionTreeRegressor(max_depth=depth, random_state=42)
    evaluate_regressor(dt_reg, f"Regression Tree (max_depth={depth})", x_train_r, y_train_r, x_test_r, y_test_r, dummy_mse=dummy_mse_val)

# Random Forest Regressor — n_estimators experiments
for n_est in [100, 200, 500]:
    rf_reg = RandomForestRegressor(n_estimators=n_est, max_depth=None, random_state=42)
    evaluate_regressor(rf_reg, f"Random Forest Regressor (n_estimators={n_est})", x_train_r, y_train_r, x_test_r, y_test_r, dummy_mse=dummy_mse_val)

# Random Forest Regressor — max_depth experiments
for depth in [None, 5, 10]:
    rf_reg = RandomForestRegressor(n_estimators=100, max_depth=depth, random_state=42)
    evaluate_regressor(rf_reg, f"Random Forest Regressor (max_depth={depth})", x_train_r, y_train_r, x_test_r, y_test_r, dummy_mse=dummy_mse_val)

##
# DATASET EXPLORATION
##
# 1a. Class distribution — shows the 95/5 imbalance described in our report
stroke_counts = pd.Series(y_train_c).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['No Stroke (0)', 'Stroke (1)'], stroke_counts.values,
       color=['steelblue', 'tomato'], edgecolor='black')
ax.set_title('Stroke Class Distribution (Training Set)')
ax.set_ylabel('Count')
for i, v in enumerate(stroke_counts.values):
    ax.text(i, v + 10, str(v), ha='center', fontweight='bold')
save_fig('1a_class_distribution')

# 1b. BMI distribution — shows skew and missing value context for regression target
fig, ax = plt.subplots(figsize=(6, 4))
df_reg['bmi'].plot(kind='hist', bins=40, ax=ax, color='steelblue', edgecolor='black')
ax.set_title('BMI Distribution (Regression Target)')
ax.set_xlabel('BMI')
ax.set_ylabel('Frequency')
save_fig('1b_bmi_distribution')

# 1c. Correlation heatmap — answers the "[should we do correlation analysis?]" question
import seaborn as sns
fig, ax = plt.subplots(figsize=(10, 8))
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, square=True, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap')
save_fig('1c_correlation_heatmap')

##
# CLASSIFICATION EXPLORATIONS
##
# 2a. 10-fold cross-validation accuracy — all classifiers side by side
cv = KFold(n_splits=10, shuffle=True, random_state=42)

clf_models = {
    'Dummy':          DummyClassifier(strategy='most_frequent'),
    'DT gini':        DecisionTreeClassifier(criterion='gini', random_state=42),
    'DT entropy':     DecisionTreeClassifier(criterion='entropy', random_state=42),
    'DT depth=3':     DecisionTreeClassifier(max_depth=3, random_state=42),
    'DT depth=5':     DecisionTreeClassifier(max_depth=5, random_state=42),
    'DT minSplit=10': DecisionTreeClassifier(min_samples_split=10, random_state=42),
    'RF n=100':       RandomForestClassifier(n_estimators=100, random_state=42),
    'RF n=200':       RandomForestClassifier(n_estimators=200, random_state=42),
    'RF depth=5':     RandomForestClassifier(max_depth=5, random_state=42),
    'RF depth=10':    RandomForestClassifier(max_depth=10, random_state=42),
}

cv_means, cv_stds = [], []
for model in clf_models.values():
    scores = cross_val_score(model, x_train_c, y_train_c, cv=cv, scoring='accuracy')
    cv_means.append(scores.mean())
    cv_stds.append(scores.std())

fig, ax = plt.subplots(figsize=(14, 5))
x_pos = np.arange(len(clf_models))
bars = ax.bar(x_pos, cv_means, yerr=cv_stds, capsize=4,
              color=['gray'] + ['steelblue'] * 5 + ['seagreen'] * 4,
              edgecolor='black', alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(clf_models.keys(), rotation=30, ha='right')
ax.set_ylabel('10-Fold CV Accuracy')
ax.set_title('Classification: 10-Fold Cross-Validation Accuracy by Model')
ax.set_ylim(0, 1.05)
ax.axhline(cv_means[0], color='gray', linestyle='--', linewidth=1, label='Dummy baseline')
ax.legend()
save_fig('2a_clf_cv_accuracy')

# 2b. Effect of max_depth on Decision Tree accuracy and tree size
depths = [1, 2, 3, 5, 7, 10, None]
depth_accuracies, depth_sizes = [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(x_train_c, y_train_c)
    depth_accuracies.append(accuracy_score(y_test_c, dt.predict(x_test_c)))
    depth_sizes.append(dt.get_n_leaves())

depth_labels = [str(d) if d is not None else 'None' for d in depths]
fig, ax1 = plt.subplots(figsize=(8, 4))
ax2 = ax1.twinx()
ax1.plot(depth_labels, depth_accuracies, 'o-', color='steelblue', label='Accuracy')
ax2.plot(depth_labels, depth_sizes, 's--', color='tomato', label='Leaves')
ax1.set_xlabel('max_depth')
ax1.set_ylabel('Accuracy', color='steelblue')
ax2.set_ylabel('Number of Leaves', color='tomato')
ax1.set_title('Decision Tree: Accuracy vs. Tree Size by max_depth')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
save_fig('2b_dt_depth_vs_accuracy')

# 2c. ROC curve — best classifier vs dummy
best_clf = RandomForestClassifier(n_estimators=100, random_state=42)
best_clf.fit(x_train_c, y_train_c)
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_estimator(best_clf, x_test_c, y_test_c, ax=ax, name='Random Forest (n=100)')
RocCurveDisplay.from_estimator(dummy_clf, x_test_c, y_test_c, ax=ax, name='Dummy Classifier')
ax.set_title('ROC Curve: Best Classifier vs. Dummy Baseline')
ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
save_fig('2c_roc_curve')

# 2d. Confusion matrix — best classifier
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_estimator(best_clf, x_test_c, y_test_c,
                                       display_labels=['No Stroke', 'Stroke'],
                                       cmap='Blues', ax=ax)
ax.set_title('Confusion Matrix: Random Forest (n=100)')
save_fig('2d_confusion_matrix')

# 2e. Best decision tree visualization (shallow, readable)
best_dt = DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42)
best_dt.fit(x_train_c, y_train_c)

ohe_features = list(preprocessor_clf.named_transformers_['ohe']
                    .get_feature_names_out(['work_type']))
pass_features = passthrough_cols
all_features  = ohe_features + pass_features

fig, ax = plt.subplots(figsize=(20, 6))
plot_tree(best_dt, feature_names=all_features,
          class_names=['No Stroke', 'Stroke'],
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title('Best Decision Tree (max_depth=3) — Classification')
save_fig('2e_best_decision_tree')

##
# REGRESSION VISUALIZATIONS
##
# 3a. 10-fold cross-validation R2 — all regressors side by side
reg_models = {
    'Dummy':         DummyRegressor(strategy='mean'),
    'Linear Reg':    LinearRegression(),
    'RT depth=3':    DecisionTreeRegressor(max_depth=3, random_state=42),
    'RT depth=5':    DecisionTreeRegressor(max_depth=5, random_state=42),
    'RT depth=10':   DecisionTreeRegressor(max_depth=10, random_state=42),
    'RT depth=None': DecisionTreeRegressor(max_depth=None, random_state=42),
    'RF n=100':      RandomForestRegressor(n_estimators=100, random_state=42),
    'RF n=200':      RandomForestRegressor(n_estimators=200, random_state=42),
    'RF depth=5':    RandomForestRegressor(max_depth=5, random_state=42),
}

reg_cv_means, reg_cv_stds = [], []
for model in reg_models.values():
    scores = cross_val_score(model, x_train_r, y_train_r, cv=cv, scoring='r2')
    reg_cv_means.append(scores.mean())
    reg_cv_stds.append(scores.std())

fig, ax = plt.subplots(figsize=(14, 5))
x_pos = np.arange(len(reg_models))
ax.bar(x_pos, reg_cv_means, yerr=reg_cv_stds, capsize=4,
       color=['gray', 'orchid'] + ['steelblue'] * 4 + ['seagreen'] * 3,
       edgecolor='black', alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(reg_models.keys(), rotation=30, ha='right')
ax.set_ylabel('10-Fold CV R² Score')
ax.set_title('Regression: 10-Fold Cross-Validation R² by Model')
ax.axhline(reg_cv_means[0], color='gray', linestyle='--', linewidth=1, label='Dummy baseline')
ax.legend()
save_fig('3a_reg_cv_r2')

# 3b. Predicted vs actual BMI — best regressor
best_reg = RandomForestRegressor(n_estimators=100, random_state=42)
best_reg.fit(x_train_r, y_train_r)
y_pred_best = best_reg.predict(x_test_r)

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_test_r, y_pred_best, alpha=0.3, s=10, color='steelblue')
lims = [min(y_test_r.min(), y_pred_best.min()),
        max(y_test_r.max(), y_pred_best.max())]
ax.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual BMI (scaled)')
ax.set_ylabel('Predicted BMI (scaled)')
ax.set_title('Predicted vs. Actual BMI — Random Forest Regressor')
ax.legend()
save_fig('3b_predicted_vs_actual')

# 3c. Effect of max_depth on Regression Tree R2 and tree size
reg_depths = [1, 2, 3, 5, 7, 10, None]
reg_r2, reg_leaves = [], []
for d in reg_depths:
    rt = DecisionTreeRegressor(max_depth=d, random_state=42)
    rt.fit(x_train_r, y_train_r)
    reg_r2.append(r2_score(y_test_r, rt.predict(x_test_r)))
    reg_leaves.append(rt.get_n_leaves())

depth_labels = [str(d) if d is not None else 'None' for d in reg_depths]
fig, ax1 = plt.subplots(figsize=(8, 4))
ax2 = ax1.twinx()
ax1.plot(depth_labels, reg_r2, 'o-', color='steelblue', label='R²')
ax2.plot(depth_labels, reg_leaves, 's--', color='tomato', label='Leaves')
ax1.set_xlabel('max_depth')
ax1.set_ylabel('R² Score', color='steelblue')
ax2.set_ylabel('Number of Leaves', color='tomato')
ax1.set_title('Regression Tree: R² vs. Tree Size by max_depth')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
save_fig('3c_rt_depth_vs_r2')

# 3d. Best regression tree visualization (shallow, readable)
best_rt = DecisionTreeRegressor(max_depth=3, random_state=42)
best_rt.fit(x_train_r, y_train_r)

ohe_features_reg = list(preprocessor_reg.named_transformers_['ohe']
                        .get_feature_names_out(['work_type']))
pass_features_reg = passthrough_cols_reg
all_features_reg  = ohe_features_reg + pass_features_reg

fig, ax = plt.subplots(figsize=(20, 6))
plot_tree(best_rt, feature_names=all_features_reg,
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title('Best Regression Tree (max_depth=3) — BMI Prediction')
save_fig('3d_best_regression_tree')

# 3e. Feature importance — Random Forest Regressor
importances = best_reg.feature_importances_
indices = np.argsort(importances)[::-1]
sorted_features = [all_features_reg[i] for i in indices]
sorted_importances = importances[indices]

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(sorted_importances)), sorted_importances,
       color='seagreen', edgecolor='black', alpha=0.85)
ax.set_xticks(range(len(sorted_features)))
ax.set_xticklabels(sorted_features, rotation=45, ha='right')
ax.set_ylabel('Feature Importance')
ax.set_title('Feature Importances — Random Forest Regressor (BMI)')
save_fig('3e_feature_importance_regression')

print(f"\nAll figures saved to: {output_dir}")