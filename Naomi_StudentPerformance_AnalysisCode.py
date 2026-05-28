# =============================================================================
# PREDICTING STUDENT PERFORMANCE IN MATHEMATICS USING MACHINE LEARNING
# Full Analysis Script
# =============================================================================
# RQ1: Which model best predicts student mathematics performance?
# RQ2: To what extent do demographic factors explain disparities in G3?
# RQ3: How do parental education and occupation influence performance,
#       and do these effects differ by gender?
# RQ4: Do school support programs improve academic outcomes after
#       controlling for confounding variables?
# =============================================================================


# =============================================================================
# SECTION 0: IMPORTS
# =============================================================================

import csv
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, auc)
from lightgbm import LGBMRegressor, LGBMClassifier
from xgboost import XGBRegressor, XGBClassifier

warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11


# =============================================================================
# SECTION 1: DATA LOADING AND PREPROCESSING
# =============================================================================

FILE_PATH = r"C:\Users\BENNY DOMEY\Downloads\MAths ML Data.csv"

# The file uses semicolons as delimiters and rows are wrapped in outer quotes.
with open(FILE_PATH, 'r', encoding='utf-8') as f:
    lines = f.readlines()

header = lines[0].strip().split(';')
cleaned_rows = []
for line in lines[1:]:
    line = line.strip()
    if line.startswith('"') and line.endswith('"'):
        line = line[1:-1]
        line = line.replace('""', '"')
    for parsed in csv.reader([line], delimiter=';', quotechar='"'):
        cleaned_rows.append(parsed)

df = pd.DataFrame(cleaned_rows, columns=header)

# Convert numeric columns
num_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
            'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
            'absences', 'G1', 'G2', 'G3']
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"Dataset loaded: {df.shape[0]} students, {df.shape[1]} variables")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Students with G3 = 0: {(df['G3'] == 0).sum()}")
# Note: G3 = 0 represents non-submission or complete failure.
# These are retained as valid observations consistent with the study's
# focus on identifying at-risk students. Tree-based models are robust
# to this distribution.

# Encode binary yes/no variables
binary_cols = ['schoolsup', 'famsup', 'paid', 'activities',
               'nursery', 'higher', 'internet', 'romantic']
for col in binary_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Encode two-category variables
df['sex']     = df['sex'].map({'F': 0, 'M': 1})
df['address'] = df['address'].map({'U': 1, 'R': 0})
df['famsize'] = df['famsize'].map({'GT3': 1, 'LE3': 0})
df['Pstatus'] = df['Pstatus'].map({'T': 1, 'A': 0})
df['school']  = df['school'].map({'GP': 1, 'MS': 0})

# Label encode multi-category variables
le = LabelEncoder()
for col in ['Mjob', 'Fjob', 'reason', 'guardian']:
    df[col] = le.fit_transform(df[col])

# Binary target for classification: G3 < 10 = fail (1), G3 >= 10 = pass (0)
df['fail'] = (df['G3'] < 10).astype(int)

print("Encoding complete.")
print(f"Class distribution — Pass: {(df['fail']==0).sum()}, "
      f"Fail: {(df['fail']==1).sum()}")

# Feature groups per Research Question
FEATURES_RQ1 = [c for c in df.columns if c not in ['G3', 'fail']]
FEATURES_RQ2 = ['sex', 'age', 'address', 'famsize', 'Pstatus',
                'Medu', 'Fedu', 'Mjob', 'Fjob', 'guardian']
FEATURES_RQ3 = ['Medu', 'Fedu', 'Mjob', 'Fjob', 'sex']
FEATURES_RQ4 = ['schoolsup', 'famsup', 'paid', 'activities',
                'failures', 'studytime', 'Medu', 'Fedu']

TARGET_REG = 'G3'
TARGET_CLF = 'fail'

print(f"\nFeature sets defined:")
print(f"  RQ1: {len(FEATURES_RQ1)} features")
print(f"  RQ2: {len(FEATURES_RQ2)} features")
print(f"  RQ3: {len(FEATURES_RQ3)} features")
print(f"  RQ4: {len(FEATURES_RQ4)} features")


# Helper: Regression evaluation with 5-fold cross-validation
def evaluate_regression(X, y, label=""):
    models = {
        'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
        'LightGBM':      LGBMRegressor(n_estimators=100, random_state=42,
                                       verbose=-1),
        'XGBoost':       XGBRegressor(n_estimators=100, random_state=42,
                                      verbosity=0)
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        rmse = np.sqrt(-cross_val_score(
            model, X, y, cv=kf,
            scoring='neg_mean_squared_error')).mean()
        mae = (-cross_val_score(
            model, X, y, cv=kf,
            scoring='neg_mean_absolute_error')).mean()
        r2 = cross_val_score(model, X, y, cv=kf, scoring='r2').mean()
        results[name] = {'RMSE': round(rmse, 4),
                         'MAE':  round(mae, 4),
                         'R2':   round(r2, 4)}
    results_df = pd.DataFrame(results).T
    print(f"\n{label} — Regression Results (5-Fold CV):")
    print(results_df.to_string())
    return results_df


# Helper: Feature importances from all three models
def get_importances(X, y, task='reg'):
    if task == 'reg':
        models = {
            'Decision Tree': DecisionTreeRegressor(max_depth=5,
                                                   random_state=42),
            'LightGBM':      LGBMRegressor(n_estimators=100, random_state=42,
                                           verbose=-1),
            'XGBoost':       XGBRegressor(n_estimators=100, random_state=42,
                                          verbosity=0)
        }
    else:
        models = {
            'Decision Tree': DecisionTreeClassifier(max_depth=5,
                                                    random_state=42),
            'LightGBM':      LGBMClassifier(n_estimators=100, random_state=42,
                                            verbose=-1),
            'XGBoost':       XGBClassifier(n_estimators=100, random_state=42,
                                           verbosity=0, eval_metric='logloss')
        }
    importances = {}
    for name, model in models.items():
        model.fit(X, y)
        importances[name] = model.feature_importances_
    return pd.DataFrame(importances, index=X.columns)


# =============================================================================
# SECTION 2: RQ1 — MODEL BENCHMARKING
# =============================================================================

print("\n" + "="*60)
print("RQ1: WHICH MODEL BEST PREDICTS STUDENT PERFORMANCE?")
print("="*60)

X_rq1 = df[FEATURES_RQ1]
y_reg  = df[TARGET_REG]
y_clf  = df[TARGET_CLF]

# ── 2.1 Regression: Predict G3 as a continuous score ─────────────────────────
reg_results = evaluate_regression(X_rq1, y_reg, label="RQ1 — All Features")

# ── 2.2 Regression bar chart ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics = ['RMSE', 'MAE', 'R2']
colors  = ['#4472C4', '#ED7D31', '#70AD47']

for ax, metric, color in zip(axes, metrics, colors):
    bars = ax.bar(reg_results.index, reg_results[metric],
                  color=color, edgecolor='white', width=0.5)
    ax.set_title(f'{metric} — Regression', fontweight='bold')
    ax.set_ylabel(metric)
    ax.set_ylim(0, reg_results[metric].max() * 1.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', fontsize=10)
    ax.tick_params(axis='x', rotation=15)

plt.suptitle('RQ1: Model Comparison — Regression (Predict G3 Score)',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ1_regression_comparison.png', bbox_inches='tight')
plt.show()

# ── 2.3 Classification: Predict Pass/Fail ─────────────────────────────────────
clf_models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42,
                                            class_weight='balanced'),
    'LightGBM':      LGBMClassifier(n_estimators=100, random_state=42,
                                    class_weight='balanced', verbose=-1),
    'XGBoost':       XGBClassifier(
                        n_estimators=100, random_state=42,
                        verbosity=0, eval_metric='logloss',
                        scale_pos_weight=(y_clf==0).sum()/(y_clf==1).sum())
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf_results = {}

for name, model in clf_models.items():
    auc_scores = cross_val_score(model, X_rq1, y_clf, cv=skf,
                                 scoring='roc_auc')
    clf_results[name] = {'AUC-ROC': round(auc_scores.mean(), 4),
                         'AUC Std': round(auc_scores.std(), 4)}

clf_results_df = pd.DataFrame(clf_results).T
print("\nRQ1 — Classification Results (5-Fold Stratified CV):")
print(clf_results_df.to_string())

# ── 2.4 ROC Curves ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
line_styles = ['-', '--', '-.']
roc_colors  = ['#4472C4', '#ED7D31', '#70AD47']

for (name, model), ls, color in zip(clf_models.items(),
                                     line_styles, roc_colors):
    model.fit(X_rq1, y_clf)
    y_prob = model.predict_proba(X_rq1)[:, 1]
    fpr, tpr, _ = roc_curve(y_clf, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, ls=ls, color=color,
            label=f'{name} (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('RQ1: ROC Curves — Pass/Fail Classification', fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('RQ1_ROC_curves.png', bbox_inches='tight')
plt.show()

# ── 2.5 Confusion Matrices ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, (name, model) in zip(axes, clf_models.items()):
    model.fit(X_rq1, y_clf)
    y_pred = model.predict(X_rq1)
    cm   = confusion_matrix(y_clf, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['Pass', 'Fail'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name, fontweight='bold')

plt.suptitle('RQ1: Confusion Matrices — Pass/Fail Classification',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ1_confusion_matrices.png', bbox_inches='tight')
plt.show()

# ── 2.6 RQ1 Summary ───────────────────────────────────────────────────────────
best_reg = reg_results['R2'].idxmax()
best_clf = clf_results_df['AUC-ROC'].idxmax()
print("\n" + "="*55)
print("RQ1 SUMMARY")
print("="*55)
print(f"Best regression model  (highest R²):  {best_reg} "
      f"(R² = {reg_results.loc[best_reg,'R2']:.4f})")
print(f"Best classification model (highest AUC): {best_clf} "
      f"(AUC = {clf_results_df.loc[best_clf,'AUC-ROC']:.4f})")


# =============================================================================
# SECTION 3: RQ2 — DEMOGRAPHICS AND INEQUALITY
# =============================================================================

print("\n" + "="*60)
print("RQ2: DEMOGRAPHIC FACTORS AND DISPARITIES IN G3")
print("="*60)

X_rq2 = df[FEATURES_RQ2]
y_rq2 = df[TARGET_REG]

# ── 3.1 Descriptive statistics by demographic groups ─────────────────────────
print("\nG3 by Sex (0=Female, 1=Male):")
print(df.groupby('sex')['G3'].describe().round(2))
print("\nG3 by Address (1=Urban, 0=Rural):")
print(df.groupby('address')['G3'].describe().round(2))
print("\nG3 by Family Size (1=GT3>3, 0=LE3<=3):")
print(df.groupby('famsize')['G3'].describe().round(2))

# ── 3.2 Boxplots by demographic groups ───────────────────────────────────────
df_plot = df.copy()
df_plot['Sex']         = df_plot['sex'].map({0: 'Female', 1: 'Male'})
df_plot['Address']     = df_plot['address'].map({1: 'Urban', 0: 'Rural'})
df_plot['Family Size'] = df_plot['famsize'].map({1: '>3 members',
                                                   0: '<=3 members'})

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, grp, title in zip(axes,
                           ['Sex', 'Address', 'Family Size'],
                           ['G3 by Sex', 'G3 by Address',
                            'G3 by Family Size']):
    sns.boxplot(data=df_plot, x=grp, y='G3',
                palette=['#4472C4', '#ED7D31'],
                ax=ax, width=0.5, linewidth=1.2)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Final Grade (G3)')

plt.suptitle('RQ2: Distribution of G3 by Demographic Groups',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ2_boxplots_demographics.png', bbox_inches='tight')
plt.show()

# ── 3.3 Statistical tests ─────────────────────────────────────────────────────
print("\nStatistical Tests — Group Differences in G3")
print("-" * 50)

t_stat, p_val = stats.ttest_ind(df[df['sex']==0]['G3'],
                                 df[df['sex']==1]['G3'])
print(f"t-test (Sex):      t = {t_stat:.3f},  p = {p_val:.4f}")

t_stat2, p_val2 = stats.ttest_ind(df[df['address']==1]['G3'],
                                   df[df['address']==0]['G3'])
print(f"t-test (Address):  t = {t_stat2:.3f}, p = {p_val2:.4f}")

groups_medu = [df[df['Medu']==lv]['G3'].values
               for lv in sorted(df['Medu'].unique())]
f_stat, p_anova = stats.f_oneway(*groups_medu)
print(f"ANOVA (Medu):      F = {f_stat:.3f},  p = {p_anova:.4f}")

groups_fedu = [df[df['Fedu']==lv]['G3'].values
               for lv in sorted(df['Fedu'].unique())]
f_stat2, p_anova2 = stats.f_oneway(*groups_fedu)
print(f"ANOVA (Fedu):      F = {f_stat2:.3f},  p = {p_anova2:.4f}")
print("(p < 0.05 = statistically significant group difference)")

# ── 3.4 Violin plots: G3 by parental education ───────────────────────────────
medu_labels = {0:'None', 1:'Primary', 2:'Middle', 3:'Secondary', 4:'Higher'}
df_plot['Medu_label'] = df_plot['Medu'].map(medu_labels)
df_plot['Fedu_label'] = df_plot['Fedu'].map(medu_labels)
order = ['None', 'Primary', 'Middle', 'Secondary', 'Higher']

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.violinplot(data=df_plot, x='Medu_label', y='G3', order=order,
               palette='Blues', ax=axes[0], linewidth=1)
axes[0].set_title("G3 by Mother's Education Level", fontweight='bold')
axes[0].set_xlabel("Mother's Education")
axes[0].set_ylabel('Final Grade (G3)')

sns.violinplot(data=df_plot, x='Fedu_label', y='G3', order=order,
               palette='Oranges', ax=axes[1], linewidth=1)
axes[1].set_title("G3 by Father's Education Level", fontweight='bold')
axes[1].set_xlabel("Father's Education")
axes[1].set_ylabel('Final Grade (G3)')

plt.suptitle("RQ2: G3 Distribution by Parental Education",
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ2_violin_parental_edu.png', bbox_inches='tight')
plt.show()

# ── 3.5 ML Regression on demographic features ────────────────────────────────
reg_rq2 = evaluate_regression(X_rq2, y_rq2, label="RQ2 — Demographics")

# ── 3.6 Feature importances ───────────────────────────────────────────────────
imp_rq2 = get_importances(X_rq2, y_rq2, task='reg')
imp_rq2['Mean'] = imp_rq2.mean(axis=1)
imp_rq2_sorted  = imp_rq2.sort_values('Mean', ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
x     = np.arange(len(imp_rq2_sorted))
width = 0.25
colors = ['#4472C4', '#ED7D31', '#70AD47']

for i, (col, color) in enumerate(
        zip(['Decision Tree', 'LightGBM', 'XGBoost'], colors)):
    ax.bar(x + i*width, imp_rq2_sorted[col], width,
           label=col, color=color)

ax.set_xticks(x + width)
ax.set_xticklabels(imp_rq2_sorted.index, rotation=30, ha='right')
ax.set_ylabel('Feature Importance Score')
ax.set_title('RQ2: Demographic Feature Importances Across Models',
             fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('RQ2_feature_importance.png', bbox_inches='tight')
plt.show()

print("\nTop demographic predictors (mean importance across models):")
print(imp_rq2_sorted[['Mean']].round(4).to_string())


# =============================================================================
# SECTION 4: RQ3 — PARENTAL INFLUENCE AND GENDER
# =============================================================================

print("\n" + "="*60)
print("RQ3: PARENTAL INFLUENCE AND GENDER EFFECTS ON G3")
print("="*60)

X_rq3 = df[FEATURES_RQ3]
y_rq3 = df[TARGET_REG]

# ── 4.1 Descriptive statistics by gender ─────────────────────────────────────
print("\nMean G3 by Mother's Education, by Sex (0=Female, 1=Male):")
print(df.groupby(['sex', 'Medu'])['G3'].mean().unstack(level=0).round(2))
print("\nMean G3 by Father's Education, by Sex:")
print(df.groupby(['sex', 'Fedu'])['G3'].mean().unstack(level=0).round(2))

# ── 4.2 Grouped bar chart: G3 by parental education and gender ────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, edu_col, parent in zip(axes, ['Medu', 'Fedu'],
                                ["Mother's", "Father's"]):
    df_tmp = df.copy()
    df_tmp['edu_label'] = df_tmp[edu_col].map(medu_labels)
    df_tmp['Gender']    = df_tmp['sex'].map({0: 'Female', 1: 'Male'})
    means = df_tmp.groupby(['edu_label', 'Gender'])['G3'].mean().reset_index()
    sns.barplot(data=means, x='edu_label', y='G3', hue='Gender',
                order=order, palette=['#4472C4', '#ED7D31'], ax=ax)
    ax.set_title(f"Mean G3 by {parent} Education and Gender",
                 fontweight='bold')
    ax.set_xlabel(f"{parent} Education Level")
    ax.set_ylabel('Mean G3')
    ax.legend(title='Gender')

plt.suptitle("RQ3: Parental Education Effect on G3 by Gender",
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ3_parental_gender_barplot.png', bbox_inches='tight')
plt.show()

# ── 4.3 Interaction analysis ──────────────────────────────────────────────────
print("\nInteraction Analysis — Sex x Mother's Education on G3")
print("-" * 55)
for sex_val, sex_label in [(0, 'Female'), (1, 'Male')]:
    subset = df[df['sex'] == sex_val]
    groups = [subset[subset['Medu']==lv]['G3'].values
              for lv in sorted(subset['Medu'].unique())
              if len(subset[subset['Medu']==lv]) > 1]
    f, p = stats.f_oneway(*groups)
    corr_medu = subset['Medu'].corr(subset['G3'])
    corr_fedu = subset['Fedu'].corr(subset['G3'])
    print(f"{sex_label}: ANOVA F={f:.3f}, p={p:.4f} | "
          f"Corr(Medu,G3)={corr_medu:.3f}, Corr(Fedu,G3)={corr_fedu:.3f}")

# ── 4.4 Interaction plots ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, edu_col, parent in zip(axes, ['Medu', 'Fedu'],
                                ["Mother's Edu", "Father's Edu"]):
    for sex_val, sex_label, color, marker in [
            (0, 'Female', '#4472C4', 'o'),
            (1, 'Male',   '#ED7D31', 's')]:
        subset = df[df['sex'] == sex_val]
        means  = subset.groupby(edu_col)['G3'].mean()
        ax.plot([medu_labels[k] for k in means.index], means.values,
                marker=marker, label=sex_label, color=color,
                linewidth=2, markersize=7)
    ax.set_title(f"Interaction: {parent} x Gender on G3", fontweight='bold')
    ax.set_xlabel(f"{parent} Level")
    ax.set_ylabel('Mean G3')
    ax.legend(title='Gender')

plt.suptitle("RQ3: Parental Education x Gender Interaction on G3",
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ3_interaction_plots.png', bbox_inches='tight')
plt.show()

# ── 4.5 ML Regression ─────────────────────────────────────────────────────────
reg_rq3 = evaluate_regression(X_rq3, y_rq3,
                               label="RQ3 — Parental + Gender")

# ── 4.6 Feature importances ───────────────────────────────────────────────────
imp_rq3 = get_importances(X_rq3, y_rq3, task='reg')
imp_rq3['Mean'] = imp_rq3.mean(axis=1)
imp_rq3_sorted  = imp_rq3.sort_values('Mean', ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
x     = np.arange(len(imp_rq3_sorted))
width = 0.25

for i, (col, color) in enumerate(
        zip(['Decision Tree', 'LightGBM', 'XGBoost'], colors)):
    ax.bar(x + i*width, imp_rq3_sorted[col], width,
           label=col, color=color)

ax.set_xticks(x + width)
ax.set_xticklabels(imp_rq3_sorted.index, rotation=20, ha='right')
ax.set_ylabel('Feature Importance Score')
ax.set_title('RQ3: Parental and Gender Feature Importances',
             fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('RQ3_feature_importance.png', bbox_inches='tight')
plt.show()

print("\nParental and gender feature importances (mean across models):")
print(imp_rq3_sorted[['Mean']].round(4).to_string())

# ── 4.7 Subgroup ML: Female vs Male ──────────────────────────────────────────
print("\nSubgroup Regression — Female students:")
X_f = df[df['sex']==0][['Medu', 'Fedu', 'Mjob', 'Fjob']]
y_f = df[df['sex']==0][TARGET_REG]
evaluate_regression(X_f, y_f, label="RQ3 — Female subgroup")

print("\nSubgroup Regression — Male students:")
X_m = df[df['sex']==1][['Medu', 'Fedu', 'Mjob', 'Fjob']]
y_m = df[df['sex']==1][TARGET_REG]
evaluate_regression(X_m, y_m, label="RQ3 — Male subgroup")


# =============================================================================
# SECTION 5: RQ4 — SUPPORT PROGRAMS AND INTERVENTIONS
# =============================================================================

print("\n" + "="*60)
print("RQ4: SUPPORT PROGRAMS AND ACADEMIC OUTCOMES")
print("="*60)

X_rq4 = df[FEATURES_RQ4]
y_rq4 = df[TARGET_REG]

support_vars = {
    'schoolsup':  'School Support',
    'famsup':     'Family Support',
    'paid':       'Paid Classes',
    'activities': 'Extracurricular Activities'
}

# ── 5.1 Descriptive statistics ────────────────────────────────────────────────
print("\nMean G3 by Support Program Status (1=Yes, 0=No):")
print("-" * 50)
for col, label in support_vars.items():
    means  = df.groupby(col)['G3'].mean().round(2)
    counts = df.groupby(col)['G3'].count()
    print(f"{label:35s}: No={means.get(0,'N/A')} "
          f"(n={counts.get(0,'N/A')}),  "
          f"Yes={means.get(1,'N/A')} (n={counts.get(1,'N/A')})")

# ── 5.2 Boxplots by support type ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for ax, (col, label) in zip(axes, support_vars.items()):
    df_tmp         = df.copy()
    df_tmp[label]  = df_tmp[col].map({1: 'Yes', 0: 'No'})
    t_s, p_v = stats.ttest_ind(df_tmp[df_tmp[col]==1]['G3'],
                                df_tmp[df_tmp[col]==0]['G3'])
    sns.boxplot(data=df_tmp, x=label, y='G3',
                palette=['#ED7D31', '#4472C4'],
                ax=ax, width=0.45, linewidth=1.2)
    ax.set_title(f"{label}\n(t={t_s:.2f}, p={p_v:.3f})", fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Final Grade (G3)')

plt.suptitle('RQ4: G3 Distribution by Support Program Participation',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('RQ4_support_boxplots.png', bbox_inches='tight')
plt.show()

# ── 5.3 t-tests ───────────────────────────────────────────────────────────────
print("\nStatistical Tests: t-test for G3 Differences by Support Type")
print("-" * 60)
for col, label in support_vars.items():
    t_s, p_v = stats.ttest_ind(df[df[col]==1]['G3'],
                                df[df[col]==0]['G3'])
    sig = "Significant" if p_v < 0.05 else "Not significant"
    print(f"{label:35s}: t={t_s:6.3f}, p={p_v:.4f}  -->  {sig}")

# ── 5.4 ML Regression: support + confounders ──────────────────────────────────
reg_rq4 = evaluate_regression(X_rq4, y_rq4,
                               label="RQ4 — Support Programs + Confounders")

# ── 5.5 Feature importances ───────────────────────────────────────────────────
imp_rq4 = get_importances(X_rq4, y_rq4, task='reg')
imp_rq4['Mean'] = imp_rq4.mean(axis=1)
imp_rq4_sorted  = imp_rq4.sort_values('Mean', ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))
x     = np.arange(len(imp_rq4_sorted))
width = 0.25

for i, (col, color) in enumerate(
        zip(['Decision Tree', 'LightGBM', 'XGBoost'], colors)):
    ax.bar(x + i*width, imp_rq4_sorted[col], width,
           label=col, color=color)

ax.set_xticks(x + width)
ax.set_xticklabels(imp_rq4_sorted.index, rotation=20, ha='right')
ax.set_ylabel('Feature Importance Score')
ax.set_title('RQ4: Support and Confounder Feature Importances',
             fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('RQ4_feature_importance.png', bbox_inches='tight')
plt.show()

print("\nNet effect of support variables after controlling for confounders:")
support_only = imp_rq4_sorted[imp_rq4_sorted.index.isin(
    ['schoolsup', 'famsup', 'paid', 'activities'])]
print(support_only[['Mean']].round(4).to_string())

# ── 5.6 Effect size chart ─────────────────────────────────────────────────────
diff = {label: (df[df[col]==1]['G3'].mean() - df[df[col]==0]['G3'].mean())
        for col, label in support_vars.items()}

fig, ax = plt.subplots(figsize=(8, 4))
labels      = list(diff.keys())
values      = list(diff.values())
bar_colors  = ['#4472C4' if v >= 0 else '#ED7D31' for v in values]

bars = ax.barh(labels, values, color=bar_colors,
               edgecolor='white', height=0.5)
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
for bar, val in zip(bars, values):
    ax.text(val + (0.05 if val >= 0 else -0.05),
            bar.get_y() + bar.get_height()/2,
            f'{val:+.2f}', va='center',
            ha='left' if val >= 0 else 'right', fontsize=10)

ax.set_xlabel('Mean G3 Difference (With Support minus Without Support)')
ax.set_title('RQ4: Effect of Support Programs on Mean G3',
             fontweight='bold')
plt.tight_layout()
plt.savefig('RQ4_effect_size.png', bbox_inches='tight')
plt.show()


# =============================================================================
# SECTION 6: OVERALL SUMMARY
# =============================================================================

print("\n" + "="*60)
print("OVERALL SUMMARY OF FINDINGS")
print("="*60)

print(f"\nRQ1 — Best Predictive Model:")
print(f"  Regression  → Best by R²:   {reg_results['R2'].idxmax()} "
      f"(R² = {reg_results['R2'].max():.4f})")
print(f"  Classification → Best by AUC: {clf_results_df['AUC-ROC'].idxmax()} "
      f"(AUC = {clf_results_df['AUC-ROC'].max():.4f})")

print(f"\nRQ2 — Top Demographic Predictor of G3:")
print(f"  {imp_rq2_sorted['Mean'].idxmax()} "
      f"(importance = {imp_rq2_sorted['Mean'].max():.4f})")

print(f"\nRQ3 — Top Parental/Gender Predictor of G3:")
print(f"  {imp_rq3_sorted['Mean'].idxmax()} "
      f"(importance = {imp_rq3_sorted['Mean'].max():.4f})")

print(f"\nRQ4 — Most Influential Support Variable (net of confounders):")
top_support = support_only['Mean'].idxmax()
print(f"  {top_support} "
      f"(importance = {support_only.loc[top_support,'Mean']:.4f})")

print("\nAll charts saved as PNG files in the current directory.")
print("="*60)
