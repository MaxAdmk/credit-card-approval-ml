import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==========================================
# 1. DATA INGESTION
# ==========================================
# Load application demographics and historical credit performance datasets.
application = pd.read_csv("data/application_record.csv")
credit = pd.read_csv("data/credit_record.csv")

print(f"Application dataset shape: {application.shape}")
print(f"Credit history dataset shape: {credit.shape}")

# ==========================================
# 2. TARGET DEFINITION & AGGREGATION
# ==========================================
# Define the target variable: 1 (Risk/Default) if STATUS indicates overdue (1-5), else 0 (Good).
credit['target'] = credit['STATUS'].apply(lambda x: 1 if str(x) in ['1','2','3','4','5'] else 0)

# Aggregate credit history by client ID. If a client has ever defaulted, flag them as 1 globally.
credit_grouped = credit.groupby('ID')['target'].max().reset_index()

# Merge the demographic features with the aggregated target variable.
df = application.merge(credit_grouped, on='ID', how='inner')
print(f"Merged dataset shape: {df.shape}")

# ==========================================
# 3. DATA CLEANSING & IMPUTATION
# ==========================================
# Drop unique identifiers to prevent the model from memorizing IDs (data leakage).
df = df.drop(columns=['ID'])

# Impute missing values using the median for numeric features to handle extreme outliers robustly.
df = df.fillna(df.median(numeric_only=True))

# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================
# Convert raw temporal features (days) into human-readable, continuous variables (years).
df['AGE'] = (-df['DAYS_BIRTH']) // 365
df['EMPLOYED_YEARS'] = (-df['DAYS_EMPLOYED']) // 365

# Drop the original raw features to prevent multicollinearity and redundancy.
df = df.drop(columns=['DAYS_BIRTH', 'DAYS_EMPLOYED'])

# ==========================================
# 5. CATEGORICAL ENCODING
# ==========================================
categorical_cols = df.select_dtypes(include=['object', 'string']).columns

# Persist LabelEncoders in a dictionary. This is critical to ensure consistent 
# categorical mapping between the training phase and production inference.
label_encoders = {}
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================
X = df.drop('target', axis=1)
y = df['target']

# Cache feature names for model interpretability and inference feature mapping.
feature_names = list(X.columns)  

# 80/20 holdout split for model validation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 7. FEATURE SCALING & SMOTE
# ==========================================
# Standardize features by removing the mean and scaling to unit variance.
# Fit ONLY on the training data to prevent data leakage into the test set.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Address class imbalance using Synthetic Minority Over-sampling Technique (SMOTE).
# This synthesizes new minority class samples in the training set to prevent model bias.
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"Pre-SMOTE class distribution:  Class 0 = {sum(y_train==0)}, Class 1 = {sum(y_train==1)}")
print(f"Post-SMOTE class distribution: Class 0 = {sum(y_train_smote==0)}, Class 1 = {sum(y_train_smote==1)}")

# ==========================================
# 8. MODEL TRAINING
# ==========================================
# Initialize and train the Random Forest ensemble on the balanced training set.
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_smote, y_train_smote)

# ==========================================
# 9. EVALUATION & METRICS
# ==========================================
# Evaluate generalization performance on the strictly unseen test set.
y_pred = model.predict(X_test_scaled)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("\n=== METRICS ===")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# ─────────────────────────────────────────────
# PLOT 1: CONFUSION MATRIX
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.patch.set_facecolor('#0F1117')

for ax in axes:
    ax.set_facecolor('#0F1117')

# --- Left subplot: Absolute counts ---
cell_colors = np.array([
    ['#1C3A5E', '#5C1A1A'],   # TN: Blue,  FP: Red
    ['#5C1A1A', '#1A4A2E'],   # FN: Red,   TP: Green
])

for i in range(2):
    for j in range(2):
        val = cm[i, j]
        bg  = cell_colors[i][j]
        axes[0].add_patch(plt.Rectangle(
            (j, 1 - i), 1, 1,
            color=bg, transform=axes[0].transData, zorder=1
        ))
        
        # Cell labels and annotations
        label_map = {(0,0): 'True Negative', (0,1): 'False Positive',
            (1,0): 'False Negative', (1,1): 'True Positive'}
        abbr_map  = {(0,0): 'TN', (0,1): 'FP', (1,0): 'FN', (1,1): 'TP'}
        
        axes[0].text(j + 0.5, 1 - i + 0.68, label_map[(i,j)],
            ha='center', va='center', fontsize=9,
            color='#8899AA', fontweight='normal')
        axes[0].text(j + 0.5, 1 - i + 0.5, abbr_map[(i,j)],
            ha='center', va='center', fontsize=13,
            color='#CCDDEE', fontweight='bold')
        axes[0].text(j + 0.5, 1 - i + 0.28, str(val),
            ha='center', va='center', fontsize=26,
            color='white', fontweight='bold')

axes[0].set_xlim(0, 2)
axes[0].set_ylim(0, 2)
axes[0].set_xticks([0.5, 1.5])
axes[0].set_yticks([0.5, 1.5])
axes[0].set_xticklabels(['Predicted Good (0)', 'Predicted Bad (1)'],
    color='#AABBCC', fontsize=10)
axes[0].set_yticklabels(['Actual Bad (1)', 'Actual Good (0)'],
    color='#AABBCC', fontsize=10)
axes[0].tick_params(colors='#AABBCC', length=0)
axes[0].set_title('Confusion Matrix', color='white',
    fontsize=14, fontweight='bold', pad=14)

for spine in axes[0].spines.values():
    spine.set_edgecolor('#2A3A4A')

# Bottom metric summary
metrics_text = (f"Accuracy: {acc:.3f}   |   "
                f"Precision: {prec:.3f}   |   "
                f"Recall: {rec:.3f}   |   "
                f"F1: {f1:.3f}")
axes[0].text(1.0, -0.08, metrics_text, ha='center', va='center',
            transform=axes[0].transAxes, fontsize=9,
            color='#778899',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#161B22',
                edgecolor='#2A3A4A', alpha=0.9))

# --- Right subplot: Normalized matrix (Percentages) ---
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

norm_colors = [
    ['#1C3A5E', '#5C1A1A'],
    ['#5C1A1A', '#1A4A2E'],
]

for i in range(2):
    for j in range(2):
        # Scale alpha based on distribution concentration
        alpha_val = 0.4 + cm_norm[i, j] * 0.6  
        axes[1].add_patch(plt.Rectangle(
            (j, 1 - i), 1, 1,
            color=norm_colors[i][j], alpha=alpha_val,
            transform=axes[1].transData, zorder=1
        ))
        
        pct = cm_norm[i, j] * 100
        axes[1].text(j + 0.5, 1 - i + 0.5, f"{pct:.1f}%",
                    ha='center', va='center', fontsize=28,
                    color='white', fontweight='bold')
        
        # Row total breakdown
        total_row = cm[i, :].sum()
        axes[1].text(j + 0.5, 1 - i + 0.22,
                    f"{cm[i,j]} / {total_row}",
                    ha='center', va='center', fontsize=10,
                    color='#99AABB')

axes[1].set_xlim(0, 2)
axes[1].set_ylim(0, 2)
axes[1].set_xticks([0.5, 1.5])
axes[1].set_yticks([0.5, 1.5])
axes[1].set_xticklabels(['Predicted Good (0)', 'Predicted Bad (1)'],
                        color='#AABBCC', fontsize=10)
axes[1].set_yticklabels(['Actual Bad (1)', 'Actual Good (0)'],
                        color='#AABBCC', fontsize=10)
axes[1].tick_params(colors='#AABBCC', length=0)
axes[1].set_title('Confusion Matrix - Normalized (%)', color='white',
                    fontsize=14, fontweight='bold', pad=14)

for spine in axes[1].spines.values():
    spine.set_edgecolor('#2A3A4A')

# Color mapping legend
legend_patches = [
    mpatches.Patch(color='#1C3A5E', label='Correct prediction'),
    mpatches.Patch(color='#5C1A1A', label='Wrong prediction'),
    mpatches.Patch(color='#1A4A2E', label='True Positive (Caught Risk)'),
]
axes[1].legend(handles=legend_patches, loc='upper center',
                bbox_to_anchor=(0.5, -0.1), ncol=3,
                facecolor='#161B22', edgecolor='#2A3A4A',
                labelcolor='#AABBCC', fontsize=8.5)

plt.suptitle('Credit Card Approval - Model Evaluation',
            color='white', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='#0F1117')
plt.show()
print("Saved: confusion_matrix.png")


# ─────────────────────────────────────────────
# PLOT 2: FEATURE IMPORTANCE
# ─────────────────────────────────────────────
# Extract and visualize the top 15 features contributing to the model's splits.
# The Top 3 are highlighted to identify primary decision drivers immediately.

importances = model.feature_importances_
feat_df = (pd.DataFrame({'feature': feature_names, 'importance': importances})
        .sort_values('importance', ascending=True)
        .tail(15))

fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor('#0F1117')
ax.set_facecolor('#0F1117')

n = len(feat_df)
bar_colors = ['#1D6A8A'] * n
bar_colors[-1] = '#00C9A7'   # Rank 1
bar_colors[-2] = '#00A896'   # Rank 2
bar_colors[-3] = '#028090'   # Rank 3

bars = ax.barh(feat_df['feature'], feat_df['importance'],
            color=bar_colors, height=0.65, edgecolor='none')

for bar, val in zip(bars, feat_df['importance']):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', ha='left',
            color='#778899', fontsize=8.5)

ax.xaxis.grid(True, color='#1E2A3A', linewidth=0.7, linestyle='--')
ax.set_axisbelow(True)

ax.set_xlabel('Feature Importance Score', color='#8899AA', fontsize=11)
ax.set_title('Feature Importance - Random Forest\n(Top 15 Features)',
            color='white', fontsize=14, fontweight='bold', pad=14)

ax.tick_params(axis='y', colors='#AABBCC', labelsize=10)
ax.tick_params(axis='x', colors='#556677', labelsize=9)
for spine in ax.spines.values():
    spine.set_visible(False)

top3_patch  = mpatches.Patch(color='#00C9A7', label='Top 3 features')
rest_patch  = mpatches.Patch(color='#1D6A8A', label='Other features')
ax.legend(handles=[top3_patch, rest_patch],
        facecolor='#161B22', edgecolor='#2A3A4A',
        labelcolor='#AABBCC', fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#0F1117')
plt.show()
print("Saved: feature_importance.png")


# ==========================================
# 10. INFERENCE PIPELINE
# ==========================================
# Simulates a production inference function for new applicants.
# Critical: All transformations (feature engineering, encoding, scaling) 
# must exactly mirror the training phase.

def predict_client(raw: dict) -> dict:
    """
    Evaluates a new credit application and predicts default risk.

    Args:
        raw (dict): Raw client data containing features such as AMT_INCOME_TOTAL,
                    CODE_GENDER, DAYS_BIRTH, OCCUPATION_TYPE, etc.

    Returns:
        dict: Contains the final decision ('APPROVED' or 'DECLINED'),
            the probability of default risk (float),
            and the predicted label (int: 0 or 1).
    """
    client = pd.DataFrame([raw])

    # 1. Feature Engineering (must match Step 4)
    client['AGE']            = (-client['DAYS_BIRTH']) // 365
    # Replace outliers (like 365243 for pensions) with 0 before converting
    client['EMPLOYED_YEARS'] = (-client['DAYS_EMPLOYED'].replace(365243, 0)) // 365
    client = client.drop(columns=['DAYS_BIRTH', 'DAYS_EMPLOYED'], errors='ignore')

    # 2. Categorical Encoding
    for col in client.select_dtypes(include=['object', 'string']).columns:
        if col in label_encoders:
            try:
                # Transform using the persisted encoder
                client[col] = label_encoders[col].transform(
                    client[col].astype(str)
                )
            except ValueError:
                # Fallback mapping for previously unseen categorical levels
                client[col] = 0  

    # 3. Schema Enforcement
    # Ensure all required features are present, initializing missing ones to 0
    for col in feature_names:
        if col not in client.columns:
            client[col] = 0

    # Ensure column order aligns perfectly with the trained model signature
    client = client[feature_names]

    # 4. Feature Scaling
    client_scaled = scaler.transform(client)

    # 5. Prediction
    label = int(model.predict(client_scaled)[0])
    risk_prob = float(model.predict_proba(client_scaled)[0][1])

    return {
        'decision':  'APPROVED' if label == 0 else 'DECLINED',
        'risk_prob': risk_prob,
        'label':     label,
    }

# --- Integration Testing: New Applicant Scenarios ---

new_clients = [
    {
        'name': 'Client A - Young, low income, high risk profile',
        'data': {
            'CODE_GENDER': 'M', 'FLAG_OWN_CAR': 'N', 'FLAG_OWN_REALTY': 'N',
            'CNT_CHILDREN': 0, 'AMT_INCOME_TOTAL': 112500,
            'NAME_INCOME_TYPE': 'Working',
            'NAME_EDUCATION_TYPE': 'Secondary / secondary special',
            'NAME_FAMILY_STATUS': 'Single / not married',
            'NAME_HOUSING_TYPE': 'Rented apartment',
            'DAYS_BIRTH': -9490, 'DAYS_EMPLOYED': -730,
            'FLAG_MOBIL': 1, 'FLAG_WORK_PHONE': 0,
            'FLAG_PHONE': 1, 'FLAG_EMAIL': 0,
            'OCCUPATION_TYPE': 'Laborers', 'CNT_FAM_MEMBERS': 1.0,
        }
    },
    {
        'name': 'Client B - Mature, stable income, low risk profile',
        'data': {
            'CODE_GENDER': 'F', 'FLAG_OWN_CAR': 'Y', 'FLAG_OWN_REALTY': 'Y',
            'CNT_CHILDREN': 1, 'AMT_INCOME_TOTAL': 360000,
            'NAME_INCOME_TYPE': 'Commercial associate',
            'NAME_EDUCATION_TYPE': 'Higher education',
            'NAME_FAMILY_STATUS': 'Married',
            'NAME_HOUSING_TYPE': 'House / apartment',
            'DAYS_BIRTH': -15330, 'DAYS_EMPLOYED': -3285,
            'FLAG_MOBIL': 1, 'FLAG_WORK_PHONE': 1,
            'FLAG_PHONE': 1, 'FLAG_EMAIL': 1,
            'OCCUPATION_TYPE': 'Managers', 'CNT_FAM_MEMBERS': 3.0,
        }
    },
]

print("\n" + "=" * 50)
print("  INFERENCE PREDICTIONS FOR NEW CLIENTS")
print("=" * 50)

for entry in new_clients:
    result = predict_client(entry['data'])
    print(f"\n{entry['name']}")
    print(f"  Decision:        {result['decision']}")
    print(f"  Risk Evaluation: {result['risk_prob']*100:.1f}%")

# --- Batch Inference Output ---
print("\n--- Batch Inference Results ---")
batch_results = [predict_client(e['data']) for e in new_clients]
batch_df = pd.DataFrame([
    {'Client': e['name'], 'Decision': r['decision'],
    'Risk Probability': f"{r['risk_prob']*100:.1f}%"}
    for e, r in zip(new_clients, batch_results)
])
print(batch_df.to_string(index=False))