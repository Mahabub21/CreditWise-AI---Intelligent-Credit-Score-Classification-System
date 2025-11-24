#!/usr/bin/env python3
"""
Individual Visualizations for Credit Score Analysis
Creates separate graphs, heatmaps, and confusion matrix
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_preprocess_data():
    """Load and basic preprocessing for visualizations"""
    print("Loading data...")
    train_df = pd.read_csv('train.csv')
    
    # Basic cleaning for visualization
    train_df['Age_clean'] = pd.to_numeric(train_df['Age'].astype(str).str.replace('_', '').str.replace('#F%$D@*&8', ''), errors='coerce')
    train_df['Age_clean'] = train_df['Age_clean'].clip(18, 80)
    
    train_df['Annual_Income_clean'] = pd.to_numeric(train_df['Annual_Income'], errors='coerce')
    train_df['Outstanding_Debt_clean'] = pd.to_numeric(train_df['Outstanding_Debt'], errors='coerce')
    
    train_df['Occupation_clean'] = train_df['Occupation'].str.replace('_______', 'Unknown')
    train_df['Payment_Behaviour_clean'] = train_df['Payment_Behaviour'].str.replace('!@9#%8', 'Unknown')
    
    return train_df

def create_target_distribution():
    """Target variable pie chart"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(10, 8))
    target_counts = train_df['Credit_Score'].value_counts()
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    
    plt.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', 
            startangle=90, colors=colors, explode=(0.05, 0.05, 0.05))
    plt.title('Credit Score Distribution (Training Data)', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('01_target_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_age_distribution():
    """Age distribution by credit score"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(12, 8))
    for score in ['Good', 'Standard', 'Poor']:
        subset = train_df[train_df['Credit_Score'] == score]['Age_clean'].dropna()
        plt.hist(subset, alpha=0.7, label=score, bins=20, density=True)
    
    plt.xlabel('Age', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.title('Age Distribution by Credit Score', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('02_age_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_credit_utilization():
    """Credit utilization distribution"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(12, 8))
    for score in ['Good', 'Standard', 'Poor']:
        subset = train_df[train_df['Credit_Score'] == score]['Credit_Utilization_Ratio']
        plt.hist(subset, alpha=0.7, label=score, bins=25, density=True)
    
    plt.xlabel('Credit Utilization Ratio (%)', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.title('Credit Utilization Distribution by Credit Score', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('03_credit_utilization.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_monthly_income():
    """Monthly income distribution"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(12, 8))
    
    for score in ['Good', 'Standard', 'Poor']:
        subset = train_df[train_df['Credit_Score'] == score]['Monthly_Inhand_Salary'].dropna()
        subset = subset[subset < subset.quantile(0.95)]  # Remove outliers
        plt.hist(subset, alpha=0.7, label=score, bins=30, density=True)
    
    plt.xlabel('Monthly Income', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.title('Monthly Income Distribution by Credit Score', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('04_monthly_income.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_outstanding_debt_boxplot():
    """Outstanding debt box plot"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(10, 8))
    
    # Prepare data for boxplot
    debt_data = []
    labels = []
    for score in ['Good', 'Standard', 'Poor']:
        subset = train_df[train_df['Credit_Score'] == score]['Outstanding_Debt_clean'].dropna()
        subset = subset[subset < subset.quantile(0.95)]  # Remove extreme outliers
        debt_data.append(subset)
        labels.append(score)
    
    bp = plt.boxplot(debt_data, labels=labels, patch_artist=True)
    colors = ['#99ff99', '#66b3ff', '#ff9999']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.ylabel('Outstanding Debt', fontsize=14)
    plt.title('Outstanding Debt Distribution by Credit Score', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('05_outstanding_debt_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_payment_delays():
    """Payment delays distribution"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(12, 8))
    
    for score in ['Good', 'Standard', 'Poor']:
        subset = train_df[train_df['Credit_Score'] == score]['Delay_from_due_date']
        subset = subset[subset.between(-50, 50)]  # Reasonable range
        plt.hist(subset, alpha=0.7, label=score, bins=25, density=True)
    
    plt.xlabel('Delay from Due Date (days)', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.title('Payment Delays by Credit Score', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Due Date')
    plt.tight_layout()
    plt.savefig('06_payment_delays.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_occupation_analysis():
    """Occupation vs credit score"""
    train_df = load_and_preprocess_data()
    
    # Occupation distribution
    plt.figure(figsize=(12, 8))
    occupation_counts = train_df['Occupation_clean'].value_counts()
    plt.barh(range(len(occupation_counts)), occupation_counts.values)
    plt.yticks(range(len(occupation_counts)), occupation_counts.index)
    plt.xlabel('Count', fontsize=14)
    plt.title('Occupation Distribution', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('07_occupation_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Occupation vs credit score heatmap
    plt.figure(figsize=(12, 8))
    occupation_score = pd.crosstab(train_df['Occupation_clean'], train_df['Credit_Score'], normalize='index') * 100
    sns.heatmap(occupation_score, annot=True, fmt='.1f', cmap='RdYlGn_r', cbar_kws={'label': 'Percentage'})
    plt.title('Credit Score Distribution by Occupation (%)', fontsize=16, fontweight='bold')
    plt.xlabel('Credit Score', fontsize=14)
    plt.ylabel('Occupation', fontsize=14)
    plt.tight_layout()
    plt.savefig('08_occupation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_credit_mix_analysis():
    """Credit mix distribution"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(10, 8))
    credit_mix_counts = train_df['Credit_Mix'].value_counts()
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
    
    plt.bar(credit_mix_counts.index, credit_mix_counts.values, color=colors)
    plt.xlabel('Credit Mix', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.title('Credit Mix Distribution', fontsize=16, fontweight='bold')
    plt.xticks(rotation=0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('09_credit_mix.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_payment_behavior_analysis():
    """Payment behavior analysis"""
    train_df = load_and_preprocess_data()
    
    plt.figure(figsize=(14, 8))
    payment_counts = train_df['Payment_Behaviour_clean'].value_counts()
    
    plt.bar(range(len(payment_counts)), payment_counts.values)
    plt.xticks(range(len(payment_counts)), payment_counts.index, rotation=45, ha='right')
    plt.xlabel('Payment Behavior', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.title('Payment Behavior Distribution', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('10_payment_behavior.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_correlation_heatmap():
    """Correlation heatmap of numeric features"""
    train_df = load_and_preprocess_data()
    
    # Select numeric columns
    numeric_cols = ['Age_clean', 'Monthly_Inhand_Salary', 'Num_Bank_Accounts', 
                   'Num_Credit_Card', 'Interest_Rate', 'Delay_from_due_date',
                   'Num_Credit_Inquiries', 'Credit_Utilization_Ratio', 'Total_EMI_per_month']
    
    # Create correlation matrix
    corr_data = train_df[numeric_cols].corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_data, dtype=bool))
    sns.heatmap(corr_data, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('11_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_feature_importance():
    """Feature importance chart"""
    # Feature importance data from model
    features = ['Outstanding_Debt', 'Credit_Mix', 'Interest_Rate', 'Delay_from_due_date',
               'Payment_of_Min_Amount', 'Num_Credit_Card', 'Changed_Credit_Limit',
               'Num_Bank_Accounts', 'Num_Credit_Inquiries', 'Num_of_Delayed_Payment']
    importance = [0.349106, 0.170458, 0.144558, 0.072857, 0.070237, 
                 0.059291, 0.040544, 0.022260, 0.010589, 0.009655]
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
    
    bars = plt.barh(features, importance, color=colors)
    plt.xlabel('Feature Importance', fontsize=14)
    plt.title('Top 10 Most Important Features for Credit Score Classification', 
              fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, importance)):
        plt.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=11)
    
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('12_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_confusion_matrix():
    """Create and display confusion matrix"""
    print("Creating confusion matrix...")
    
    # Load and preprocess data for model
    train_df = pd.read_csv('train.csv')
    
    # Basic preprocessing (simplified version of main script)
    # Handle target
    target = train_df['Credit_Score'].copy()
    X = train_df.drop(['Credit_Score', 'ID', 'Customer_ID', 'Name'], axis=1)
    
    # Basic cleaning
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = X[col].astype(str).str.replace('_', '').str.replace('#F%$D@*&8', '')
            if col not in ['Month', 'Occupation', 'Type_of_Loan', 'Credit_Mix', 'Payment_of_Min_Amount', 'Payment_Behaviour']:
                X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Handle missing values
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    
    # Impute missing values
    numeric_imputer = SimpleImputer(strategy='median')
    X[numeric_cols] = numeric_imputer.fit_transform(X[numeric_cols])
    
    for col in categorical_cols:
        X[col] = X[col].fillna('Unknown')
    
    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Encode target
    le_target = LabelEncoder()
    y = le_target.fit_transform(target)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train model
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_val)
    
    # Create confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    class_names = le_target.classes_
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Credit Score Classification', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Credit Score', fontsize=14)
    plt.ylabel('Actual Credit Score', fontsize=14)
    
    # Add accuracy
    accuracy = (cm.diagonal().sum() / cm.sum()) * 100
    plt.figtext(0.5, 0.02, f'Overall Accuracy: {accuracy:.2f}%', 
                ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('13_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print classification report
    from sklearn.metrics import classification_report
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=class_names))

def create_all_visualizations():
    """Create all individual visualizations"""
    print("Creating all individual visualizations...")
    
    visualizations = [
        ("Target Distribution", create_target_distribution),
        ("Age Distribution", create_age_distribution),
        ("Credit Utilization", create_credit_utilization),
        ("Monthly Income", create_monthly_income),
        ("Outstanding Debt", create_outstanding_debt_boxplot),
        ("Payment Delays", create_payment_delays),
        ("Occupation Analysis", create_occupation_analysis),
        ("Credit Mix", create_credit_mix_analysis),
        ("Payment Behavior", create_payment_behavior_analysis),
        ("Correlation Heatmap", create_correlation_heatmap),
        ("Feature Importance", create_feature_importance),
        ("Confusion Matrix", create_confusion_matrix)
    ]
    
    for name, func in visualizations:
        print(f"Creating {name}...")
        try:
            func()
            print(f"✓ {name} completed")
        except Exception as e:
            print(f"✗ Error creating {name}: {e}")
    
    print("\nAll visualizations completed!")
    print("Files created:")
    for i in range(1, 14):
        if i < 10:
            print(f"0{i}_*.png")
        else:
            print(f"{i}_*.png")

if __name__ == "__main__":
    create_all_visualizations()