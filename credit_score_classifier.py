#!/usr/bin/env python3
"""
Credit Score Classification Model
A comprehensive machine learning solution to classify credit scores based on credit-related information.

Author: Data Science Team
Date: November 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.impute import SimpleImputer

import xgboost as xgb
from imblearn.over_sampling import SMOTE

# Set random seed for reproducibility
np.random.seed(42)

class CreditScoreClassifier:
    """
    A comprehensive credit score classification system
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = None
        self.model = None
        self.feature_names = None
        
    def load_data(self):
        """Load training and test datasets"""
        print("Loading datasets...")
        try:
            self.train_df = pd.read_csv('train.csv')
            self.test_df = pd.read_csv('test.csv')
            print(f"Training data shape: {self.train_df.shape}")
            print(f"Test data shape: {self.test_df.shape}")
            return True
        except FileNotFoundError as e:
            print(f"Error loading files: {e}")
            return False
    
    def explore_data(self):
        """Perform initial data exploration"""
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        print("\nTraining Data Info:")
        print(self.train_df.info())
        
        print("\nFirst few rows of training data:")
        print(self.train_df.head())
        
        print("\nTraining Data Statistics:")
        print(self.train_df.describe())
        
        print("\nMissing values in training data:")
        missing_train = self.train_df.isnull().sum()
        print(missing_train[missing_train > 0])
        
        print("\nMissing values in test data:")
        missing_test = self.test_df.isnull().sum()
        print(missing_test[missing_test > 0])
        
        # Check for target variable
        if 'Credit_Score' in self.train_df.columns:
            print("\nTarget variable distribution:")
            print(self.train_df['Credit_Score'].value_counts())
        
        # Check unique values in categorical columns
        categorical_cols = self.train_df.select_dtypes(include=['object']).columns
        print(f"\nCategorical columns: {list(categorical_cols)}")
        
        for col in categorical_cols:
            unique_values = self.train_df[col].nunique()
            print(f"{col}: {unique_values} unique values")
            if unique_values < 20:
                print(f"  Values: {self.train_df[col].unique()}")
        
        return True
    
    def preprocess_data(self):
        """Clean and preprocess the data"""
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Combine train and test for consistent preprocessing
        if 'Credit_Score' in self.train_df.columns:
            target_col = 'Credit_Score'
            self.target = self.train_df[target_col].copy()
            train_data = self.train_df.drop(target_col, axis=1)
        else:
            # Find the target column (likely the last column or a specific pattern)
            potential_targets = [col for col in self.train_df.columns if 'score' in col.lower() or 'class' in col.lower()]
            if potential_targets:
                target_col = potential_targets[0]
                self.target = self.train_df[target_col].copy()
                train_data = self.train_df.drop(target_col, axis=1)
            else:
                print("Warning: Target column not clearly identified. Please check the data structure.")
                return False
        
        # Combine datasets for preprocessing
        all_data = pd.concat([train_data, self.test_df], ignore_index=True)
        
        # Handle obvious data quality issues
        print("Cleaning data quality issues...")
        
        # Clean Age column (remove trailing underscores, handle outliers)
        if 'Age' in all_data.columns:
            all_data['Age'] = all_data['Age'].astype(str).str.replace('_', '').str.replace('#F%$D@*&8', '')
            all_data['Age'] = pd.to_numeric(all_data['Age'], errors='coerce')
            # Handle age outliers (reasonable range: 18-100)
            all_data.loc[all_data['Age'] > 100, 'Age'] = np.nan
            all_data.loc[all_data['Age'] < 18, 'Age'] = np.nan
        
        # Clean SSN column (handle corrupted entries)
        if 'SSN' in all_data.columns:
            all_data['SSN'] = all_data['SSN'].astype(str).str.replace('#F%$D@*&8', '')
            # Create a feature for valid SSN format
            all_data['SSN_Valid'] = all_data['SSN'].str.match(r'\d{3}-\d{2}-\d{4}').astype(int)
        
        # Clean Occupation column
        if 'Occupation' in all_data.columns:
            all_data['Occupation'] = all_data['Occupation'].str.replace('_______', 'Unknown')
            all_data['Occupation'] = all_data['Occupation'].fillna('Unknown')
        
        # Clean Payment_Behaviour column
        if 'Payment_Behaviour' in all_data.columns:
            all_data['Payment_Behaviour'] = all_data['Payment_Behaviour'].str.replace('!@9#%8', 'Unknown')
        
        # Handle numeric columns with corrupted values
        numeric_columns = all_data.select_dtypes(include=[np.number]).columns
        
        # Convert string numeric columns to numeric
        string_numeric_cols = ['Annual_Income', 'Outstanding_Debt', 'Num_of_Loan', 
                              'Num_of_Delayed_Payment', 'Changed_Credit_Limit', 
                              'Amount_invested_monthly', 'Monthly_Balance']
        
        for col in string_numeric_cols:
            if col in all_data.columns:
                # Clean and convert to numeric
                all_data[col] = all_data[col].astype(str).str.replace('_', '').str.replace('#F%$D@*&8', '')
                all_data[col] = pd.to_numeric(all_data[col], errors='coerce')
        
        # Now handle outliers in numeric columns
        all_numeric_cols = all_data.select_dtypes(include=[np.number]).columns
        for col in all_numeric_cols:
            # Handle extreme outliers and negative values where they shouldn't exist
            if col in ['Annual_Income', 'Monthly_Inhand_Salary']:
                all_data.loc[all_data[col] < 0, col] = np.nan
                # Handle extremely high values (likely data entry errors)
                q99 = all_data[col].quantile(0.99)
                if q99 > 0:  # Only if we have valid data
                    all_data.loc[all_data[col] > q99 * 5, col] = np.nan
            
            if col in ['Num_Bank_Accounts', 'Num_Credit_Card']:
                all_data.loc[all_data[col] < 0, col] = 0
                all_data.loc[all_data[col] > 50, col] = np.nan  # Reasonable upper limit
        
        # Handle Credit_History_Age
        if 'Credit_History_Age' in all_data.columns:
            all_data['Credit_History_Age'] = all_data['Credit_History_Age'].str.replace('NA', '')
            # Extract years from "X Years and Y Months" format
            def extract_credit_history_years(text):
                if pd.isna(text) or text == '':
                    return np.nan
                try:
                    if 'Year' in str(text):
                        years = 0
                        months = 0
                        text_str = str(text)
                        if 'Year' in text_str:
                            years_part = text_str.split('Year')[0].strip()
                            years = int(years_part) if years_part.isdigit() else 0
                        if 'Month' in text_str:
                            months_part = text_str.split('and')[-1].split('Month')[0].strip()
                            months = int(months_part) if months_part.isdigit() else 0
                        return years + months/12
                    return np.nan
                except:
                    return np.nan
            
            all_data['Credit_History_Years'] = all_data['Credit_History_Age'].apply(extract_credit_history_years)
        
        # Handle Amount_invested_monthly column
        if 'Amount_invested_monthly' in all_data.columns:
            all_data['Amount_invested_monthly'] = all_data['Amount_invested_monthly'].astype(str).str.replace('__10000__', '10000')
            all_data['Amount_invested_monthly'] = pd.to_numeric(all_data['Amount_invested_monthly'], errors='coerce')
        
        # Create additional features
        print("Creating additional features...")
        
        # Ensure numeric columns are properly converted
        if 'Annual_Income' in all_data.columns and 'Monthly_Inhand_Salary' in all_data.columns:
            # Convert to numeric if they're still strings
            all_data['Annual_Income'] = pd.to_numeric(all_data['Annual_Income'], errors='coerce')
            all_data['Monthly_Inhand_Salary'] = pd.to_numeric(all_data['Monthly_Inhand_Salary'], errors='coerce')
            
            # Create ratio with safe division
            annual_income_safe = all_data['Annual_Income'].fillna(1).replace(0, 1)
            all_data['Income_Consistency'] = (all_data['Monthly_Inhand_Salary'] * 12) / annual_income_safe
        
        if 'Outstanding_Debt' in all_data.columns and 'Annual_Income' in all_data.columns:
            # Ensure both are numeric
            all_data['Outstanding_Debt'] = pd.to_numeric(all_data['Outstanding_Debt'], errors='coerce')
            annual_income_safe = all_data['Annual_Income'].fillna(1).replace(0, 1)
            all_data['Debt_to_Income'] = all_data['Outstanding_Debt'] / annual_income_safe
        
        if 'Total_EMI_per_month' in all_data.columns and 'Monthly_Inhand_Salary' in all_data.columns:
            monthly_salary_safe = all_data['Monthly_Inhand_Salary'].fillna(1).replace(0, 1)
            all_data['EMI_to_Income'] = all_data['Total_EMI_per_month'] / monthly_salary_safe
        
        # Credit utilization categories
        if 'Credit_Utilization_Ratio' in all_data.columns:
            all_data['Credit_Util_Category'] = pd.cut(all_data['Credit_Utilization_Ratio'], 
                                                     bins=[0, 30, 60, 100], 
                                                     labels=['Low', 'Medium', 'High'])
        
        # Store preprocessed data
        self.preprocessed_data = all_data
        self.train_size = len(train_data)
        
        print(f"Preprocessed data shape: {all_data.shape}")
        return True
    
    def encode_features(self):
        """Encode categorical features and handle missing values"""
        print("\n" + "="*50)
        print("FEATURE ENCODING")
        print("="*50)
        
        data = self.preprocessed_data.copy()
        
        # Separate numeric and categorical columns
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()
        
        # Remove ID columns and non-predictive columns
        id_columns = ['ID', 'Customer_ID']
        categorical_columns = [col for col in categorical_columns if col not in id_columns]
        
        print(f"Numeric columns: {len(numeric_columns)}")
        print(f"Categorical columns: {len(categorical_columns)}")
        
        # Handle missing values in numeric columns
        numeric_imputer = SimpleImputer(strategy='median')
        data[numeric_columns] = numeric_imputer.fit_transform(data[numeric_columns])
        
        # Handle missing values in categorical columns
        for col in categorical_columns:
            data[col] = data[col].fillna('Unknown')
        
        # Encode categorical variables
        for col in categorical_columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            self.label_encoders[col] = le
        
        # Select final features
        feature_columns = numeric_columns + categorical_columns
        feature_columns = [col for col in feature_columns if col not in id_columns]
        
        self.feature_names = feature_columns
        self.processed_data = data[feature_columns]
        
        print(f"Final feature set: {len(self.feature_names)} features")
        return True
    
    def prepare_training_data(self):
        """Prepare final training and test sets"""
        print("\n" + "="*50)
        print("PREPARING TRAINING DATA")
        print("="*50)
        
        # Split back into train and test
        self.X_train = self.processed_data[:self.train_size]
        self.X_test = self.processed_data[self.train_size:]
        self.y_train = self.target
        
        # Encode target variable
        if self.y_train.dtype == 'object':
            le_target = LabelEncoder()
            self.y_train = le_target.fit_transform(self.y_train)
            self.target_encoder = le_target
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        print(f"Target distribution: {np.bincount(self.y_train)}")
        
        # Scale features
        self.scaler = RobustScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return True
    
    def train_models(self):
        """Train multiple models and select the best one"""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Define models to try
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'),
            'GradientBoosting': GradientBoostingClassifier(random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        self.model_scores = {}
        self.trained_models = {}
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Use scaled data for linear models
            if name in ['LogisticRegression', 'SVM']:
                X_train_use = self.X_train_scaled
            else:
                X_train_use = self.X_train
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5, scoring='accuracy')
            mean_score = cv_scores.mean()
            
            self.model_scores[name] = mean_score
            self.trained_models[name] = model
            
            print(f"{name} CV Score: {mean_score:.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(self.model_scores, key=self.model_scores.get)
        self.best_model = self.trained_models[best_model_name]
        self.best_model_name = best_model_name
        
        print(f"\nBest model: {best_model_name} with score: {self.model_scores[best_model_name]:.4f}")
        
        return True
    
    def evaluate_model(self):
        """Evaluate the best model"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Split training data for evaluation
        X_train_eval, X_val_eval, y_train_eval, y_val_eval = train_test_split(
            self.X_train, self.y_train, test_size=0.2, random_state=42, stratify=self.y_train
        )
        
        # Use appropriate data format
        if self.best_model_name in ['LogisticRegression', 'SVM']:
            X_train_eval = self.scaler.transform(X_train_eval)
            X_val_eval = self.scaler.transform(X_val_eval)
        
        # Retrain best model on training subset
        self.best_model.fit(X_train_eval, y_train_eval)
        
        # Predictions
        y_pred = self.best_model.predict(X_val_eval)
        
        # Evaluation metrics
        accuracy = accuracy_score(y_val_eval, y_pred)
        print(f"Validation Accuracy: {accuracy:.4f}")
        
        # Classification report
        if hasattr(self, 'target_encoder'):
            target_names = self.target_encoder.classes_
        else:
            target_names = None
        
        print("\nClassification Report:")
        print(classification_report(y_val_eval, y_pred, target_names=target_names))
        
        # Confusion Matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_val_eval, y_pred)
        print(cm)
        
        # Feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10))
        
        return True
    
    def make_predictions(self):
        """Make predictions on test set"""
        print("\n" + "="*50)
        print("MAKING PREDICTIONS")
        print("="*50)
        
        # Use appropriate data format for final training
        if self.best_model_name in ['LogisticRegression', 'SVM']:
            X_train_final = self.X_train_scaled
            X_test_final = self.X_test_scaled
        else:
            X_train_final = self.X_train
            X_test_final = self.X_test
        
        # Retrain on full training set
        self.best_model.fit(X_train_final, self.y_train)
        
        # Make predictions
        self.test_predictions = self.best_model.predict(X_test_final)
        
        # Convert back to original labels if encoded
        if hasattr(self, 'target_encoder'):
            self.test_predictions_labels = self.target_encoder.inverse_transform(self.test_predictions)
        else:
            self.test_predictions_labels = self.test_predictions
        
        print(f"Predictions completed for {len(self.test_predictions)} samples")
        print(f"Prediction distribution: {np.bincount(self.test_predictions)}")
        
        return True
    
    def save_results(self):
        """Save predictions and model summary"""
        print("\n" + "="*50)
        print("SAVING RESULTS")
        print("="*50)
        
        # Create submission file
        if 'ID' in self.test_df.columns:
            submission_df = pd.DataFrame({
                'ID': self.test_df['ID'],
                'Credit_Score': self.test_predictions_labels
            })
        else:
            submission_df = pd.DataFrame({
                'Prediction': self.test_predictions_labels
            })
        
        submission_df.to_csv('credit_score_predictions.csv', index=False)
        print("Predictions saved to 'credit_score_predictions.csv'")
        
        # Save model summary
        summary = {
            'Best Model': self.best_model_name,
            'Cross-validation Score': self.model_scores[self.best_model_name],
            'Number of Features': len(self.feature_names),
            'Training Samples': len(self.X_train),
            'Test Samples': len(self.X_test)
        }
        
        with open('model_summary.txt', 'w') as f:
            f.write("Credit Score Classification Model Summary\n")
            f.write("="*50 + "\n\n")
            for key, value in summary.items():
                f.write(f"{key}: {value}\n")
            
            f.write(f"\nAll Model Scores:\n")
            for model, score in self.model_scores.items():
                f.write(f"{model}: {score:.4f}\n")
            
            f.write(f"\nFeature List:\n")
            for i, feature in enumerate(self.feature_names, 1):
                f.write(f"{i}. {feature}\n")
        
        print("Model summary saved to 'model_summary.txt'")
        return True
    
    def run_complete_pipeline(self):
        """Execute the complete machine learning pipeline"""
        print("Starting Credit Score Classification Pipeline...")
        
        steps = [
            ("Loading Data", self.load_data),
            ("Exploring Data", self.explore_data),
            ("Preprocessing Data", self.preprocess_data),
            ("Encoding Features", self.encode_features),
            ("Preparing Training Data", self.prepare_training_data),
            ("Training Models", self.train_models),
            ("Evaluating Model", self.evaluate_model),
            ("Making Predictions", self.make_predictions),
            ("Saving Results", self.save_results)
        ]
        
        for step_name, step_func in steps:
            print(f"\n{'='*60}")
            print(f"STEP: {step_name}")
            print(f"{'='*60}")
            
            success = step_func()
            if not success:
                print(f"Pipeline failed at step: {step_name}")
                return False
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Best model: {self.best_model_name}")
        print(f"Model score: {self.model_scores[self.best_model_name]:.4f}")
        print("Check 'credit_score_predictions.csv' for results")
        print("Check 'model_summary.txt' for detailed summary")
        
        return True


def main():
    """Main execution function"""
    # Create and run the classifier
    classifier = CreditScoreClassifier()
    classifier.run_complete_pipeline()


if __name__ == "__main__":
    main()