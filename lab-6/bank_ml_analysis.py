import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV
import warnings
import os
warnings.filterwarnings('ignore')

# Create assets directory if it doesn't exist
os.makedirs('assets', exist_ok=True)

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Task i.a: Load and explore the dataset"""
    print("=" * 60)
    print("I. DATA EXPLORATION AND PREPROCESSING")
    print("=" * 60)
    
    # Load the dataset
    df = pd.read_csv('data/bank.csv')
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of samples: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDataset Information:")
    print(df.info())
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    print("\nTarget Variable Distribution:")
    target_counts = df['deposit'].value_counts()
    print(target_counts)
    print(f"Percentage distribution:\n{df['deposit'].value_counts(normalize=True) * 100}")
    
    # Save target distribution plot
    plt.figure(figsize=(10, 6))
    target_counts.plot(kind='bar', color=['skyblue', 'lightcoral'])
    plt.title('Target Variable Distribution (Deposit)', fontsize=14, fontweight='bold')
    plt.xlabel('Deposit', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(rotation=0)
    for i, count in enumerate(target_counts):
        plt.text(i, count + 50, str(count), ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig('assets/target_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

def check_missing_values(df):
    """Task i.b: Check for and handle missing values"""
    print("\n" + "=" * 60)
    print("MISSING VALUES ANALYSIS")
    print("=" * 60)
    
    print("\nMissing values per column:")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found")
    
    # Check for 'unknown' values in categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    print("\nChecking for 'unknown' values in categorical columns:")
    for col in categorical_cols:
        unknown_count = (df[col] == 'unknown').sum()
        if unknown_count > 0:
            print(f"{col}: {unknown_count} unknown values ({unknown_count/len(df)*100:.2f}%)")
    
    return df

def encode_categorical_features(df):
    """Task i.c: Encode categorical features"""
    print("\n" + "=" * 60)
    print("CATEGORICAL FEATURE ENCODING")
    print("=" * 60)
    
    # Make a copy to avoid modifying original
    df_encoded = df.copy()
    
    # Identify categorical columns (excluding target)
    categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    categorical_cols.remove('deposit')  # Remove target variable
    
    print(f"Categorical columns to encode: {categorical_cols}")
    
    # Use Label Encoding for all categorical features
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le
        print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Encode target variable
    target_encoder = LabelEncoder()
    df_encoded['deposit'] = target_encoder.fit_transform(df_encoded['deposit'])
    print(f"\nTarget encoding: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
    
    print(f"\nEncoded dataset shape: {df_encoded.shape}")
    print("First 5 rows of encoded dataset:")
    print(df_encoded.head())
    
    return df_encoded, label_encoders, target_encoder

def split_data(df_encoded):
    """Task ii.a: Split dataset into 80% training and 20% test data"""
    print("\n" + "=" * 60)
    print("II. TRAIN-TEST SPLIT AND DECISION TREE MODEL")
    print("=" * 60)
    
    # Separate features and target
    X = df_encoded.drop('deposit', axis=1)
    y = df_encoded['deposit']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    print(f"Training set target distribution: {np.bincount(y_train)}")
    print(f"Test set target distribution: {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test

def train_decision_tree(X_train, y_train):
    """Task ii.b: Train a Decision Tree classifier"""
    print("\nTraining Decision Tree Classifier...")
    
    # Create and train the model
    dt_classifier = DecisionTreeClassifier(random_state=42)
    dt_classifier.fit(X_train, y_train)
    
    print("Decision Tree model trained successfully!")
    print(f"Tree depth: {dt_classifier.get_depth()}")
    print(f"Number of leaves: {dt_classifier.get_n_leaves()}")
    
    # Save decision tree visualization
    plt.figure(figsize=(20, 15))
    plot_tree(dt_classifier, feature_names=X_train.columns, 
              class_names=['no', 'yes'], filled=True, rounded=True,
              max_depth=3, fontsize=10)
    plt.title('Decision Tree Visualization (First 3 Levels)', fontsize=16, fontweight='bold')
    plt.savefig('assets/decision_tree.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return dt_classifier

def make_predictions_and_evaluate(model, X_test, y_test, target_encoder):
    """Task iii: Make predictions and evaluate the model"""
    print("\n" + "=" * 60)
    print("III. PREDICTIONS AND MODEL EVALUATION")
    print("=" * 60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Create comparison table
    comparison_df = pd.DataFrame({
        'Actual': target_encoder.inverse_transform(y_test),
        'Predicted': target_encoder.inverse_transform(y_pred)
    })
    
    print("\nPrediction Comparison (First 20 samples):")
    print(comparison_df.head(20))
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy Score: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_encoder.classes_,
                yticklabels=target_encoder.classes_)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.tight_layout()
    plt.savefig('assets/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save prediction comparison table
    comparison_df.to_csv('assets/prediction_comparison.csv', index=False)
    print("\nPrediction comparison table saved to 'assets/prediction_comparison.csv'")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=target_encoder.classes_))
    
    return y_pred, accuracy, cm

def analyze_feature_importance(model, X_train):
    """Task iv: Feature importance analysis"""
    print("\n" + "=" * 60)
    print("IV. FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    # Get feature importances
    feature_importance = model.feature_importances_
    feature_names = X_train.columns
    
    # Create DataFrame for better visualization
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=False)
    
    print("\nFeature Importance Rankings:")
    print(importance_df.round(4))
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis')
    plt.title('Feature Importance - Decision Tree Classifier', fontsize=16, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.tight_layout()
    plt.savefig('assets/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save feature importance data
    importance_df.to_csv('assets/feature_importance.csv', index=False)
    print("\nFeature importance data saved to 'assets/feature_importance.csv'")
    
    return importance_df

def hyperparameter_tuning(X_train, y_train, X_test, y_test):
    """Task v: Hyperparameter tuning"""
    print("\n" + "=" * 60)
    print("V. HYPERPARAMETER TUNING")
    print("=" * 60)
    
    print("Performing GridSearchCV for hyperparameter tuning...")
    
    # Define parameter grid
    param_grid = {
        'max_depth': [3, 5, 7, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10, 20, 50],
        'min_samples_leaf': [1, 2, 5, 10]
    }
    
    # Create GridSearchCV object
    grid_search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters found: {grid_search.best_params_}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")
    
    # Get the best model
    best_model = grid_search.best_estimator_
    
    # Evaluate on test set
    y_pred_tuned = best_model.predict(X_test)
    accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
    
    print(f"Test set accuracy with tuned model: {accuracy_tuned:.4f} ({accuracy_tuned*100:.2f}%)")
    
    return best_model, accuracy_tuned, grid_search.best_params_

def compare_models(original_accuracy, tuned_accuracy, best_params):
    """Compare accuracy before and after tuning"""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    print(f"Original Model Accuracy: {original_accuracy:.4f} ({original_accuracy*100:.2f}%)")
    print(f"Tuned Model Accuracy: {tuned_accuracy:.4f} ({tuned_accuracy*100:.2f}%)")
    
    improvement = tuned_accuracy - original_accuracy
    print(f"Accuracy Improvement: {improvement:.4f} ({improvement*100:.2f}%)")
    
    if improvement > 0:
        print("✓ Hyperparameter tuning improved the model performance!")
    else:
        print("✗ Hyperparameter tuning did not improve the model performance.")
    
    print(f"\nBest Hyperparameters: {best_params}")
    
    # Create and save model comparison plot
    models = ['Original Model', 'Tuned Model']
    accuracies = [original_accuracy * 100, tuned_accuracy * 100]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['lightblue', 'lightgreen'])
    plt.title('Model Comparison: Accuracy Before vs After Tuning', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.ylim(0, 100)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('assets/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save comparison results
    comparison_results = {
        'Original_Accuracy': original_accuracy,
        'Tuned_Accuracy': tuned_accuracy,
        'Improvement': improvement,
        'Best_Parameters': str(best_params)
    }
    
    comparison_df = pd.DataFrame([comparison_results])
    comparison_df.to_csv('assets/model_comparison_results.csv', index=False)
    print("\nModel comparison results saved to 'assets/model_comparison_results.csv'")

def main():
    """Main function to execute all tasks"""
    print("BANK MARKETING DATASET - MACHINE LEARNING ANALYSIS")
    print("=" * 60)
    
    # Task i: Data Exploration and Preprocessing
    df = load_and_explore_data()
    df = check_missing_values(df)
    df_encoded, label_encoders, target_encoder = encode_categorical_features(df)
    
    # Task ii: Train-Test Split and Decision Tree Model
    X_train, X_test, y_train, y_test = split_data(df_encoded)
    dt_model = train_decision_tree(X_train, y_train)
    
    # Task iii: Make Predictions and Evaluate the Model
    y_pred, original_accuracy, cm = make_predictions_and_evaluate(
        dt_model, X_test, y_test, target_encoder
    )
    
    # Task iv: Feature Importance Analysis
    importance_df = analyze_feature_importance(dt_model, X_train)
    
    # Task v: Hyperparameter Tuning
    tuned_model, tuned_accuracy, best_params = hyperparameter_tuning(
        X_train, y_train, X_test, y_test
    )
    
    # Compare models
    compare_models(original_accuracy, tuned_accuracy, best_params)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)
    print("Files generated in 'assets' folder:")
    print("- target_distribution.png: Target variable distribution plot")
    print("- decision_tree.png: Decision tree visualization")
    print("- confusion_matrix.png: Confusion matrix heatmap")
    print("- feature_importance.png: Feature importance bar chart")
    print("- model_comparison.png: Model accuracy comparison chart")
    print("- prediction_comparison.csv: Actual vs predicted values")
    print("- feature_importance.csv: Feature importance rankings")
    print("- model_comparison_results.csv: Model comparison metrics")

if __name__ == "__main__":
    main()
