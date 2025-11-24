#!/usr/bin/env python3
"""
Simple Confusion Matrix Generator
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def create_simple_confusion_matrix():
    """Create confusion matrix from model results"""
    
    # Sample confusion matrix from our model results (from earlier output)
    # Good: precision 0.59, recall 0.62, support 3566
    # Poor: precision 0.74, recall 0.63, support 5799  
    # Standard: precision 0.73, recall 0.77, support 10635
    
    # Actual confusion matrix from model output
    cm = np.array([[2224,   51, 1291],   # Good
                   [ 339, 3670, 1790],   # Poor  
                   [1193, 1237, 8205]])  # Standard
    
    class_names = ['Good', 'Poor', 'Standard']
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix - Credit Score Classification\n(Gradient Boosting Model)', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Credit Score', fontsize=14)
    plt.ylabel('Actual Credit Score', fontsize=14)
    
    # Calculate and add accuracy
    accuracy = (cm.diagonal().sum() / cm.sum()) * 100
    plt.figtext(0.5, 0.02, f'Overall Accuracy: {accuracy:.2f}%', 
                ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('13_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Confusion Matrix saved as '13_confusion_matrix.png'")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    
    # Print detailed metrics
    print("\nDetailed Metrics:")
    total = cm.sum()
    for i, class_name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{class_name}:")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall: {recall:.3f}")
        print(f"  F1-Score: {f1:.3f}")
        print(f"  Support: {cm[i, :].sum()}")
        print()

def create_normalized_confusion_matrix():
    """Create normalized confusion matrix (percentages)"""
    
    # Same confusion matrix
    cm = np.array([[2224,   51, 1291],   # Good
                   [ 339, 3670, 1790],   # Poor  
                   [1193, 1237, 8205]])  # Standard
    
    # Normalize by row (actual classes)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    class_names = ['Good', 'Poor', 'Standard']
    
    plt.figure(figsize=(10, 8))
    
    # Create heatmap with percentages
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})
    
    plt.title('Normalized Confusion Matrix - Credit Score Classification\n(Percentages by Actual Class)', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Credit Score', fontsize=14)
    plt.ylabel('Actual Credit Score', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('14_normalized_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Normalized Confusion Matrix saved as '14_normalized_confusion_matrix.png'")

if __name__ == "__main__":
    print("Creating Confusion Matrices...")
    create_simple_confusion_matrix()
    create_normalized_confusion_matrix()
    print("Confusion matrices completed!")