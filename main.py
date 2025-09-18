#!/usr/bin/env python3
"""
Main demonstration script for Advanced LightGBM Model
This script showcases the complete workflow from data generation to model evaluation.
"""

import os
import sys
import logging
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from lightgbm_model import AdvancedLightGBMModel
from data_generator import AdvancedDataGenerator
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories for the project."""
    directories = ['data', 'models', 'logs', 'plots']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    logger.info("Created project directories")

def demonstrate_data_generation():
    """Demonstrate realistic data generation capabilities."""
    logger.info("=== Data Generation Demonstration ===")
    
    generator = AdvancedDataGenerator(random_state=42)
    
    # Generate different types of datasets
    datasets = {}
    
    # Financial dataset
    logger.info("Generating financial dataset...")
    financial_data, financial_target = generator.generate_financial_data(
        n_samples=10000, n_features=25
    )
    datasets['financial'] = (financial_data, financial_target)
    
    # E-commerce dataset
    logger.info("Generating e-commerce dataset...")
    ecommerce_data, ecommerce_target = generator.generate_ecommerce_data(
        n_samples=8000, n_features=20
    )
    datasets['ecommerce'] = (ecommerce_data, ecommerce_target)
    
    # Healthcare dataset
    logger.info("Generating healthcare dataset...")
    healthcare_data, healthcare_target = generator.generate_healthcare_data(
        n_samples=5000, n_features=30
    )
    datasets['healthcare'] = (healthcare_data, healthcare_target)
    
    # Create database
    logger.info("Creating SQLite database...")
    generator.create_database('data/demo_datasets.db', datasets)
    
    return datasets

def demonstrate_model_training(datasets):
    """Demonstrate advanced model training with different datasets."""
    logger.info("=== Model Training Demonstration ===")
    
    results = {}
    
    for dataset_name, (features, target) in datasets.items():
        logger.info(f"\nTraining model on {dataset_name} dataset...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=42, stratify=target
        )
        
        # Initialize model
        model = AdvancedLightGBMModel(task_type='binary', random_state=42)
        
        # Train with optimization (reduced trials for demo)
        logger.info(f"Training {dataset_name} model with hyperparameter optimization...")
        model.train(
            X_train.values, y_train.values,
            X_test.values, y_test.values,
            use_optuna=True,
            n_trials=20  # Reduced for demo speed
        )
        
        # Cross-validation
        logger.info(f"Performing cross-validation for {dataset_name}...")
        cv_scores = model.cross_validate(features.values, target.values, cv_folds=3)
        
        # Evaluation
        logger.info(f"Evaluating {dataset_name} model...")
        evaluation_results = model.evaluate(X_test.values, y_test.values)
        
        # Save model
        model_path = f'models/{dataset_name}_model.joblib'
        model.save_model(model_path)
        logger.info(f"Saved {dataset_name} model to {model_path}")
        
        # Store results
        results[dataset_name] = {
            'model': model,
            'cv_scores': cv_scores,
            'evaluation': evaluation_results,
            'test_data': (X_test, y_test)
        }
        
        # Print summary
        logger.info(f"{dataset_name.upper()} RESULTS:")
        logger.info(f"  Accuracy: {evaluation_results['accuracy']:.4f}")
        logger.info(f"  F1 Score: {evaluation_results['f1_score']:.4f}")
        logger.info(f"  ROC AUC: {evaluation_results['roc_auc']:.4f}")
        logger.info(f"  CV Score: {cv_scores['mean_score']:.4f} (+/- {cv_scores['std_score']:.4f})")
    
    return results

def demonstrate_model_comparison(results):
    """Compare models across different datasets."""
    logger.info("=== Model Comparison ===")
    
    comparison_data = []
    
    for dataset_name, result in results.items():
        evaluation = result['evaluation']
        cv_scores = result['cv_scores']
        
        comparison_data.append({
            'Dataset': dataset_name.capitalize(),
            'Accuracy': f"{evaluation['accuracy']:.4f}",
            'F1 Score': f"{evaluation['f1_score']:.4f}",
            'ROC AUC': f"{evaluation['roc_auc']:.4f}",
            'CV Score': f"{cv_scores['mean_score']:.4f}",
            'CV Std': f"{cv_scores['std_score']:.4f}"
        })
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    logger.info("\nMODEL PERFORMANCE COMPARISON:")
    logger.info("\n" + comparison_df.to_string(index=False))
    
    # Save comparison to CSV
    comparison_df.to_csv('data/model_comparison.csv', index=False)
    logger.info("\nComparison saved to data/model_comparison.csv")

def demonstrate_feature_importance(results):
    """Demonstrate feature importance analysis."""
    logger.info("=== Feature Importance Analysis ===")
    
    for dataset_name, result in results.items():
        model = result['model']
        
        if model.feature_importance is not None:
            logger.info(f"\nTop 10 features for {dataset_name}:")
            top_features = model.feature_importance.head(10)
            
            for idx, row in top_features.iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.2f}")

def demonstrate_model_loading():
    """Demonstrate loading and using saved models."""
    logger.info("=== Model Loading Demonstration ===")
    
    # Load a saved model
    model_path = 'models/financial_model.joblib'
    if os.path.exists(model_path):
        logger.info(f"Loading model from {model_path}...")
        loaded_model = AdvancedLightGBMModel.load_model(model_path)
        
        logger.info("Model loaded successfully!")
        logger.info(f"Task type: {loaded_model.task_type}")
        logger.info(f"Optimized: {'Yes' if loaded_model.best_params else 'No'}")
        
        # Generate sample data for prediction
        generator = AdvancedDataGenerator(random_state=42)
        sample_data, _ = generator.generate_financial_data(n_samples=5, n_features=25)
        
        # Make predictions
        predictions = loaded_model.predict(sample_data.values)
        probabilities = loaded_model.predict(sample_data.values, return_proba=True)
        
        logger.info("\nSample predictions:")
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            logger.info(f"  Sample {i+1}: Prediction={pred}, Probability={prob:.4f}")
    else:
        logger.warning(f"Model file {model_path} not found. Skipping loading demonstration.")

def main():
    """Main demonstration function."""
    logger.info("Starting Advanced LightGBM Model Demonstration")
    logger.info("=" * 60)
    
    try:
        # Create directories
        create_directories()
        
        # Demonstrate data generation
        datasets = demonstrate_data_generation()
        
        # Demonstrate model training
        results = demonstrate_model_training(datasets)
        
        # Compare models
        demonstrate_model_comparison(results)
        
        # Feature importance analysis
        demonstrate_feature_importance(results)
        
        # Model loading demonstration
        demonstrate_model_loading()
        
        logger.info("=" * 60)
        logger.info("Demonstration completed successfully!")
        logger.info("\nNext steps:")
        logger.info("1. Run 'streamlit run app.py' for the interactive web interface")
        logger.info("2. Check the 'data/' directory for generated datasets")
        logger.info("3. Check the 'models/' directory for saved models")
        logger.info("4. Explore the configuration in 'config/config.yaml'")
        
    except Exception as e:
        logger.error(f"Demonstration failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
