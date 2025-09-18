"""
Advanced LightGBM Model Implementation with Latest Features
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
import mlflow
import mlflow.lightgbm
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, roc_curve, f1_score, accuracy_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
from typing import Dict, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AdvancedLightGBMModel:
    """
    Advanced LightGBM model with hyperparameter tuning, cross-validation,
    and comprehensive evaluation capabilities.
    """
    
    def __init__(self, task_type: str = 'binary', random_state: int = 42):
        """
        Initialize the LightGBM model.
        
        Args:
            task_type: Type of task ('binary', 'multiclass', 'regression')
            random_state: Random state for reproducibility
        """
        self.task_type = task_type
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.feature_importance = None
        self.cv_scores = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder() if task_type == 'multiclass' else None
        
    def _get_default_params(self) -> Dict[str, Any]:
        """Get default parameters based on task type."""
        base_params = {
            'boosting_type': 'gbdt',
            'random_state': self.random_state,
            'n_jobs': -1,
            'verbose': -1,
            'force_col_wise': True,  # Latest LightGBM optimization
        }
        
        if self.task_type == 'binary':
            base_params.update({
                'objective': 'binary',
                'metric': 'binary_logloss',
                'is_unbalance': True,
            })
        elif self.task_type == 'multiclass':
            base_params.update({
                'objective': 'multiclass',
                'metric': 'multi_logloss',
            })
        else:  # regression
            base_params.update({
                'objective': 'regression',
                'metric': 'rmse',
            })
            
        return base_params
    
    def optimize_hyperparameters(self, X: np.ndarray, y: np.ndarray, 
                                n_trials: int = 100, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Optimize hyperparameters using Optuna.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_trials: Number of optimization trials
            cv_folds: Number of cross-validation folds
            
        Returns:
            Best parameters dictionary
        """
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
        
        def objective(trial):
            params = self._get_default_params()
            
            # Suggest hyperparameters
            params.update({
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 10, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'min_child_weight': trial.suggest_float('min_child_weight', 0.01, 10.0),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
            })
            
            # Cross-validation
            cv_results = lgb.cv(
                params,
                lgb.Dataset(X, label=y),
                num_boost_round=1000,
                nfold=cv_folds,
                stratified=True if self.task_type != 'regression' else False,
                shuffle=True,
                seed=self.random_state,
                return_cvbooster=True,
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
            return cv_results['valid_0'][params['metric'] + '-mean'][-1]
        
        # Run optimization
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params = study.best_params
        logger.info(f"Best parameters found: {self.best_params}")
        
        return self.best_params
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              use_optuna: bool = True, n_trials: int = 100) -> 'AdvancedLightGBMModel':
        """
        Train the LightGBM model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            use_optuna: Whether to use Optuna for hyperparameter tuning
            n_trials: Number of Optuna trials
            
        Returns:
            Self for method chaining
        """
        logger.info("Starting model training")
        
        # Prepare data
        if self.label_encoder:
            y_train = self.label_encoder.fit_transform(y_train)
            if y_val is not None:
                y_val = self.label_encoder.transform(y_val)
        
        # Feature scaling (optional for tree-based models but can help)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val) if X_val is not None else None
        
        # Hyperparameter optimization
        if use_optuna:
            self.optimize_hyperparameters(X_train_scaled, y_train, n_trials=n_trials)
            params = self._get_default_params()
            params.update(self.best_params)
        else:
            params = self._get_default_params()
            params.update({
                'learning_rate': 0.05,
                'num_leaves': 31,
                'max_depth': -1,
                'min_child_samples': 20,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
            })
        
        # Create datasets
        train_data = lgb.Dataset(X_train_scaled, label=y_train)
        valid_sets = [train_data]
        valid_names = ['train']
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val_scaled, label=y_val, reference=train_data)
            valid_sets.append(val_data)
            valid_names.append('valid')
        
        # Train model with MLflow tracking
        with mlflow.start_run():
            mlflow.log_params(params)
            
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=valid_sets,
                valid_names=valid_names,
                num_boost_round=1000,
                callbacks=[
                    lgb.early_stopping(50),
                    lgb.log_evaluation(100)
                ]
            )
            
            # Log model
            mlflow.lightgbm.log_model(self.model, "lightgbm_model")
            
            # Feature importance
            self.feature_importance = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(X_train.shape[1])],
                'importance': self.model.feature_importance(importance_type='gain')
            }).sort_values('importance', ascending=False)
            
            mlflow.log_metric("best_iteration", self.model.best_iteration)
        
        logger.info(f"Model training completed. Best iteration: {self.model.best_iteration}")
        return self
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv_folds: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            
        Returns:
            Cross-validation scores dictionary
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation")
        
        if self.label_encoder:
            y = self.label_encoder.fit_transform(y)
        
        X_scaled = self.scaler.fit_transform(X)
        
        params = self._get_default_params()
        if self.best_params:
            params.update(self.best_params)
        
        cv_results = lgb.cv(
            params,
            lgb.Dataset(X_scaled, label=y),
            num_boost_round=1000,
            nfold=cv_folds,
            stratified=True if self.task_type != 'regression' else False,
            shuffle=True,
            seed=self.random_state,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
            return_cvbooster=True
        )
        
        metric_name = params['metric']
        self.cv_scores = {
            'mean_score': np.mean(cv_results[f'valid_0'][f'{metric_name}-mean']),
            'std_score': np.std(cv_results[f'valid_0'][f'{metric_name}-mean']),
            'best_iteration': len(cv_results[f'valid_0'][f'{metric_name}-mean'])
        }
        
        logger.info(f"CV Score: {self.cv_scores['mean_score']:.4f} (+/- {self.cv_scores['std_score']:.4f})")
        return self.cv_scores
    
    def predict(self, X: np.ndarray, return_proba: bool = False) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix
            return_proba: Whether to return probabilities
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        
        if return_proba or self.task_type == 'regression':
            predictions = self.model.predict(X_scaled, num_iteration=self.model.best_iteration)
        else:
            proba = self.model.predict(X_scaled, num_iteration=self.model.best_iteration)
            if self.task_type == 'binary':
                predictions = (proba > 0.5).astype(int)
            else:  # multiclass
                predictions = np.argmax(proba, axis=1)
                if self.label_encoder:
                    predictions = self.label_encoder.inverse_transform(predictions)
        
        return predictions
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Evaluation metrics dictionary
        """
        logger.info("Evaluating model performance")
        
        y_pred = self.predict(X_test)
        y_proba = self.predict(X_test, return_proba=True)
        
        if self.task_type == 'binary':
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        elif self.task_type == 'multiclass':
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred, average='weighted'),
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        else:  # regression
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            metrics = {
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'mae': mean_absolute_error(y_test, y_pred),
                'r2_score': r2_score(y_test, y_pred)
            }
        
        return metrics
    
    def plot_feature_importance(self, top_n: int = 20) -> None:
        """Plot feature importance."""
        if self.feature_importance is None:
            raise ValueError("Feature importance not available. Train model first.")
        
        plt.figure(figsize=(10, 8))
        top_features = self.feature_importance.head(top_n)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance (Gain)')
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Plot confusion matrix."""
        y_pred = self.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Plot ROC curve for binary classification."""
        if self.task_type != 'binary':
            raise ValueError("ROC curve only available for binary classification")
        
        y_proba = self.predict(X_test, return_proba=True)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save. Train model first.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'best_params': self.best_params,
            'feature_importance': self.feature_importance,
            'task_type': self.task_type
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'AdvancedLightGBMModel':
        """Load a saved model."""
        model_data = joblib.load(filepath)
        
        instance = cls(task_type=model_data['task_type'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.label_encoder = model_data['label_encoder']
        instance.best_params = model_data['best_params']
        instance.feature_importance = model_data['feature_importance']
        
        return instance
