#!/usr/bin/env python3
"""
SVM Training Pipeline for Epilepsy Detection
Complete implementation with hyperparameter optimization and cross-validation

This module implements the SVM classifier training pipeline as described
in the manuscript with RBF kernel and optimized hyperparameters.
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, accuracy_score, precision_score,
                           recall_score, f1_score)
from sklearn.pipeline import Pipeline
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class SVMTrainingPipeline:
    """
    Complete SVM training pipeline for epilepsy detection
    
    Implements the RBF kernel SVM with hyperparameter optimization
    and comprehensive evaluation metrics as described in the manuscript.
    """
    
    def __init__(self, config_file=None, random_state=42):
        """
        Initialize SVM training pipeline
        
        Parameters:
        -----------
        config_file : str, optional
            Path to configuration file with hyperparameters
        random_state : int, default=42
            Random seed for reproducibility
        """
        self.random_state = random_state
        self.config = self._load_config(config_file) if config_file else self._get_default_config()
        
        # Initialize components
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.svm_model = None
        self.pipeline = None
        self.best_params = None
        self.training_history = []
        
        # Performance metrics storage
        self.metrics = {}
        self.cv_results = {}
    
    def _load_config(self, config_file):
        """Load configuration from JSON file"""
        with open(config_file, 'r') as f:
            return json.load(f)
    
    def _get_default_config(self):
        """Default configuration matching manuscript specifications"""
        return {
            "svm_parameters": {
                "kernel": "rbf",
                "probability": True,
                "class_weight": "balanced",
                "random_state": self.random_state
            },
            "hyperparameter_grid": {
                "svm__C": [0.1, 1, 10, 100, 1000],
                "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1],
                "svm__epsilon": [0.01, 0.1, 0.2]
            },
            "cross_validation": {
                "cv_folds": 5,
                "scoring": "accuracy",
                "n_jobs": -1
            },
            "preprocessing": {
                "standardize_features": True,
                "feature_selection": False
            },
            "evaluation": {
                "test_size": 0.2,
                "validation_size": 0.1,
                "metrics": ["accuracy", "precision", "recall", "f1", "auc"]
            }
        }
    
    def prepare_data(self, X, y, feature_names=None):
        """
        Prepare data for training with preprocessing
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix
        y : array-like, shape (n_samples,)
            Target labels
        feature_names : list, optional
            Names of features
            
        Returns:
        --------
        dict : Prepared data with train/validation/test splits
        """
        X = np.array(X)
        y = np.array(y)
        
        # Store original data info
        self.n_samples, self.n_features = X.shape
        self.feature_names = feature_names or [f'feature_{i}' for i in range(self.n_features)]
        self.class_names = np.unique(y)
        
        print(f"Data preparation:")
        print(f"  Samples: {self.n_samples}")
        print(f"  Features: {self.n_features}")
        print(f"  Classes: {len(self.class_names)} {self.class_names}")
        
        # Encode labels if they are strings
        if y.dtype == object or isinstance(y[0], str):
            y_encoded = self.label_encoder.fit_transform(y)
            self.class_mapping = dict(zip(self.label_encoder.classes_, 
                                        self.label_encoder.transform(self.label_encoder.classes_)))
        else:
            y_encoded = y
            self.class_mapping = {i: i for i in np.unique(y)}
        
        # Check for missing values
        if np.any(np.isnan(X)):
            print("Warning: Found NaN values in features. Filling with feature means.")
            X = self._handle_missing_values(X)
        
        # Store processed data
        self.X_processed = X
        self.y_processed = y_encoded
        
        return {
            'X': X,
            'y': y_encoded,
            'feature_names': self.feature_names,
            'class_mapping': self.class_mapping,
            'data_info': {
                'n_samples': self.n_samples,
                'n_features': self.n_features,
                'n_classes': len(self.class_names),
                'class_distribution': dict(zip(*np.unique(y_encoded, return_counts=True)))
            }
        }
    
    def _handle_missing_values(self, X):
        """Handle missing values in feature matrix"""
        for col in range(X.shape[1]):
            col_mean = np.nanmean(X[:, col])
            X[np.isnan(X[:, col]), col] = col_mean
        return X
    
    def create_pipeline(self):
        """Create sklearn pipeline with preprocessing and SVM"""
        
        steps = []
        
        # Add standardization if specified
        if self.config['preprocessing']['standardize_features']:
            steps.append(('scaler', StandardScaler()))
        
        # Add SVM classifier
        svm_params = self.config['svm_parameters'].copy()
        steps.append(('svm', SVC(**svm_params)))
        
        # Create pipeline
        self.pipeline = Pipeline(steps)
        
        print(f"Created pipeline with steps: {[name for name, _ in steps]}")
        
        return self.pipeline
    
    def optimize_hyperparameters(self, X, y, cv_folds=None):
        """
        Optimize SVM hyperparameters using grid search
        
        Parameters:
        -----------
        X : array-like
            Feature matrix
        y : array-like  
            Target labels
        cv_folds : int or cross-validation generator, optional
            Cross-validation strategy
            
        Returns:
        --------
        dict : Best hyperparameters and cross-validation results
        """
        if self.pipeline is None:
            self.create_pipeline()
        
        # Setup cross-validation
        cv_config = self.config['cross_validation']
        if cv_folds is None:
            cv_folds = StratifiedKFold(
                n_splits=cv_config['cv_folds'],
                shuffle=True,
                random_state=self.random_state
            )
        
        print(f"\nHyperparameter optimization:")
        print(f"  Parameter grid: {self.config['hyperparameter_grid']}")
        print(f"  CV folds: {cv_config['cv_folds']}")
        print(f"  Scoring: {cv_config['scoring']}")
        
        # Perform grid search
        grid_search = GridSearchCV(
            self.pipeline,
            param_grid=self.config['hyperparameter_grid'],
            cv=cv_folds,
            scoring=cv_config['scoring'],
            n_jobs=cv_config['n_jobs'],
            verbose=1,
            return_train_score=True
        )
        
        # Fit grid search
        grid_search.fit(X, y)
        
        # Store results
        self.best_params = grid_search.best_params_
        self.cv_results = {
            'best_score': grid_search.best_score_,
            'best_params': grid_search.best_params_,
            'cv_results': pd.DataFrame(grid_search.cv_results_),
            'best_estimator': grid_search.best_estimator_
        }
        
        # Update pipeline with best parameters
        self.pipeline = grid_search.best_estimator_
        
        print(f"\nBest hyperparameters:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return self.cv_results
    
    def train_model(self, X_train, y_train, optimize_hyperparams=True):
        """
        Train SVM model with optional hyperparameter optimization
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        optimize_hyperparams : bool, default=True
            Whether to optimize hyperparameters
            
        Returns:
        --------
        object : Trained model pipeline
        """
        print(f"\nTraining SVM model...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Training classes: {np.unique(y_train)}")
        
        # Create pipeline if not exists
        if self.pipeline is None:
            self.create_pipeline()
        
        # Optimize hyperparameters if requested
        if optimize_hyperparams:
            self.optimize_hyperparameters(X_train, y_train)
        else:
            # Train with current parameters
            self.pipeline.fit(X_train, y_train)
        
        # Store training information
        training_info = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X_train),
            'n_features': X_train.shape[1],
            'hyperparameters': self.best_params if self.best_params else 'default',
            'cv_score': self.cv_results.get('best_score', None)
        }
        
        self.training_history.append(training_info)
        
        print(f"Model training completed.")
        
        return self.pipeline
    
    def evaluate_model(self, X_test, y_test, detailed=True):
        """
        Comprehensive model evaluation
        
        Parameters:
        -----------
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        detailed : bool, default=True
            Whether to compute detailed metrics
            
        Returns:
        --------
        dict : Comprehensive evaluation metrics
        """
        if self.pipeline is None:
            raise ValueError("Model must be trained before evaluation")
        
        print(f"\nEvaluating model...")
        print(f"  Test samples: {len(X_test)}")
        
        # Make predictions
        y_pred = self.pipeline.predict(X_test)
        
        # Get prediction probabilities for multi-class
        try:
            y_pred_proba = self.pipeline.predict_proba(X_test)
        except:
            y_pred_proba = None
        
        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        class_report = classification_report(
            y_test, y_pred, 
            target_names=[str(c) for c in self.class_names],
            output_dict=True,
            zero_division=0
        )
        
        # AUC score (for binary classification or one-vs-rest for multi-class)
        try:
            if len(np.unique(y_test)) == 2 and y_pred_proba is not None:
                auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
            elif y_pred_proba is not None:
                auc_score = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
            else:
                auc_score = None
        except:
            auc_score = None
        
        # Store metrics
        self.metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_score': auc_score,
            'confusion_matrix': cm,
            'classification_report': class_report
        }
        
        # Clinical metrics (false alarm rate, sensitivity, etc.)
        if detailed:
            clinical_metrics = self._calculate_clinical_metrics(y_test, y_pred, cm)
            self.metrics.update(clinical_metrics)
        
        # Print summary
        print(f"\nModel Performance:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall (Sensitivity): {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        if auc_score:
            print(f"  AUC Score: {auc_score:.4f}")
        
        return self.metrics
    
    def _calculate_clinical_metrics(self, y_true, y_pred, confusion_matrix):
        """Calculate clinical performance metrics"""
        
        # For seizure detection (assuming binary: 0=normal, 1=seizure)
        clinical_metrics = {}
        
        if len(np.unique(y_true)) == 2:
            tn, fp, fn, tp = confusion_matrix.ravel()
            
            # Clinical metrics
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            
            # False alarm rate (assuming 23.6 second segments as per manuscript)
            segment_duration_hours = 23.6 / 3600  # Convert to hours
            total_time_hours = len(y_true) * segment_duration_hours
            false_alarms_per_hour = fp / total_time_hours if total_time_hours > 0 else 0
            
            # Time to detection (simplified)
            time_to_detection = segment_duration_hours * 3600  # Convert back to seconds
            
            clinical_metrics.update({
                'sensitivity': sensitivity,
                'specificity': specificity,
                'positive_predictive_value': ppv,
                'negative_predictive_value': npv,
                'false_alarms_per_hour': false_alarms_per_hour,
                'time_to_detection_seconds': time_to_detection,
                'true_positives': int(tp),
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn)
            })
        
        return clinical_metrics
    
    def cross_validate_model(self, X, y, cv_folds=5):
        """
        Perform cross-validation evaluation
        
        Parameters:
        -----------
        X : array-like
            Feature matrix
        y : array-like
            Target labels
        cv_folds : int, default=5
            Number of cross-validation folds
            
        Returns:
        --------
        dict : Cross-validation results
        """
        if self.pipeline is None:
            self.create_pipeline()
        
        print(f"\nPerforming {cv_folds}-fold cross-validation...")
        
        # Setup cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        # Multiple scoring metrics
        scoring_metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        
        cv_results = {}
        for metric in scoring_metrics:
            scores = cross_val_score(self.pipeline, X, y, cv=cv, scoring=metric, n_jobs=-1)
            cv_results[metric] = {
                'scores': scores,
                'mean': np.mean(scores),
                'std': np.std(scores),
                'confidence_interval': (
                    np.mean(scores) - 1.96 * np.std(scores) / np.sqrt(cv_folds),
                    np.mean(scores) + 1.96 * np.std(scores) / np.sqrt(cv_folds)
                )
            }
            
            print(f"  {metric}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        
        self.cv_results.update(cv_results)
        
        return cv_results
    
    def save_model(self, filepath, include_config=True):
        """Save trained model and configuration"""
        
        model_data = {
            'pipeline': self.pipeline,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'best_params': self.best_params,
            'metrics': self.metrics,
            'feature_names': self.feature_names,
            'class_mapping': self.class_mapping,
            'training_history': self.training_history
        }
        
        if include_config:
            model_data['config'] = self.config
        
        # Save model
        joblib.dump(model_data, filepath)
        print(f"Model saved to: {filepath}")
        
        # Save configuration separately
        config_path = filepath.replace('.joblib', '_config.json').replace('.pkl', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"Configuration saved to: {config_path}")
    
    def load_model(self, filepath):
        """Load previously trained model"""
        
        model_data = joblib.load(filepath)
        
        self.pipeline = model_data.get('pipeline')
        self.scaler = model_data.get('scaler')
        self.label_encoder = model_data.get('label_encoder')
        self.best_params = model_data.get('best_params')
        self.metrics = model_data.get('metrics', {})
        self.feature_names = model_data.get('feature_names')
        self.class_mapping = model_data.get('class_mapping')
        self.training_history = model_data.get('training_history', [])
        
        if 'config' in model_data:
            self.config = model_data['config']
        
        print(f"Model loaded from: {filepath}")
    
    def predict_seizure(self, features, return_probabilities=False):
        """
        Predict seizure from extracted features
        
        Parameters:
        -----------
        features : array-like
            Extracted EEG features
        return_probabilities : bool, default=False
            Whether to return prediction probabilities
            
        Returns:
        --------
        dict : Prediction results
        """
        if self.pipeline is None:
            raise ValueError("Model must be trained or loaded before prediction")
        
        features = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = self.pipeline.predict(features)[0]
        
        result = {
            'predicted_class': prediction,
            'predicted_label': self.class_names[prediction] if hasattr(self, 'class_names') else prediction
        }
        
        # Add probabilities if requested
        if return_probabilities:
            try:
                probabilities = self.pipeline.predict_proba(features)[0]
                result['probabilities'] = dict(zip(self.class_names, probabilities))
                result['confidence'] = np.max(probabilities)
            except:
                result['probabilities'] = None
                result['confidence'] = None
        
        return result
    
    def generate_training_report(self):
        """Generate comprehensive training report"""
        
        report = {
            'model_info': {
                'algorithm': 'Support Vector Machine (RBF kernel)',
                'n_features': getattr(self, 'n_features', None),
                'n_classes': len(getattr(self, 'class_names', [])),
                'class_names': getattr(self, 'class_names', []).tolist() if hasattr(self, 'class_names') else [],
                'feature_names': getattr(self, 'feature_names', [])
            },
            'hyperparameters': self.best_params,
            'performance_metrics': self.metrics,
            'cross_validation_results': self.cv_results,
            'training_history': self.training_history,
            'configuration': self.config
        }
        
        return report

def main():
    """Demonstration of SVM training pipeline"""
    print("SVM Training Pipeline for Epilepsy Detection")
    print("=" * 50)
    
    # Initialize pipeline
    svm_pipeline = SVMTrainingPipeline(random_state=42)
    
    # Generate synthetic EEG features for demonstration
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    # Simulate features (energy, spectral power, entropy, etc.)
    X_normal = np.random.multivariate_normal(
        mean=np.ones(n_features), 
        cov=np.eye(n_features) * 0.5, 
        size=n_samples//2
    )
    
    X_seizure = np.random.multivariate_normal(
        mean=np.ones(n_features) * 2, 
        cov=np.eye(n_features) * 1.5, 
        size=n_samples//2
    )
    
    X = np.vstack([X_normal, X_seizure])
    y = np.hstack([np.zeros(n_samples//2), np.ones(n_samples//2)])
    
    # Feature names
    feature_names = [
        'mean_amplitude', 'std_amplitude', 'variance', 'skewness', 'kurtosis',
        'delta_power', 'theta_power', 'alpha_power', 'beta_power', 'gamma_power',
        'spectral_entropy', 'sample_entropy', 'energy', 'zero_crossings', 'peak_count',
        'line_length', 'hjorth_mobility', 'hjorth_complexity', 'fractal_dimension', 'hurst_exponent'
    ]
    
    print(f"Generated synthetic dataset:")
    print(f"  Samples: {len(X)} (Normal: {np.sum(y==0)}, Seizure: {np.sum(y==1)})")
    print(f"  Features: {X.shape[1]}")
    
    # Prepare data
    data = svm_pipeline.prepare_data(X, y, feature_names)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        data['X'], data['y'], test_size=0.2, random_state=42, stratify=data['y']
    )
    
    # Train model with hyperparameter optimization
    svm_pipeline.train_model(X_train, y_train, optimize_hyperparams=True)
    
    # Evaluate model
    metrics = svm_pipeline.evaluate_model(X_test, y_test, detailed=True)
    
    # Perform cross-validation
    cv_results = svm_pipeline.cross_validate_model(X_train, y_train, cv_folds=5)
    
    # Test prediction
    sample_features = X_test[0]
    prediction = svm_pipeline.predict_seizure(sample_features, return_probabilities=True)
    print(f"\nSample prediction:")
    print(f"  Features shape: {sample_features.shape}")
    print(f"  Predicted class: {prediction['predicted_label']}")
    print(f"  Confidence: {prediction.get('confidence', 'N/A')}")
    
    # Save model
    svm_pipeline.save_model('svm_epilepsy_model.joblib')
    
    # Generate training report
    report = svm_pipeline.generate_training_report()
    
    with open('svm_training_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\nTraining completed successfully!")
    print(f"Model accuracy: {metrics['accuracy']:.4f}")
    print(f"Clinical metrics:")
    if 'sensitivity' in metrics:
        print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        print(f"  False alarms/hour: {metrics['false_alarms_per_hour']:.2f}")

if __name__ == "__main__":
    main()