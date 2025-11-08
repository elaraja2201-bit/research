#!/usr/bin/env python3
"""
Evaluation Metrics for Epilepsy Detection System
Comprehensive implementation of all performance metrics used in the manuscript

This module implements all evaluation metrics including clinical performance
measures, statistical significance tests, and confidence intervals.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, matthews_corrcoef
)
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class EvaluationMetrics:
    """
    Comprehensive evaluation metrics for epilepsy detection system
    
    Implements all metrics used in the manuscript including clinical measures,
    statistical significance tests, and confidence intervals.
    """
    
    def __init__(self, class_names=None, segment_duration=23.6):
        """
        Initialize evaluation metrics calculator
        
        Parameters:
        -----------
        class_names : list, optional
            Names of classes (e.g., ['Normal', 'Pre-ictal', 'Ictal', 'Post-ictal'])
        segment_duration : float, default=23.6
            Duration of each EEG segment in seconds (from Kaggle dataset)
        """
        self.class_names = class_names or ['Class_0', 'Class_1', 'Class_2', 'Class_3']
        self.segment_duration = segment_duration  # seconds
        self.results_cache = {}
    
    def calculate_basic_metrics(self, y_true, y_pred):
        """
        Calculate basic classification metrics
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
            
        Returns:
        --------
        dict : Basic performance metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Matthews Correlation Coefficient
        metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm
        
        # Per-class metrics
        per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics['per_class_metrics'] = {}
        for i, class_name in enumerate(self.class_names[:len(per_class_precision)]):
            metrics['per_class_metrics'][class_name] = {
                'precision': per_class_precision[i],
                'recall': per_class_recall[i],
                'f1_score': per_class_f1[i]
            }
        
        return metrics
    
    def calculate_clinical_metrics(self, y_true, y_pred, seizure_class=1):
        """
        Calculate clinical performance metrics for seizure detection
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        seizure_class : int, default=1
            Class label representing seizure (ictal) state
            
        Returns:
        --------
        dict : Clinical performance metrics
        """
        clinical_metrics = {}
        
        # Convert to binary problem (seizure vs non-seizure)
        y_true_binary = (np.array(y_true) == seizure_class).astype(int)
        y_pred_binary = (np.array(y_pred) == seizure_class).astype(int)
        
        # Confusion matrix for binary classification
        tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
        
        # Clinical metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # Positive Predictive Value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0  # Negative Predictive Value
        
        # False alarm rate per hour
        segment_duration_hours = self.segment_duration / 3600  # Convert to hours
        total_time_hours = len(y_true) * segment_duration_hours
        false_alarms_per_hour = fp / total_time_hours if total_time_hours > 0 else 0.0
        
        # Time to detection (average)
        time_to_detection = self.segment_duration  # Simplified: one segment duration
        
        # Diagnostic odds ratio
        diagnostic_odds_ratio = (tp * tn) / (fp * fn) if (fp * fn) > 0 else np.inf
        
        # Youden's J statistic
        youdens_j = sensitivity + specificity - 1
        
        clinical_metrics.update({
            'sensitivity': sensitivity,
            'specificity': specificity,
            'positive_predictive_value': ppv,
            'negative_predictive_value': npv,
            'false_alarms_per_hour': false_alarms_per_hour,
            'time_to_detection_seconds': time_to_detection,
            'diagnostic_odds_ratio': diagnostic_odds_ratio,
            'youdens_j_statistic': youdens_j,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'total_seizure_segments': int(tp + fn),
            'total_normal_segments': int(tn + fp)
        })
        
        return clinical_metrics
    
    def calculate_roc_metrics(self, y_true, y_pred_proba, seizure_class=1):
        """
        Calculate ROC curve metrics and AUC
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Prediction probabilities
        seizure_class : int, default=1
            Class representing seizure state
            
        Returns:
        --------
        dict : ROC metrics including AUC and curve points
        """
        roc_metrics = {}
        
        # Handle binary vs multi-class
        if len(np.unique(y_true)) == 2:
            # Binary classification
            y_true_binary = (np.array(y_true) == seizure_class).astype(int)
            
            if y_pred_proba.ndim == 2:
                y_scores = y_pred_proba[:, 1]  # Probability of positive class
            else:
                y_scores = y_pred_proba
            
            fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
            roc_auc = auc(fpr, tpr)
            
            roc_metrics.update({
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds,
                'auc': roc_auc
            })
            
        else:
            # Multi-class: calculate one-vs-rest AUC
            from sklearn.metrics import roc_auc_score
            try:
                roc_auc_ovr = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
                roc_metrics['auc_multiclass'] = roc_auc_ovr
            except:
                roc_metrics['auc_multiclass'] = None
        
        return roc_metrics
    
    def calculate_precision_recall_metrics(self, y_true, y_pred_proba, seizure_class=1):
        """
        Calculate Precision-Recall curve metrics
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Prediction probabilities
        seizure_class : int, default=1
            Class representing seizure state
            
        Returns:
        --------
        dict : Precision-Recall metrics
        """
        pr_metrics = {}
        
        # Convert to binary problem
        y_true_binary = (np.array(y_true) == seizure_class).astype(int)
        
        if y_pred_proba.ndim == 2:
            y_scores = y_pred_proba[:, 1]  # Probability of positive class
        else:
            y_scores = y_pred_proba
        
        # Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(y_true_binary, y_scores)
        
        # Average precision (Area Under PR Curve)
        avg_precision = average_precision_score(y_true_binary, y_scores)
        
        pr_metrics.update({
            'precision_curve': precision,
            'recall_curve': recall,
            'pr_thresholds': thresholds,
            'average_precision': avg_precision,
            'auprc': avg_precision  # Alias for clarity
        })
        
        return pr_metrics
    
    def calculate_confidence_intervals(self, y_true, y_pred, metric='accuracy', 
                                    confidence_level=0.95, n_bootstrap=1000):
        """
        Calculate confidence intervals using bootstrap sampling
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        metric : str, default='accuracy'
            Metric to calculate CI for
        confidence_level : float, default=0.95
            Confidence level (e.g., 0.95 for 95% CI)
        n_bootstrap : int, default=1000
            Number of bootstrap samples
            
        Returns:
        --------
        dict : Confidence interval results
        """
        np.random.seed(42)  # For reproducibility
        
        # Define metric functions
        metric_functions = {
            'accuracy': lambda yt, yp: accuracy_score(yt, yp),
            'precision': lambda yt, yp: precision_score(yt, yp, average='weighted', zero_division=0),
            'recall': lambda yt, yp: recall_score(yt, yp, average='weighted', zero_division=0),
            'f1': lambda yt, yp: f1_score(yt, yp, average='weighted', zero_division=0),
            'sensitivity': lambda yt, yp: self._calculate_sensitivity_bootstrap(yt, yp),
            'specificity': lambda yt, yp: self._calculate_specificity_bootstrap(yt, yp)
        }
        
        if metric not in metric_functions:
            raise ValueError(f"Metric '{metric}' not supported. Available: {list(metric_functions.keys())}")
        
        metric_func = metric_functions[metric]
        
        # Bootstrap sampling
        bootstrap_scores = []
        n_samples = len(y_true)
        
        for i in range(n_bootstrap):
            # Resample with replacement
            indices = resample(range(n_samples), n_samples=n_samples, random_state=i)
            y_true_boot = [y_true[idx] for idx in indices]
            y_pred_boot = [y_pred[idx] for idx in indices]
            
            try:
                score = metric_func(y_true_boot, y_pred_boot)
                bootstrap_scores.append(score)
            except:
                continue  # Skip if calculation fails
        
        bootstrap_scores = np.array(bootstrap_scores)
        
        # Calculate confidence interval
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        ci_lower = np.percentile(bootstrap_scores, lower_percentile)
        ci_upper = np.percentile(bootstrap_scores, upper_percentile)
        
        # Original metric value
        original_score = metric_func(y_true, y_pred)
        
        return {
            'metric': metric,
            'value': original_score,
            'confidence_level': confidence_level,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'bootstrap_scores': bootstrap_scores,
            'bootstrap_mean': np.mean(bootstrap_scores),
            'bootstrap_std': np.std(bootstrap_scores)
        }
    
    def _calculate_sensitivity_bootstrap(self, y_true, y_pred, seizure_class=1):
        """Helper function for sensitivity calculation in bootstrap"""
        y_true_binary = (np.array(y_true) == seizure_class).astype(int)
        y_pred_binary = (np.array(y_pred) == seizure_class).astype(int)
        
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    def _calculate_specificity_bootstrap(self, y_true, y_pred, seizure_class=1):
        """Helper function for specificity calculation in bootstrap"""
        y_true_binary = (np.array(y_true) == seizure_class).astype(int)
        y_pred_binary = (np.array(y_pred) == seizure_class).astype(int)
        
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    def statistical_significance_test(self, y_true, y_pred1, y_pred2, 
                                    test_type='mcnemar', alpha=0.05):
        """
        Test statistical significance between two models
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred1 : array-like
            Predictions from first model
        y_pred2 : array-like
            Predictions from second model
        test_type : str, default='mcnemar'
            Statistical test to use ('mcnemar', 'paired_t', 'wilcoxon')
        alpha : float, default=0.05
            Significance level
            
        Returns:
        --------
        dict : Statistical test results
        """
        results = {}
        
        if test_type == 'mcnemar':
            # McNemar's test for paired predictions
            from statsmodels.stats.contingency_tables import mcnemar
            
            # Create contingency table
            correct1 = (np.array(y_pred1) == np.array(y_true))
            correct2 = (np.array(y_pred2) == np.array(y_true))
            
            # 2x2 table: [both_correct, model1_correct_model2_wrong, 
            #              model1_wrong_model2_correct, both_wrong]
            both_correct = np.sum(correct1 & correct2)
            model1_only = np.sum(correct1 & ~correct2)
            model2_only = np.sum(~correct1 & correct2)
            both_wrong = np.sum(~correct1 & ~correct2)
            
            contingency_table = np.array([[both_correct, model1_only],
                                        [model2_only, both_wrong]])
            
            # McNemar test
            result = mcnemar(contingency_table, exact=True)
            
            results.update({
                'test_type': 'mcnemar',
                'statistic': result.statistic,
                'p_value': result.pvalue,
                'significant': result.pvalue < alpha,
                'contingency_table': contingency_table
            })
            
        elif test_type == 'paired_t':
            # Paired t-test on accuracy differences per sample
            acc1 = (np.array(y_pred1) == np.array(y_true)).astype(float)
            acc2 = (np.array(y_pred2) == np.array(y_true)).astype(float)
            
            statistic, p_value = stats.ttest_rel(acc1, acc2)
            
            results.update({
                'test_type': 'paired_t',
                'statistic': statistic,
                'p_value': p_value,
                'significant': p_value < alpha,
                'mean_difference': np.mean(acc1 - acc2)
            })
            
        elif test_type == 'wilcoxon':
            # Wilcoxon signed-rank test (non-parametric)
            acc1 = (np.array(y_pred1) == np.array(y_true)).astype(float)
            acc2 = (np.array(y_pred2) == np.array(y_true)).astype(float)
            
            statistic, p_value = stats.wilcoxon(acc1, acc2)
            
            results.update({
                'test_type': 'wilcoxon',
                'statistic': statistic,
                'p_value': p_value,
                'significant': p_value < alpha
            })
        
        return results
    
    def calculate_effect_size(self, y_true, y_pred1, y_pred2, effect_type='cohens_d'):
        """
        Calculate effect size between two models
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred1 : array-like
            Predictions from first model (baseline)
        y_pred2 : array-like
            Predictions from second model (new)
        effect_type : str, default='cohens_d'
            Type of effect size ('cohens_d', 'cliffs_delta')
            
        Returns:
        --------
        dict : Effect size results
        """
        # Convert to accuracies per sample
        acc1 = (np.array(y_pred1) == np.array(y_true)).astype(float)
        acc2 = (np.array(y_pred2) == np.array(y_true)).astype(float)
        
        if effect_type == 'cohens_d':
            # Cohen's d
            mean_diff = np.mean(acc2) - np.mean(acc1)
            pooled_std = np.sqrt((np.var(acc1) + np.var(acc2)) / 2)
            cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
            
            # Interpret effect size
            if abs(cohens_d) < 0.2:
                interpretation = 'negligible'
            elif abs(cohens_d) < 0.5:
                interpretation = 'small'
            elif abs(cohens_d) < 0.8:
                interpretation = 'medium'
            else:
                interpretation = 'large'
            
            return {
                'effect_type': 'cohens_d',
                'value': cohens_d,
                'interpretation': interpretation,
                'mean_difference': mean_diff,
                'pooled_std': pooled_std
            }
            
        elif effect_type == 'cliffs_delta':
            # Cliff's Delta (non-parametric effect size)
            n1, n2 = len(acc1), len(acc2)
            
            # Count pairs where acc2 > acc1, acc2 < acc1, acc2 = acc1
            greater = 0
            lesser = 0
            
            for a1 in acc1:
                for a2 in acc2:
                    if a2 > a1:
                        greater += 1
                    elif a2 < a1:
                        lesser += 1
            
            cliffs_delta = (greater - lesser) / (n1 * n2)
            
            # Interpret effect size
            if abs(cliffs_delta) < 0.147:
                interpretation = 'negligible'
            elif abs(cliffs_delta) < 0.33:
                interpretation = 'small'
            elif abs(cliffs_delta) < 0.474:
                interpretation = 'medium'
            else:
                interpretation = 'large'
            
            return {
                'effect_type': 'cliffs_delta',
                'value': cliffs_delta,
                'interpretation': interpretation,
                'greater_pairs': greater,
                'lesser_pairs': lesser
            }
    
    def comprehensive_evaluation(self, y_true, y_pred, y_pred_proba=None, 
                               model_name="Model", include_ci=True):
        """
        Perform comprehensive evaluation with all metrics
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_pred_proba : array-like, optional
            Prediction probabilities
        model_name : str, default="Model"
            Name of the model being evaluated
        include_ci : bool, default=True
            Whether to calculate confidence intervals
            
        Returns:
        --------
        dict : Comprehensive evaluation results
        """
        evaluation_results = {
            'model_name': model_name,
            'evaluation_timestamp': datetime.now().isoformat(),
            'sample_counts': {
                'total_samples': len(y_true),
                'class_distribution': dict(zip(*np.unique(y_true, return_counts=True)))
            }
        }
        
        # Basic metrics
        print(f"Calculating basic metrics for {model_name}...")
        evaluation_results['basic_metrics'] = self.calculate_basic_metrics(y_true, y_pred)
        
        # Clinical metrics
        print("Calculating clinical metrics...")
        evaluation_results['clinical_metrics'] = self.calculate_clinical_metrics(y_true, y_pred)
        
        # ROC metrics if probabilities available
        if y_pred_proba is not None:
            print("Calculating ROC metrics...")
            evaluation_results['roc_metrics'] = self.calculate_roc_metrics(y_true, y_pred_proba)
            
            print("Calculating Precision-Recall metrics...")
            evaluation_results['pr_metrics'] = self.calculate_precision_recall_metrics(y_true, y_pred_proba)
        
        # Confidence intervals for key metrics
        if include_ci:
            print("Calculating confidence intervals...")
            key_metrics = ['accuracy', 'precision', 'recall', 'f1', 'sensitivity', 'specificity']
            evaluation_results['confidence_intervals'] = {}
            
            for metric in key_metrics:
                try:
                    ci_result = self.calculate_confidence_intervals(y_true, y_pred, metric)
                    evaluation_results['confidence_intervals'][metric] = ci_result
                except Exception as e:
                    print(f"Warning: Could not calculate CI for {metric}: {e}")
        
        return evaluation_results
    
    def generate_evaluation_report(self, evaluation_results, save_path=None):
        """
        Generate a formatted evaluation report
        
        Parameters:
        -----------
        evaluation_results : dict
            Results from comprehensive_evaluation
        save_path : str, optional
            Path to save the report
            
        Returns:
        --------
        str : Formatted report text
        """
        report_lines = []
        
        # Header
        report_lines.append("EPILEPSY DETECTION SYSTEM - EVALUATION REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"Model: {evaluation_results['model_name']}")
        report_lines.append(f"Evaluation Date: {evaluation_results['evaluation_timestamp']}")
        report_lines.append(f"Total Samples: {evaluation_results['sample_counts']['total_samples']}")
        report_lines.append("")
        
        # Basic Performance Metrics
        basic = evaluation_results['basic_metrics']
        report_lines.append("BASIC PERFORMANCE METRICS")
        report_lines.append("-" * 30)
        report_lines.append(f"Accuracy:           {basic['accuracy']:.4f}")
        report_lines.append(f"Precision (macro):  {basic['precision_macro']:.4f}")
        report_lines.append(f"Recall (macro):     {basic['recall_macro']:.4f}")
        report_lines.append(f"F1-Score (macro):   {basic['f1_macro']:.4f}")
        report_lines.append(f"Matthews Corr Coef: {basic['matthews_corrcoef']:.4f}")
        report_lines.append("")
        
        # Clinical Performance Metrics
        clinical = evaluation_results['clinical_metrics']
        report_lines.append("CLINICAL PERFORMANCE METRICS")
        report_lines.append("-" * 35)
        report_lines.append(f"Sensitivity:          {clinical['sensitivity']:.4f}")
        report_lines.append(f"Specificity:          {clinical['specificity']:.4f}")
        report_lines.append(f"Positive Pred Value:  {clinical['positive_predictive_value']:.4f}")
        report_lines.append(f"Negative Pred Value:  {clinical['negative_predictive_value']:.4f}")
        report_lines.append(f"False Alarms/Hour:    {clinical['false_alarms_per_hour']:.2f}")
        report_lines.append(f"Time to Detection:    {clinical['time_to_detection_seconds']:.1f} seconds")
        report_lines.append(f"Diagnostic Odds Ratio: {clinical['diagnostic_odds_ratio']:.2f}")
        report_lines.append("")
        
        # ROC/PR Metrics if available
        if 'roc_metrics' in evaluation_results:
            roc = evaluation_results['roc_metrics']
            pr = evaluation_results.get('pr_metrics', {})
            report_lines.append("ROC AND PRECISION-RECALL METRICS")
            report_lines.append("-" * 40)
            if 'auc' in roc:
                report_lines.append(f"ROC AUC:              {roc['auc']:.4f}")
            if 'average_precision' in pr:
                report_lines.append(f"Average Precision:    {pr['average_precision']:.4f}")
            report_lines.append("")
        
        # Confidence Intervals if available
        if 'confidence_intervals' in evaluation_results:
            ci_data = evaluation_results['confidence_intervals']
            report_lines.append("95% CONFIDENCE INTERVALS")
            report_lines.append("-" * 30)
            for metric, ci_info in ci_data.items():
                if 'ci_lower' in ci_info and 'ci_upper' in ci_info:
                    report_lines.append(f"{metric.capitalize():15}: [{ci_info['ci_lower']:.4f}, {ci_info['ci_upper']:.4f}]")
            report_lines.append("")
        
        # Per-Class Performance
        if 'per_class_metrics' in basic:
            report_lines.append("PER-CLASS PERFORMANCE")
            report_lines.append("-" * 25)
            for class_name, metrics in basic['per_class_metrics'].items():
                report_lines.append(f"{class_name}:")
                report_lines.append(f"  Precision: {metrics['precision']:.4f}")
                report_lines.append(f"  Recall:    {metrics['recall']:.4f}")
                report_lines.append(f"  F1-Score:  {metrics['f1_score']:.4f}")
        
        report_text = "\n".join(report_lines)
        
        # Save if path provided
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Evaluation report saved to: {save_path}")
        
        return report_text

def main():
    """Demonstration of evaluation metrics"""
    print("Evaluation Metrics for Epilepsy Detection")
    print("=" * 50)
    
    # Initialize metrics calculator
    class_names = ['Normal', 'Pre-ictal', 'Ictal', 'Post-ictal']
    evaluator = EvaluationMetrics(class_names=class_names)
    
    # Generate synthetic evaluation data
    np.random.seed(42)
    n_samples = 1000
    
    # Simulate true labels (4-class problem)
    y_true = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.4, 0.2, 0.2, 0.2])
    
    # Simulate predictions with some accuracy
    y_pred = y_true.copy()
    
    # Add some prediction errors
    error_indices = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
    for idx in error_indices:
        # Change to a different random class
        possible_classes = [c for c in [0, 1, 2, 3] if c != y_true[idx]]
        y_pred[idx] = np.random.choice(possible_classes)
    
    # Simulate prediction probabilities
    y_pred_proba = np.random.dirichlet([2, 1, 1, 1], size=n_samples)
    
    # Make probabilities consistent with predictions
    for i in range(n_samples):
        # Set highest probability for predicted class
        max_prob = np.max(y_pred_proba[i])
        y_pred_proba[i] = y_pred_proba[i] * 0.7  # Reduce all
        y_pred_proba[i, y_pred[i]] = max_prob  # Set predicted class prob high
        y_pred_proba[i] = y_pred_proba[i] / np.sum(y_pred_proba[i])  # Normalize
    
    print(f"Generated evaluation data:")
    print(f"  Samples: {n_samples}")
    print(f"  True class distribution: {dict(zip(*np.unique(y_true, return_counts=True)))}")
    print(f"  Pred class distribution: {dict(zip(*np.unique(y_pred, return_counts=True)))}")
    print(f"  Overall accuracy: {accuracy_score(y_true, y_pred):.4f}")
    
    # Comprehensive evaluation
    results = evaluator.comprehensive_evaluation(
        y_true, y_pred, y_pred_proba, 
        model_name="FEF-SVM Model", 
        include_ci=True
    )
    
    # Generate and display report
    report = evaluator.generate_evaluation_report(results, save_path='evaluation_report.txt')
    print("\n" + report)
    
    # Test statistical significance (compare with baseline)
    print("\nTesting statistical significance...")
    
    # Create a baseline model with lower performance
    y_pred_baseline = y_pred.copy()
    additional_errors = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
    for idx in additional_errors:
        possible_classes = [c for c in [0, 1, 2, 3] if c != y_true[idx]]
        y_pred_baseline[idx] = np.random.choice(possible_classes)
    
    sig_test = evaluator.statistical_significance_test(y_true, y_pred_baseline, y_pred)
    print(f"McNemar test p-value: {sig_test['p_value']:.6f}")
    print(f"Significant improvement: {sig_test['significant']}")
    
    # Effect size
    effect_size = evaluator.calculate_effect_size(y_true, y_pred_baseline, y_pred)
    print(f"Cohen's d: {effect_size['value']:.4f} ({effect_size['interpretation']} effect)")
    
    print(f"\nEvaluation metrics calculation completed successfully!")

if __name__ == "__main__":
    main()