#!/usr/bin/env python3
"""
Fuzzy Inference Engine Implementation
Complete 27-rule fuzzy system for adaptive filter parameter tuning

This module implements the complete fuzzy inference system described
in the manuscript with all 27 rules and triangular membership functions.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import json
import matplotlib.pyplot as plt

class FuzzyInferenceEngine:
    """
    Complete fuzzy inference system for FEF parameter adaptation
    
    Implements the 27-rule fuzzy system with triangular membership
    functions for Energy, Entropy, and Variance inputs.
    """
    
    def __init__(self, rules_file=None):
        """
        Initialize fuzzy inference engine
        
        Parameters:
        -----------
        rules_file : str, optional
            Path to JSON file containing fuzzy rules
        """
        self.rules_file = rules_file
        self.fuzzy_system = None
        self.simulation = None
        
        # Load or create fuzzy rules
        if rules_file:
            self.rules_data = self._load_rules(rules_file)
        else:
            self.rules_data = self._create_default_rules()
        
        # Build fuzzy system
        self._build_fuzzy_system()
    
    def _load_rules(self, rules_file):
        """Load fuzzy rules from JSON file"""
        with open(rules_file, 'r') as f:
            return json.load(f)
    
    def _create_default_rules(self):
        """Create the complete 27-rule fuzzy system as per manuscript"""
        
        # All 27 rules systematically generated
        rules_data = {
            "metadata": {
                "total_rules": 27,
                "input_variables": ["Energy", "Entropy", "Variance"],
                "output_variables": ["Cutoff_Frequency_Action", "Filter_Order_Action"],
                "membership_type": "triangular",
                "defuzzification": "centroid"
            },
            "membership_functions": {
                "Energy": {
                    "Low": {"points": [0, 0, 5], "description": "Low energy signals"},
                    "Medium": {"points": [2, 5, 8], "description": "Medium energy signals"},
                    "High": {"points": [5, 10, 10], "description": "High energy signals"}
                },
                "Entropy": {
                    "Low": {"points": [0, 0, 5], "description": "Low entropy (regular patterns)"},
                    "Medium": {"points": [2.5, 5, 7.5], "description": "Medium entropy"},
                    "High": {"points": [6, 10, 10], "description": "High entropy (random patterns)"}
                },
                "Variance": {
                    "Low": {"points": [0, 0, 3], "description": "Low variance (stable signal)"},
                    "Medium": {"points": [1.5, 4, 6.5], "description": "Medium variance"},
                    "High": {"points": [4, 8, 10], "description": "High variance (noisy signal)"}
                }
            },
            "rules": [
                # Rule 1-9: Low Energy
                {"id": 1, "energy": "Low", "entropy": "Low", "variance": "Low", 
                 "cutoff_action": "Increase", "order_action": "Decrease", 
                 "confidence": 0.82, "clinical_relevance": "High"},
                {"id": 2, "energy": "Low", "entropy": "Low", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.95, "clinical_relevance": "Medium"},
                {"id": 3, "energy": "Low", "entropy": "Low", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.95, "clinical_relevance": "High"},
                {"id": 4, "energy": "Low", "entropy": "Medium", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.96, "clinical_relevance": "Medium"},
                {"id": 5, "energy": "Low", "entropy": "Medium", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.84, "clinical_relevance": "Medium"},
                {"id": 6, "energy": "Low", "entropy": "Medium", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.94, "clinical_relevance": "High"},
                {"id": 7, "energy": "Low", "entropy": "High", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.91, "clinical_relevance": "Medium"},
                {"id": 8, "energy": "Low", "entropy": "High", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.92, "clinical_relevance": "Medium"},
                {"id": 9, "energy": "Low", "entropy": "High", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.83, "clinical_relevance": "High"},
                
                # Rule 10-18: Medium Energy
                {"id": 10, "energy": "Medium", "entropy": "Low", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.97, "clinical_relevance": "Medium"},
                {"id": 11, "energy": "Medium", "entropy": "Low", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.90, "clinical_relevance": "Medium"},
                {"id": 12, "energy": "Medium", "entropy": "Low", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.82, "clinical_relevance": "High"},
                {"id": 13, "energy": "Medium", "entropy": "Medium", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.89, "clinical_relevance": "Medium"},
                {"id": 14, "energy": "Medium", "entropy": "Medium", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.99, "clinical_relevance": "Medium"},
                {"id": 15, "energy": "Medium", "entropy": "Medium", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.95, "clinical_relevance": "High"},
                {"id": 16, "energy": "Medium", "entropy": "High", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.83, "clinical_relevance": "Medium"},
                {"id": 17, "energy": "Medium", "entropy": "High", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.98, "clinical_relevance": "Medium"},
                {"id": 18, "energy": "Medium", "entropy": "High", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.93, "clinical_relevance": "High"},
                
                # Rule 19-27: High Energy
                {"id": 19, "energy": "High", "entropy": "Low", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Increase",
                 "confidence": 0.94, "clinical_relevance": "Medium"},
                {"id": 20, "energy": "High", "entropy": "Low", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.98, "clinical_relevance": "Medium"},
                {"id": 21, "energy": "High", "entropy": "Low", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.84, "clinical_relevance": "High"},
                {"id": 22, "energy": "High", "entropy": "Medium", "variance": "Low",
                 "cutoff_action": "Maintain", "order_action": "Increase",
                 "confidence": 0.84, "clinical_relevance": "Medium"},
                {"id": 23, "energy": "High", "entropy": "Medium", "variance": "Medium",
                 "cutoff_action": "Maintain", "order_action": "Maintain",
                 "confidence": 0.87, "clinical_relevance": "Medium"},
                {"id": 24, "energy": "High", "entropy": "Medium", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Maintain",
                 "confidence": 0.95, "clinical_relevance": "High"},
                {"id": 25, "energy": "High", "entropy": "High", "variance": "Low",
                 "cutoff_action": "Decrease", "order_action": "Increase",
                 "confidence": 0.85, "clinical_relevance": "High"},
                {"id": 26, "energy": "High", "entropy": "High", "variance": "Medium",
                 "cutoff_action": "Decrease", "order_action": "Increase",
                 "confidence": 0.94, "clinical_relevance": "High"},
                {"id": 27, "energy": "High", "entropy": "High", "variance": "High",
                 "cutoff_action": "Decrease", "order_action": "Increase",
                 "confidence": 0.99, "clinical_relevance": "High"}
            ]
        }
        
        return rules_data
    
    def _build_fuzzy_system(self):
        """Build the complete fuzzy inference system"""
        
        # Create input variables with specified universe of discourse
        energy = ctrl.Antecedent(np.arange(0, 11, 1), 'energy')
        entropy = ctrl.Antecedent(np.arange(0, 11, 1), 'entropy')
        variance = ctrl.Antecedent(np.arange(0, 11, 1), 'variance')
        
        # Create output variables
        cutoff_adj = ctrl.Consequent(np.arange(-5, 6, 1), 'cutoff_adjustment')
        order_adj = ctrl.Consequent(np.arange(-2, 3, 1), 'order_adjustment')
        
        # Define membership functions using exact specifications
        membership_funcs = self.rules_data['membership_functions']
        
        # Energy membership functions
        energy_mf = membership_funcs['Energy']
        energy['Low'] = fuzz.trimf(energy.universe, energy_mf['Low']['points'])
        energy['Medium'] = fuzz.trimf(energy.universe, energy_mf['Medium']['points'])
        energy['High'] = fuzz.trimf(energy.universe, energy_mf['High']['points'])
        
        # Entropy membership functions
        entropy_mf = membership_funcs['Entropy']
        entropy['Low'] = fuzz.trimf(entropy.universe, entropy_mf['Low']['points'])
        entropy['Medium'] = fuzz.trimf(entropy.universe, entropy_mf['Medium']['points'])
        entropy['High'] = fuzz.trimf(entropy.universe, entropy_mf['High']['points'])
        
        # Variance membership functions
        variance_mf = membership_funcs['Variance']
        variance['Low'] = fuzz.trimf(variance.universe, variance_mf['Low']['points'])
        variance['Medium'] = fuzz.trimf(variance.universe, variance_mf['Medium']['points'])
        variance['High'] = fuzz.trimf(variance.universe, variance_mf['High']['points'])
        
        # Output membership functions
        cutoff_adj['Decrease'] = fuzz.trimf(cutoff_adj.universe, [-5, -5, 0])
        cutoff_adj['Maintain'] = fuzz.trimf(cutoff_adj.universe, [-2, 0, 2])
        cutoff_adj['Increase'] = fuzz.trimf(cutoff_adj.universe, [0, 5, 5])
        
        order_adj['Decrease'] = fuzz.trimf(order_adj.universe, [-2, -2, 0])
        order_adj['Maintain'] = fuzz.trimf(order_adj.universe, [-1, 0, 1])
        order_adj['Increase'] = fuzz.trimf(order_adj.universe, [0, 2, 2])
        
        # Create all 27 fuzzy rules
        rules = []
        for rule_data in self.rules_data['rules']:
            rule = ctrl.Rule(
                energy[rule_data['energy']] & 
                entropy[rule_data['entropy']] & 
                variance[rule_data['variance']],
                (cutoff_adj[rule_data['cutoff_action']], 
                 order_adj[rule_data['order_action']])
            )
            rules.append(rule)
        
        # Create control system
        self.fuzzy_system = ctrl.ControlSystem(rules)
        self.simulation = ctrl.ControlSystemSimulation(self.fuzzy_system)
        
        # Store input/output variable references
        self.inputs = {'energy': energy, 'entropy': entropy, 'variance': variance}
        self.outputs = {'cutoff_adj': cutoff_adj, 'order_adj': order_adj}
    
    def infer(self, energy, entropy, variance):
        """
        Perform fuzzy inference
        
        Parameters:
        -----------
        energy : float (0-10)
            Energy level of the signal
        entropy : float (0-10)
            Entropy level of the signal
        variance : float (0-10)
            Variance level of the signal
            
        Returns:
        --------
        dict : Inference results with adjustments and rule activations
        """
        try:
            # Validate inputs
            energy = np.clip(energy, 0, 10)
            entropy = np.clip(entropy, 0, 10)
            variance = np.clip(variance, 0, 10)
            
            # Set input values
            self.simulation.input['energy'] = energy
            self.simulation.input['entropy'] = entropy
            self.simulation.input['variance'] = variance
            
            # Compute fuzzy inference
            self.simulation.compute()
            
            # Get output values
            cutoff_adjustment = self.simulation.output['cutoff_adjustment']
            order_adjustment = self.simulation.output['order_adjustment']
            
            # Find activated rules
            activated_rules = self._get_activated_rules(energy, entropy, variance)
            
            return {
                'cutoff_adjustment': float(cutoff_adjustment),
                'order_adjustment': float(order_adjustment),
                'activated_rules': activated_rules,
                'input_values': {
                    'energy': energy,
                    'entropy': entropy,
                    'variance': variance
                },
                'inference_successful': True
            }
            
        except Exception as e:
            print(f"Fuzzy inference error: {e}")
            return {
                'cutoff_adjustment': 0.0,
                'order_adjustment': 0.0,
                'activated_rules': [],
                'error': str(e),
                'inference_successful': False
            }
    
    def _get_activated_rules(self, energy, entropy, variance):
        """Find which rules are activated for given inputs"""
        activated_rules = []
        
        for rule_data in self.rules_data['rules']:
            # Calculate membership values for each input
            energy_membership = self._get_membership_value(
                energy, 'energy', rule_data['energy']
            )
            entropy_membership = self._get_membership_value(
                entropy, 'entropy', rule_data['entropy']
            )
            variance_membership = self._get_membership_value(
                variance, 'variance', rule_data['variance']
            )
            
            # Rule activation strength (minimum of all inputs)
            activation = min(energy_membership, entropy_membership, variance_membership)
            
            if activation > 0:
                activated_rules.append({
                    'rule_id': rule_data['id'],
                    'activation_strength': activation,
                    'conditions': {
                        'energy': rule_data['energy'],
                        'entropy': rule_data['entropy'], 
                        'variance': rule_data['variance']
                    },
                    'actions': {
                        'cutoff_action': rule_data['cutoff_action'],
                        'order_action': rule_data['order_action']
                    },
                    'confidence': rule_data['confidence'],
                    'clinical_relevance': rule_data['clinical_relevance']
                })
        
        # Sort by activation strength
        activated_rules.sort(key=lambda x: x['activation_strength'], reverse=True)
        
        return activated_rules
    
    def _get_membership_value(self, input_value, variable_name, linguistic_term):
        """Calculate membership value for given input and linguistic term"""
        
        # Get membership function points
        mf_points = self.rules_data['membership_functions'][variable_name.title()][linguistic_term]['points']
        
        # Calculate triangular membership
        a, b, c = mf_points
        
        if input_value <= a or input_value >= c:
            return 0.0
        elif input_value == b:
            return 1.0
        elif input_value < b:
            return (input_value - a) / (b - a)
        else:
            return (c - input_value) / (c - b)
    
    def visualize_membership_functions(self, save_path=None):
        """Create visualization of all membership functions"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Input variables
        variables = ['Energy', 'Entropy', 'Variance']
        for i, var_name in enumerate(variables):
            ax = axes[0, i]
            
            x = np.linspace(0, 10, 100)
            mf_data = self.rules_data['membership_functions'][var_name]
            
            for term, data in mf_data.items():
                points = data['points']
                y = np.zeros_like(x)
                
                # Calculate triangular membership function
                for j, x_val in enumerate(x):
                    if points[0] <= x_val <= points[2]:
                        if x_val <= points[1]:
                            y[j] = (x_val - points[0]) / (points[1] - points[0])
                        else:
                            y[j] = (points[2] - x_val) / (points[2] - points[1])
                
                ax.plot(x, y, linewidth=2, label=f'{term}')
            
            ax.set_xlabel(f'{var_name} Value')
            ax.set_ylabel('Membership')
            ax.set_title(f'{var_name} Membership Functions')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Output variables
        output_vars = [
            ('Cutoff Adjustment', [-5, 5], [('Decrease', [-5, -5, 0]), 
                                           ('Maintain', [-2, 0, 2]), 
                                           ('Increase', [0, 5, 5])]),
            ('Order Adjustment', [-2, 2], [('Decrease', [-2, -2, 0]),
                                          ('Maintain', [-1, 0, 1]),
                                          ('Increase', [0, 2, 2])])
        ]
        
        for i, (var_name, x_range, terms) in enumerate(output_vars):
            ax = axes[1, i]
            
            x = np.linspace(x_range[0], x_range[1], 100)
            
            for term_name, points in terms:
                y = np.zeros_like(x)
                
                for j, x_val in enumerate(x):
                    if points[0] <= x_val <= points[2]:
                        if x_val <= points[1]:
                            y[j] = (x_val - points[0]) / (points[1] - points[0])
                        else:
                            y[j] = (points[2] - x_val) / (points[2] - points[1])
                
                ax.plot(x, y, linewidth=2, label=term_name)
            
            ax.set_xlabel(f'{var_name} Value')
            ax.set_ylabel('Membership')
            ax.set_title(f'{var_name} Membership Functions')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplot
        fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Membership functions saved to: {save_path}")
        else:
            plt.show()
        
        return fig
    
    def save_rules_to_json(self, filename):
        """Save complete fuzzy rules to JSON file"""
        with open(filename, 'w') as f:
            json.dump(self.rules_data, f, indent=2)
        print(f"Fuzzy rules saved to: {filename}")
    
    def get_rule_statistics(self):
        """Get statistics about the fuzzy rule base"""
        
        rules = self.rules_data['rules']
        
        # Count actions
        cutoff_actions = {}
        order_actions = {}
        
        for rule in rules:
            cutoff_action = rule['cutoff_action']
            order_action = rule['order_action']
            
            cutoff_actions[cutoff_action] = cutoff_actions.get(cutoff_action, 0) + 1
            order_actions[order_action] = order_actions.get(order_action, 0) + 1
        
        # Confidence statistics
        confidences = [rule['confidence'] for rule in rules]
        
        # Clinical relevance distribution
        clinical_relevance = {}
        for rule in rules:
            relevance = rule['clinical_relevance']
            clinical_relevance[relevance] = clinical_relevance.get(relevance, 0) + 1
        
        return {
            'total_rules': len(rules),
            'cutoff_actions': cutoff_actions,
            'order_actions': order_actions,
            'confidence_stats': {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences)
            },
            'clinical_relevance_distribution': clinical_relevance
        }

def main():
    """Demonstration of fuzzy inference engine"""
    print("Fuzzy Inference Engine for FEF")
    print("=" * 40)
    
    # Initialize fuzzy engine
    fuzzy_engine = FuzzyInferenceEngine()
    
    # Test cases representing different signal conditions
    test_cases = [
        {'energy': 2.0, 'entropy': 3.0, 'variance': 1.0, 'description': 'Clean normal signal'},
        {'energy': 8.0, 'entropy': 7.0, 'variance': 6.0, 'description': 'Noisy high-energy signal'},
        {'energy': 5.0, 'entropy': 5.0, 'variance': 5.0, 'description': 'Medium characteristics'},
        {'energy': 9.0, 'entropy': 9.0, 'variance': 8.0, 'description': 'High noise/artifact'},
        {'energy': 1.0, 'entropy': 1.0, 'variance': 0.5, 'description': 'Very clean signal'}
    ]
    
    print("\nTesting fuzzy inference on different signal conditions:")
    print("-" * 60)
    
    for i, test_case in enumerate(test_cases, 1):
        result = fuzzy_engine.infer(
            test_case['energy'], 
            test_case['entropy'], 
            test_case['variance']
        )
        
        print(f"\nTest {i}: {test_case['description']}")
        print(f"  Inputs: Energy={test_case['energy']:.1f}, "
              f"Entropy={test_case['entropy']:.1f}, "
              f"Variance={test_case['variance']:.1f}")
        
        if result['inference_successful']:
            print(f"  Cutoff Adjustment: {result['cutoff_adjustment']:.2f}")
            print(f"  Order Adjustment: {result['order_adjustment']:.2f}")
            print(f"  Rules Activated: {len(result['activated_rules'])}")
            
            # Show top activated rule
            if result['activated_rules']:
                top_rule = result['activated_rules'][0]
                print(f"  Top Rule #{top_rule['rule_id']}: "
                      f"{top_rule['actions']['cutoff_action']} cutoff, "
                      f"{top_rule['actions']['order_action']} order "
                      f"(strength: {top_rule['activation_strength']:.3f})")
        else:
            print(f"  Error: {result['error']}")
    
    # Display rule statistics
    print("\n" + "="*60)
    print("Fuzzy Rule Base Statistics:")
    print("-" * 30)
    
    stats = fuzzy_engine.get_rule_statistics()
    print(f"Total rules: {stats['total_rules']}")
    print(f"Cutoff actions: {stats['cutoff_actions']}")
    print(f"Order actions: {stats['order_actions']}")
    print(f"Average confidence: {stats['confidence_stats']['mean']:.3f} ± "
          f"{stats['confidence_stats']['std']:.3f}")
    print(f"Clinical relevance: {stats['clinical_relevance_distribution']}")
    
    # Save complete rules to JSON
    fuzzy_engine.save_rules_to_json('fuzzy_rules_complete.json')
    
    print("\nFuzzy inference engine ready for integration with FEF.")

if __name__ == "__main__":
    main()