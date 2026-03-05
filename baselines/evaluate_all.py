"""
Evaluate all baseline models and generate a comparison table.
Reads results from baselines/results/*.npz files.
"""
import os
import sys
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import compute_metrics, print_metrics


def main():
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    
    models = {
        'Ridge': 'ridge_results.npz',
        'WGRMF': 'wgrmf_results.npz',
        'Simple MLP': 'mlp_results.npz',
        'GraphDRP': 'graphdrp_results.npz',
        'DeepTTA': 'deeptta_results.npz',
    }
    
    print("=" * 80)
    print("  Baseline Comparison Results")
    print("  All models trained on identical GDSC1 dataset with same train/test split")
    print("=" * 80)
    
    all_metrics = {}
    
    for name, fname in models.items():
        fpath = os.path.join(results_dir, fname)
        if os.path.exists(fpath):
            data = np.load(fpath, allow_pickle=True)
            y_true = data['y_true']
            y_pred = data['y_pred']
            metrics = compute_metrics(y_true, y_pred)
            print_metrics(name, metrics)
            all_metrics[name] = metrics
        else:
            print(f"\n  [SKIP] {name}: results not found at {fpath}")
    
    # Print comparison table
    if all_metrics:
        print("\n" + "=" * 80)
        print("  COMPARISON TABLE (for paper)")
        print("=" * 80)
        print(f"  {'Method':<15} {'MSE':>8} {'R²':>8} {'Pearson r':>10} {'RMSE':>8}")
        print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
        
        for name, m in sorted(all_metrics.items(), key=lambda x: x[1]['R2'], reverse=True):
            print(f"  {name:<15} {m['MSE']:>8.4f} {m['R2']:>8.4f} {m['Pearson_r']:>10.4f} {m['RMSE']:>8.4f}")
        
        print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
        
        # Save as JSON for easy access
        summary = {name: {k: float(v) for k, v in m.items()} for name, m in all_metrics.items()}
        summary_path = os.path.join(results_dir, 'comparison_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\n  Summary saved to {summary_path}")


if __name__ == '__main__':
    main()
