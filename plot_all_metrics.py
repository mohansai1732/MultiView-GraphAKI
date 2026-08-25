import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Load data
    csv_path = 'c:/GraphAKI/results/final_model_comparison.csv'
    df = pd.read_csv(csv_path)
    df.set_index('Model', inplace=True)

    # Plot Heatmap
    plt.figure(figsize=(14, 8), dpi=300)
    sns.heatmap(df, annot=True, cmap='YlGnBu', fmt='.3f', linewidths=0.5)
    plt.title('Performance Metrics Across All Models', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Metrics', fontsize=12, fontweight='bold')
    plt.ylabel('Models', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    out_path = 'c:/GraphAKI/results/plots/all_metrics_heatmap.png'
    plt.savefig(out_path, bbox_inches='tight', facecolor='white')
    print(f'Plot saved successfully to {out_path}')

if __name__ == "__main__":
    main()
