import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Load data
    csv_path = 'c:/GraphAKI/results/final_model_comparison.csv'
    df = pd.read_csv(csv_path)
    
    # Filter for 'GraphAKI-MV (Ours)'
    ours_df = df[df['Model'] == 'GraphAKI-MV (Ours)'].copy()
    ours_df.set_index('Model', inplace=True)
    
    # We transpose to have metrics as rows
    metrics_s = ours_df.iloc[0]
    
    plt.figure(figsize=(10, 6), dpi=300)
    # create a barplot
    sns.barplot(x=metrics_s.index, y=metrics_s.values, palette='viridis')
    
    # Add values on top of bars
    for i, v in enumerate(metrics_s.values):
        plt.text(i, v + 0.02, f"{v:.3f}", ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.title('Performance Metrics: GraphAKI-MV (Ours)', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Metrics', fontsize=12, fontweight='bold')
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    
    # Add grid
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    out_path = 'c:/GraphAKI/results/plots/ours_metrics_bar.png'
    plt.savefig(out_path, bbox_inches='tight', facecolor='white')
    print(f'Plot saved successfully to {out_path}')

if __name__ == "__main__":
    main()
