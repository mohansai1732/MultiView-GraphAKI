import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Ensure utf-8 encoding for stdout
sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path("C:/GraphAKI")
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def create_comparison_plot():
    # Read the final model comparison data
    df = pd.read_csv(RESULTS_DIR / "final_model_comparison.csv")
    
    # We will plot AUROC and Sensitivity
    df_melted = pd.melt(df, id_vars=['Model'], value_vars=['AUROC', 'Sensitivity'], 
                        var_name='Metric', value_name='Score')
    
    # Set up the plot style
    plt.style.use('dark_background')
    sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#121212", "figure.facecolor": "#121212", "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white"})
    
    plt.figure(figsize=(12, 7))
    
    # Create the grouped bar chart
    ax = sns.barplot(
        data=df_melted, 
        x='Score', 
        y='Model', 
        hue='Metric',
        palette=["#3b82f6", "#10b981"] # Blue for AUROC, Emerald for Sensitivity
    )
    
    plt.title('GraphAKI-MV vs Baselines (AUROC & Sensitivity)', fontsize=16, pad=20, color='white', fontweight='bold')
    plt.xlabel('Score', fontsize=12, labelpad=10)
    plt.ylabel('')
    
    # Customize legend
    plt.legend(title='Metric', facecolor='#1e1e1e', edgecolor='white', labelcolor='white')
    
    # Add values on the bars
    for p in ax.patches:
        width = p.get_width()
        if width > 0.01: # Only label if width is significant
            ax.text(width + 0.01,
                    p.get_y() + p.get_height() / 2,
                    f'{width:.3f}',
                    ha='left', va='center', color='white', fontsize=10)
    
    # Save the plot
    output_path = PLOTS_DIR / 'metric_comparison_bars.png'
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#121212')
    print(f"Saved comparison plot to {output_path}")

if __name__ == "__main__":
    create_comparison_plot()
