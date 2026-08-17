import matplotlib.pyplot as plt
import seaborn as sns

def save_market_comparison(price_df,path,title="Normalized Price Comparison"):
    ax=price_df.plot(figsize=(14,6))
    ax.set_title(title); ax.set_ylabel("Normalized price (100=start)")
    ax.grid(alpha=.2); plt.tight_layout(); plt.savefig(path,dpi=160); plt.close()

def save_correlation_heatmap(df,path,title="Correlation Heatmap"):
    plt.figure(figsize=(14,10))
    sns.heatmap(df.corr(),cmap="coolwarm",center=0)
    plt.title(title); plt.tight_layout(); plt.savefig(path,dpi=160); plt.close()
