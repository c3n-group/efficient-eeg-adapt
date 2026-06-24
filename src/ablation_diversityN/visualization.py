import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.manifold import TSNE
import umap

def generate_visualizations(features, labels, output_dir, file_prefix, title_suffix=""):
    """
    Generate t-SNE and UMAP plots for the given features.
    
    Args:
        features (np.array): (N, D) array of features.
        labels (np.array): (N,) array of labels.
        output_dir (str): Directory to save plots.
        file_prefix (str): Prefix for filenames.
        title_suffix (str): Suffix for plot titles.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Ensure features/labels are numpy arrays
    if not isinstance(features, np.ndarray):
        features = np.array(features)
    if not isinstance(labels, np.ndarray):
        labels = np.array(labels)
        
    unique_labels = np.unique(labels)
    num_classes = len(unique_labels)
    
    # Use accurate palette
    if num_classes <= 10:
        palette = sns.color_palette("tab10", num_classes)
    else:
        palette = sns.color_palette("hsv", num_classes)
    
    # 1. t-SNE
    print(f"Generating t-SNE for {file_prefix}...")
    try:
        # Perplexity limitation: must be < N_samples
        n_samples = features.shape[0]
        perplexity = min(30, max(5, n_samples // 10)) # Heuristic adjustment for small datasets
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        X_embedded = tsne.fit_transform(features)
        
        plt.figure(figsize=(12, 10))
        sns.scatterplot(x=X_embedded[:,0], y=X_embedded[:,1], hue=labels, palette=palette, legend='full', s=20, alpha=0.7)
        plt.title(f"t-SNE {title_suffix}")
        
        # Move legend outside if too many classes
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f"{file_prefix}_tsne.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved t-SNE to {save_path}")
    except Exception as e:
        print(f"t-SNE generation failed: {e}")
        import traceback
        traceback.print_exc()
    return save_path

    # # 2. UMAP
    # print(f"Generating UMAP for {file_prefix}...")
    # try:
    #     reducer = umap.UMAP(random_state=42)
    #     embedding = reducer.fit_transform(features)
        
    #     plt.figure(figsize=(12, 10))
    #     sns.scatterplot(x=embedding[:,0], y=embedding[:,1], hue=labels, palette=palette, legend='full', s=20, alpha=0.7)
    #     plt.title(f"UMAP {title_suffix}")
        
    #     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    #     plt.tight_layout()
        
    #     save_path = os.path.join(output_dir, f"{file_prefix}_umap.png")
    #     plt.savefig(save_path, dpi=300)
    #     plt.close()
    #     print(f"Saved UMAP to {save_path}")
    # except Exception as e:
    #     print(f"UMAP generation failed: {e}")
    #     import traceback
    #     traceback.print_exc()
