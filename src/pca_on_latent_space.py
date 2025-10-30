import torch
import matplotlib.pyplot as plt
import numpy as np
import wandb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline


from shift_3D_image import get_latent_representations_last_layer as  get_latent_representations
from shift_3D_image import get_latent_representations as get_latent_representations_allLayer

#---------------------------------------------------------------------------------
# Function
# Stampa la PCA delle rapp.lat. 
#---------------------------------------------------------------------------------

@torch.no_grad()
def fitPCA(model, train_loader, opts):
    mri_ls_train, ages_train, _ = get_latent_representations(model, train_loader, opts)

    pca_model = make_pipeline(StandardScaler(), PCA(n_components=2))

    pca_model.fit(mri_ls_train)

    return pca_model

@torch.no_grad()
def plot_latent_space(wandb, model, train_loader, test_loader, ad_loader, opts,label="Latent PCA space"):
    # 1. Calcolo rappresentazioni
    mri_ls_train, ages_train, _ = get_latent_representations(model, train_loader, opts)
    mri_ls_test, ages_test, _ = get_latent_representations(model, test_loader, opts)
    mri_ls_ad, ages_ad, _ = get_latent_representations(model, ad_loader, opts)

    # 2. Inizializza grafico
    fig, ax = plt.subplots(figsize=(10, 10))

    # 3. PCA combinata
    _, model = plot_latent_pca_from_features(mri_ls_train, ages_train, label="Healthy - train", color_map="Blues")
    ax, _ = plot_latent_pca_from_features(mri_ls_test, ages_test, label="Healthy", color_map="Greens", ax=ax, model=model)
    ax, _ = plot_latent_pca_from_features(mri_ls_ad, ages_ad, label="AD", color_map="Reds", ax=ax, model=model) 

    # 4. Colorbar + log wandb
    
    sm = plt.cm.ScalarMappable(
        cmap="Greens",
        norm=plt.Normalize(
            vmin=np.min(np.concatenate([ages_test, ages_ad])),
            vmax=np.max(np.concatenate([ages_test, ages_ad]))
        )
    )
    fig.colorbar(sm, ax=ax, label="Age")


    if wandb: wandb.log({label: wandb.Image(fig)})
    return fig, model

#---------------------------------------------------------------------------------
# Function
# Stampa la PCA delle rapp.lat. utilizzando tutti i layer
#---------------------------------------------------------------------------------
@torch.no_grad()
def fitPCA_full(model, loader, opts):
    print("1 - prendo latent space")
    mri_ls_all, age_labels_all, _ = get_latent_representations_allLayer(model, loader, opts)
    print("2 - creo pca")
    pca_model = PCA(n_components=2)
    print("3 - fitto pca")
    pca_model.fit(mri_ls_all)
    print("4 - finito")
    return pca_model

@torch.no_grad()
def plot_latent_space_full(wandb, model, train_loader, test_loader, ad_loader, opts, label="Latent PCA space from all l"):
    # 1. Calcolo rappresentazioni
    mri_ls_train, ages_train, _ = get_latent_representations_allLayer(model, train_loader, opts)
    mri_ls_test, ages_test, _ = get_latent_representations_allLayer(model, test_loader, opts)
    mri_ls_ad, ages_ad, _ = get_latent_representations_allLayer(model, ad_loader, opts)

    # 2. Inizializza grafico
    fig, ax = plt.subplots(figsize=(10, 10))

    # 3. PCA combinata
    _, model = plot_latent_pca_from_features(mri_ls_train, ages_train, label="Healthy - train", color_map="Blues")
    ax, _ = plot_latent_pca_from_features(mri_ls_test, ages_test, label="Healthy", color_map="Greens", ax=ax, model=model)
    ax, _ = plot_latent_pca_from_features(mri_ls_ad, ages_ad, label="AD", color_map="Reds", ax=ax, model=model) 

    # 4. Colorbar + log wandb
    
    sm = plt.cm.ScalarMappable(
        cmap="Greens",
        norm=plt.Normalize(
            vmin=np.min(np.concatenate([ages_test, ages_ad])),
            vmax=np.max(np.concatenate([ages_test, ages_ad]))
        )
    )
    fig.colorbar(sm, ax=ax, label="Age")

    if wandb: wandb.log({label: wandb.Image(fig)})
    return fig, model

#---------------------------------------------------------------------------------
# Function
# Plot PCA
#---------------------------------------------------------------------------------
@torch.no_grad()
def plot_latent_pca_from_features(mri_ls, mri_age_label,label="Test", color_map="Greens",alpha=0.7, ax=None, model=None):
    """
    Plotta la PCA 2D di mri_ls colorata per età, su un asse opzionale.
    
    Args:
        mri_ls (Tensor or np.array): [N, D] latent features
        mri_age_label (Tensor or np.array): [N] età
        label (str): Etichetta (es: Test, AD)
        color_map (str): Colormap
        alpha (float): Opacità punti
        ax (matplotlib.axes): assi su cui disegnare (facoltativo)
        pca_model (sklearn.PCA): se fornito, usa questo modello
    Returns:
        ax: oggetto matplotlib aggiornato
        pca_model: il PCA fit (o quello passato in input)
    """
    if isinstance(mri_ls, torch.Tensor):
        mri_ls = mri_ls.cpu().numpy()
    if isinstance(mri_age_label, torch.Tensor):
        mri_age_label = mri_age_label.cpu().numpy()

    if model is None:
        model = PCA(n_components=2)

        z = model.fit_transform(mri_ls)
    else:
        z = model.transform(mri_ls) if hasattr(model, "transform") else model.fit_transform(mri_ls)


    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))

    scatter = ax.scatter(
        z[:, 0], z[:, 1],
        c=mri_age_label,
        cmap=color_map,
        alpha=alpha,
        label=label
    )
    ax.set_title("latent space")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()

    return ax, model