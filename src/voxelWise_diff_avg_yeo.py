
import torch
import matplotlib.pyplot as plt
from PIL import Image
from PIL import ImageFilter
import numpy as np
import wandb
import os

from image_comparison import compute_mean_diff_volumes_longitudinal

@torch.no_grad()
def transparent_red_alpha_heatmap_from_mean_volume_all(
    mean_vol,                 # torch.Tensor 3D [D,H,W] (o [X,Y,Z])
    axis=-1,                  # asse delle slice (di solito Z/assiale)
    p_hi_percentile=99.5,     # normalizzazione robusta (taglia outlier)
    gamma=1.0,                # curva per intensità (w <- w**gamma), <1 enfatizza errori piccoli
    alpha_max=1.0,            # limite superiore alpha (0..1)
    blur_sigma=1.5,           # sfocatura (GaussianBlur) sull'alpha; 0/None = off
    min_pink=0.75,            # quanto “chiaro” è il rosso per errori piccoli (0..1)
    save_dir=None,            # opzionale: salva tutti i PNG
    filename_prefix="heat"
):
    """
    Per *tutte* le slice lungo 'axis':
      - calcola w = intensità normalizzata in [0,1] (percentile p_hi)
      - colore: rosso chiaro (w piccolo) → rosso scuro (w grande)
      - alpha: ~ w (modulabile con gamma e alpha_max)
    Ritorna: lista di PIL.Image RGBA (una per slice), e lista indici slice.
    """
    assert mean_vol.ndim == 3, "mean_vol deve essere 3D"
    D = mean_vol.shape[axis]

    def take_slice(vol, idx):
        sl = [slice(None)]*3
        sl[axis] = idx
        return vol[tuple(sl)].float()  # 2D

    imgs, idxs = [], []

    for idx in range(D):
        m2 = take_slice(mean_vol, idx)  # [H,W]
        vals = m2.flatten()
        if vals.numel() == 0:
            continue

        # 1) intensità normalizzata robusta: w ∈ [0,1]
        p_hi = torch.quantile(vals, p_hi_percentile/100.0).clamp(min=1e-8)
        w = (m2 / p_hi).clamp(0, 1)     # errore piccolo→0, grande→1
        if gamma != 1.0:
            w = w**gamma

        # 2) colore: rosso chiaro → scuro (come richiesto)
        #    per schiarire quando w è piccolo, mescoliamo con il bianco nei canali G/B
        #    w=0 ⇒ pink (chiaro); w=1 ⇒ rosso scuro
        gb = (255.0 * min_pink * (1.0 - w)).cpu().numpy().astype(np.uint8)
        rr = (255.0 * (1.0 - 0.6*w)).cpu().numpy().astype(np.uint8)

        H, W = m2.shape
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[..., 0] = rr           # R
        rgba[..., 1] = gb           # G
        rgba[..., 2] = gb           # B

        # 3) alpha progressiva
        a = (255.0 * np.clip(w.cpu().numpy() * alpha_max, 0.0, 1.0)).astype(np.uint8)
        a_img = Image.fromarray(a, mode="L")
        if blur_sigma and blur_sigma > 0:
            a_img = a_img.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))
        rgba[..., 3] = np.array(a_img, dtype=np.uint8)

        img = Image.fromarray(rgba, mode="RGBA")
        if save_dir:
            img.save(f"{save_dir}/{filename_prefix}_axis{axis}_idx{idx}.png")
        imgs.append(img)
        idxs.append(idx)

    return imgs, idxs

@torch.no_grad()
def print_avg_diff_t0_t1_t1gen(
    wandb, model, opts,loader,
    # filtri dataset (opzionali)
    age=None, delta_age=None, gap=None, delta_gap=None,
    # asse/slice da loggare
    axis=-1, slices_to_log=1,   # None=tutte; 1=centrale; 3=centrale±1; 5=centrale±1±2; ecc.
    # stile heatmap
    p_hi_percentile=99.5, gamma=1.0, alpha_max=1.0, blur_sigma=1.5, min_pink=0.75,
    # logging
    tag="mean_alpha_heat", save_dir=None
):
    """
    Crea heatmap RGBA (trasparenti) per le 3 differenze medie e logga su W&B
    come immagini separate. Colore: rosso chiaro→scuro, Alpha: proporzionale all'errore.
    """
    # 1) volumi medi 3D
    mean01, mean0gen, mean1gen = compute_mean_diff_volumes_longitudinal(
        loader, model, opts,
        brain_mask=None,
        age=age, delta_age=delta_age, gap=gap, delta_gap=delta_gap
    )

    # 2) genera heatmap RGBA per tutte le slice di ciascun volume
    imgsA, idxsA = transparent_red_alpha_heatmap_from_mean_volume_all(
        mean01, axis=axis, p_hi_percentile=p_hi_percentile,
        gamma=gamma, alpha_max=alpha_max, blur_sigma=blur_sigma, min_pink=min_pink,
        filename_prefix="heat_t0_vs_t1"
    )
    imgsB, idxsB = transparent_red_alpha_heatmap_from_mean_volume_all(
        mean0gen, axis=axis, p_hi_percentile=p_hi_percentile,
        gamma=gamma, alpha_max=alpha_max, blur_sigma=blur_sigma, min_pink=min_pink,
        filename_prefix="heat_t0_vs_t1gen"
    )
    imgsC, idxsC = transparent_red_alpha_heatmap_from_mean_volume_all(
        mean1gen, axis=axis, p_hi_percentile=p_hi_percentile,
        gamma=gamma, alpha_max=alpha_max, blur_sigma=blur_sigma, min_pink=min_pink,
        filename_prefix="heat_t1_vs_t1gen"
    )

    # 3) quali slice loggare
    def select_positions(N, k):
        if k is None:
            return list(range(N))
        if k <= 1:
            return [N//2]
        m = (k-1)//2
        c = N//2
        picks = sorted(set([c] + [c+i for i in range(1,m+1)] + [c-i for i in range(1,m+1)]))
        return [i for i in picks if 0 <= i < N]

    selA = select_positions(len(imgsA), slices_to_log)
    selB = select_positions(len(imgsB), slices_to_log)
    selC = select_positions(len(imgsC), slices_to_log)

    # 4) log su W&B (immagini separate, caption chiara)
    for i in selA:
        wandb.log({f"{tag}/t0_vs_t1/idx_{idxsA[i]}": wandb.Image(imgsA[i], caption=f"t0 vs t1 — slice {idxsA[i]}")})
    for i in selB:
        wandb.log({f"{tag}/t0_vs_t1gen/idx_{idxsB[i]}": wandb.Image(imgsB[i], caption=f"t0 vs t1_gen — slice {idxsB[i]}")})
    for i in selC:
        wandb.log({f"{tag}/t1_vs_t1gen/idx_{idxsC[i]}": wandb.Image(imgsC[i], caption=f"t1 vs t1_gen — slice {idxsC[i]}")})
    
    return mean01, mean0gen, mean1gen

#-------------------------------------------------------
#------------------------ Yeo-7 ------------------------
#-------------------------------------------------------

from nilearn import datasets
from nilearn.image import resample_to_img
from skimage.measure import find_contours
import nibabel as nib
from matplotlib.colors import ListedColormap
from matplotlib import colors as mcolors, patches as mpatches
import numpy as np

YEO7_LABELS = {
    1: "Visual",
    2: "Somatomotor",
    3: "Dorsal Attention",
    4: "Ventral Attention (Salience)",
    5: "Limbic",
    6: "Frontoparietal (Control)",
    7: "Default Mode",
}

YEO7_COLORS = {
    1:"#1f77b4", # blu-turchese
    2:"#2ca02c", # medio scuro di verde
    3:"#ff7f0e", # dark saturated orange
    4:"#17becf", # Iris Blue 
    5:"#e377c2", # Persian Pink
    6:"#bcbd22", # Olive Green
    7:"#9467bd"  # Medium Purple
}

YEO7_COLOR_LIST = [
    (0,0,0,0.0),      # 0 background
    "#1f77b4", # blu-turchese
    "#2ca02c", # medio scuro di verde
    "#ff7f0e", # dark saturated orange
    "#17becf", # Iris Blue 
    "#e377c2", # Persian Pink
    "#bcbd22", # Olive Green
    "#9467bd"  # Medium Purple
]

# ------------------------ FUNZIONE PRINCIPALE  ------------------------
@torch.no_grad()
def yeo7_error_overlay_pipeline(
    wandb,
    err_vol_3d: np.ndarray,         # [D,H,W] errore per voxel (float)
    atlas_path: str,                # path locale Yeo-7 .nii.gz
    ref_affine=None,                # opzionale (se None -> identità)
    axis=0,                         # 0: sagittale | 1: coronale | 2: assiale
    slice_idx=None,                 # se None -> centrale
    title="Error_Yeo-7"
):
    """
    1) carica Yeo-7
    2) resample sull'immagine (shape/affine di err_vol_3d)
    3) crea la coppia (errore, etichetta)
    4) stampa con colori per 1..7
    """
    # 1
    yeo_img_raw = load_yeo7_local(atlas_path)
    yeo_img = ensure_label_3d_from_yeo(yeo_img_raw)  # <--- ARGMAX qui

    if ref_affine is None: ref_affine = get_mni152_affine(resolution=2)

    # 2
    labels_rs, ref_img = resample_labels_to_volume(yeo_img, err_vol_3d, ref_affine=ref_affine)

    # print("label_rs - shape della nostra immagine",np.asarray(labels_rs).shape)
    # print("label_rs - lunghezza immagine", len(labels_rs))
    # print("label_rs - valore 1 1 1", np.asarray(labels_rs)[1,1,1])
    # wandb.log({"yeo7/immagine label_rs": wandb.Image(labels_rs[:,len(labels_rs)//2,:])})

    # 3
    pair = fuse_error_and_labels(err_vol_3d, labels_rs)
    cov = (pair["label"] > 0).sum() / pair["label"].size
    print(f"Voxel coperti da Yeo-7: {cov:.2%}")         # tipicamente ~10–20%
    print("Etichette presenti:", np.unique(pair["label"]))


    err = np.asarray(pair["error"])
    lab = np.asarray(pair["label"])         # 0..7 nel *tuo* space

    # (a) copertura cortex (quanti voxel hanno label > 0)
    cov = (lab > 0).sum() / lab.size
    print(f"Copertura Yeo-7: {cov:.2%}  (tipico 10–25%)")

    # (b) voxel size in mm (dalla tua affine)
    vx = np.sqrt((ref_affine[:3, :3] ** 2).sum(axis=0))
    print("Voxel size (mm):", vx)           # se ~2–3 mm, aspettati 1–2 voxel di spessore

    # (c) allineamento basilare
    print("Shapes:", err.shape, lab.shape)

    # 4
    plot_pixelwise_zone_overlay(pair, axis=2, slice_idx=None, base_mode="white", wandb=wandb,tag=f"{title}_zone_overlay")

    # pair = {"error": mean_err_3d, "label": yeo7_labels_resampled}
    # affine = affine del volume (stesso di error/atlas)

    out = plot_pixelwise_zone_overlay_3d(
        pair, ref_affine,
        bg_img=None,  # o una T1 media nello stesso space
        title="07/t1vst1gen_Error_Yeo-7 zone overlay 3D"
    )
    wandb.log({"07/error_view_html 1": wandb.Html(out["view"]._repr_html_())})

    # all white bg
    out = view_yeo7_alpha_overlay_white_html(
        pair, ref_affine,
        normalize="per_label",      # oppure "global"
        alpha_min=0.15, alpha_max=0.90,
        title="07/t1vst1gen_Error_Yeo-7",
        wandb=wandb, tag="07/error_view_html 6"
    )

    rows = compute_zone_stats(pair)
    for r in rows:
        print(f"{r['lab']} {r['name']}: mean={r['mean']:.4f} (n={r['count']})")

    log_zone_stats_table(wandb, pair, tag=f"{title}_table")

    plot_surface_error_abs(pair, ref_affine,
        title="T1 vs T1-generated — surface absolute error",
        hemi_mesh="fsaverage5",
        normalize_percentile=99.5,
        radius=3.0,
        wandb=wandb, tag="07/surface_abs_error"
    )

    return pair

def get_mni152_affine(resolution=2):
    """
    Ritorna l'affine standard della template MNI152.
    resolution può essere 1 o 2 mm.
    """
    mni = datasets.load_mni152_template(resolution=resolution)
    return mni.affine

# ------------------------ [STEP 1] ------------------------
# ------------------------ carica Yeo-7 (locale) 
def load_yeo7_local(atlas_path: str):
    """
    Carica l'atlas Yeo-7 da un file NIfTI locale (etichette intere 0..7).
    Ritorna (yeo_img: Nifti1Image).
    """
    if not os.path.isfile(atlas_path):
        raise FileNotFoundError(f"Yeo-7 atlas not found at: {atlas_path}")
    yeo_img = nib.load(atlas_path)
    return yeo_img

def ensure_label_3d_from_yeo(yeo_img: nib.Nifti1Image) -> nib.Nifti1Image:
    """
    Rende l'atlas Yeo un 3D di etichette intere.
    - 3D: ritorna com'è.
    - 4D con last>1: argmax sulle mappe probabilistiche → etichette 1..K.
    - 4D con last==1: squeeze dell'ultima dim → 3D.
    """
    data = yeo_img.get_fdata()
    if data.ndim == 3:
        # già 3D (label o probabilità binarie)
        lab = data.astype(np.int32)
        # se non è intero, prova a convertirlo a int (warning soft)
        if not np.allclose(lab, data):
            lab = np.rint(data).astype(np.int32)
        return nib.Nifti1Image(lab, yeo_img.affine, yeo_img.header)

    if data.ndim == 4:
        if data.shape[-1] == 1:
            # singleton → squeeze
            lab = np.squeeze(data, axis=-1)
            lab = lab.astype(np.int32) if np.issubdtype(lab.dtype, np.integer) else np.rint(lab).astype(np.int32)
            return nib.Nifti1Image(lab, yeo_img.affine, yeo_img.header)
        else:
            # probabilistico → argmax + 1 (etichette 1..K)
            lab = np.argmax(data, axis=-1).astype(np.int32) + 1
            return nib.Nifti1Image(lab, yeo_img.affine, yeo_img.header)

    raise ValueError(f"Unexpected atlas shape: {data.shape}")

# ------------------------ [STEP 2] ------------------------
# ------------------------ reshape/risampling sull'immagine di riferimento 

def resample_labels_to_volume(yeo_img: nib.Nifti1Image, ref_vol: np.ndarray, ref_affine=None):
    """
    Porta le etichette dell'atlas sulla griglia del volume di riferimento.
    ref_vol: np.ndarray [D,H,W] (o [H,W,D], vedi sotto)
    ref_affine: affine 4x4 del ref (se None -> identità).
    Ritorna (labels_rs: np.ndarray[int] [D,H,W], ref_img: Nifti1Image).
    """
    # normalizza a [D,H,W]
    vol = np.asarray(ref_vol)
    if vol.ndim != 3:
        raise ValueError(f"ref_vol must be 3D, got {vol.shape}")
    D, H, W = vol.shape  # useremo questo ordine: [D,H,W]

    # crea un NIfTI "ref" (solo per definire shape/affine del target)
    if ref_affine is None:
        ref_affine = np.eye(4, dtype=np.float32)
    ref_img = nib.Nifti1Image(vol.astype(np.float32), ref_affine)

    # resample Yeo-7 -> griglia del ref (nearest = preserva etichette)
    yeo_rs = resample_to_img(
        yeo_img, ref_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True
    )
    lab = yeo_rs.get_fdata()
    if lab.ndim == 4 and lab.shape[-1] == 1:
        lab = lab[..., 0]
    lab = lab.astype(np.int16)

    # sicurezza shape
    if tuple(lab.shape) != (D, H, W):
        raise RuntimeError(f"Resampled labels shape {lab.shape} != ref {vol.shape}")
    return lab, ref_img

# ------------------------ [STEP 3] ------------------------
# ------------------------ costruisci la "coppia per voxel" 
def fuse_error_and_labels(err_vol: np.ndarray, labels_vol: np.ndarray):
    """
    Crea una rappresentazione accoppiata (errore, etichetta) per voxel.
    Ritorna un dict con:
      - 'error': float32 [D,H,W]
      - 'label': int16   [D,H,W] (0..7, con 0=non-corteccia)
    """
    err = np.asarray(err_vol).astype(np.float32)
    lab = np.asarray(labels_vol).astype(np.int16)
    if err.shape != lab.shape:
        raise ValueError(f"Mismatch shapes: err {err.shape} vs lab {lab.shape}")
    return {"error": err, "label": lab}

# ------------------------ [STEP 4] ------------------------

# error per zone
def compute_zone_stats(pair, labels=(1,2,3,4,5,6,7)):
    """Media/std dell’errore per ciascuna rete."""
    err = np.asarray(pair["error"], dtype=np.float32)
    lab = np.asarray(pair["label"], dtype=np.int16)
    rows = []
    for k in labels:
        m = (lab == k)
        if not m.any():
            rows.append({"lab": k, "name": YEO7_LABELS.get(k, f"L{k}"),
                         "count": 0, "mean": 0.0, "std": 0.0})
            continue
        v = err[m]
        rows.append({"lab": k, "name": YEO7_LABELS.get(k, f"L{k}"),
                     "count": int(m.sum()), "mean": float(v.mean()), "std": float(v.std())})
    return rows

def log_zone_stats_table(wandb, pair, tag="yeo7/zone_stats"):
    """
    Calcola min/mean/max dell'errore per ciascuna rete Yeo-7
    e logga una tabella su W&B.
    """
    err = np.asarray(pair["error"], dtype=np.float32)
    lab = np.asarray(pair["label"], dtype=np.int16)

    table = wandb.Table(columns=["Label", "Zone", "Mean Error", "Min Error", "Max Error", "Count"])

    for k in range(1, 8):  # reti 1..7
        mask = (lab == k)
        if not mask.any():
            table.add_data(k, YEO7_LABELS.get(k, f"L{k}"), 0.0, 0.0, 0.0, 0)
            continue

        vals = err[mask]
        mean_v = float(vals.mean())
        min_v = float(vals.min())
        max_v = float(vals.max())
        count = int(mask.sum())

        table.add_data(k, YEO7_LABELS.get(k, f"L{k}"), mean_v, min_v, max_v, count)

    wandb.log({tag: table})
    return table


def plot_pixelwise_zone_overlay(pair, axis=2, slice_idx=None,
                                vmax_percentile=99.5, alpha_max=0.9, alpha_min=0.15,
                                base_mode="white", title="Zone-colored error overlay",
                                wandb=None, tag="yeo7/zone_overlay"):
    """
    Colora ogni pixel con il colore della sua rete Yeo-7; l'alpha è proporzionale all'errore.
    """
    err = np.asarray(pair["error"], dtype=np.float32)
    lab = np.asarray(pair["label"], dtype=np.int16)
    D,H,W = err.shape
    if slice_idx is None:
        slice_idx = (D,H,W)[axis] // 2

    sl_err = _take_slice3d(err, axis, slice_idx)
    sl_lab = _take_slice3d(lab, axis, slice_idx).astype(int)
    sl_lab = np.clip(sl_lab, 0, 7)

    # normalizzazione robusta errori → [0,1]
    flat = sl_err[np.isfinite(sl_err)]
    vmax = np.percentile(flat, vmax_percentile) if flat.size else 1.0
    vmax = max(float(vmax), 1e-8)
    w = np.clip(sl_err / vmax, 0, 1)

    # base
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    if base_mode == "white":
        ax.imshow(np.ones_like(w), cmap="gray", vmin=0, vmax=1)
    elif base_mode == "gray":
        ax.imshow(w, cmap="gray", vmin=0, vmax=1)
    else:  # "none": nessuna base
        pass

    # overlay RGBA per etichette 1..7 con alpha in base a w
    Hs, Ws = w.shape
    overlay = np.zeros((Hs, Ws, 4), dtype=np.float32)
    for k in range(1, 8):
        mask = (sl_lab == k)
        if not np.any(mask): 
            continue
        r,g,b,a = mcolors.to_rgba(YEO7_COLOR_LIST[k])
        overlay[mask, 0] = r
        overlay[mask, 1] = g
        overlay[mask, 2] = b
        # alpha: più errore ⇒ più opaco (con alpha minimo per visibilità)
        a_pix = np.clip(w[mask] * alpha_max, alpha_min, 1.0)
        overlay[mask, 3] = a_pix

    ax.imshow(overlay)
    ax.set_title(f"{title} — axis {axis}, slice {slice_idx}")
    ax.axis("off")

    # legenda
    handles = [mpatches.Patch(facecolor=YEO7_COLOR_LIST[i] if i>0 else (0,0,0,0),
                              edgecolor=YEO7_COLOR_LIST[i] if i>0 else (0,0,0,0),
                              label=YEO7_LABELS.get(i, f"L{i}"))
               for i in range(1,8)]
    ax.legend(handles=handles, bbox_to_anchor=(1.04,1), loc="upper left", frameon=False, title="Yeo-7")
    plt.tight_layout()

    if wandb is not None:
        # log sicuro
        try:
            fig.canvas.draw()
            wandb.log({tag: wandb.Image(fig)})
        finally:
            plt.close(fig)
    return fig, ax

def _take_slice3d(vol, axis, idx):
    if axis == 0: return vol[idx, :, :]
    if axis == 1: return vol[:, idx, :]
    if axis == 2: return vol[:, :, idx]
    raise ValueError("axis must be 0|1|2")

def plot_pixelwise_zone_overlay_3d(
    pair,                       # {"error": (D,H,W) float, "label": (D,H,W) int 0..7}
    affine,                     # affine della tua MRI/errore
    bg_img=None,                # opz: np.ndarray 3D o Nifti come sfondo (T1/T2 media)
    vmax_percentile=99.5,       # normalizzazione heatmap errore
    thr_percentile=98.0,        # soglia per mostrare le zone colorate
    alpha=0.6,                  # trasparenza overlay Yeo
    title="Yeo-7 zone overlay — 3D",
    save_png=None,              # es. "yeo7_overlay_ortho.png"
    save_html=None,             # es. "yeo7_error_interactive.html" (view_img)
    df_yeo=None,                # opz: DataFrame con la tua tabella per salvare il CSV
    save_csv=None               # es. "yeo7_table.csv"
):
    """
    Produce:
      - statico: ortho-view con heatmap errore + overlay Yeo colorato (PNG opz.)
      - interattivo: viewer 3D dell'errore (HTML opz.)
      - tabella CSV opzionale
    """
    import numpy as np, nibabel as nib
    from nilearn import plotting as nplt
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, to_rgba

    err = np.asarray(pair["error"], dtype=np.float32)
    lab = np.asarray(pair["label"], dtype=np.int16)

    # Niimg
    err_img = nib.Nifti1Image(np.nan_to_num(err, nan=0.0), affine)
    if isinstance(bg_img, np.ndarray):
        bg_img = nib.Nifti1Image(bg_img.astype(np.float32), affine)

    # scale robusta
    valid = err[np.isfinite(err)]
    vmax = float(np.percentile(valid, vmax_percentile)) if valid.size else 1.0
    thr  = float(np.percentile(valid[valid>0], thr_percentile)) if (valid > 0).any() else 0.0

    # 1) viewer interattivo dell'errore (solo heatmap)
    view = nplt.view_img(
        err_img, bg_img=bg_img, threshold=None, vmax=vmax,
        cmap="hot", colorbar=True, black_bg=False, title=title
    )
    if save_html:
        view.save_as_html(save_html)

    # 2) statico ortho + overlay Yeo sopra soglia
    display = nplt.plot_stat_map(
        err_img, bg_img=bg_img, display_mode="ortho",
        threshold=thr, vmax=vmax, cmap="hot", colorbar=True, title=title
    )

    # overlay per ogni rete con cmap trasparente->colore
    for k in range(1, 8):
        mask = ((lab == k) & (err >= thr)).astype(np.uint8)
        if mask.any():
            roi_img = nib.Nifti1Image(mask, affine)
            rgba = to_rgba(YEO7_COLOR_LIST[k], alpha=alpha)
            cmap = ListedColormap([(0, 0, 0, 0), rgba])  # 0 trasparente, 1 colorato
            display.add_overlay(roi_img, cmap=cmap, threshold=0.5)

    if save_png:
        display.savefig(save_png, dpi=220)

    if hasattr(display, "close"):
        display.close()
    else:
        import matplotlib.pyplot as plt
        try:
            plt.close(display.figure)
        except Exception:
            plt.close('all')

    # 3) tabella CSV (se la passi)
    if df_yeo is not None and save_csv:
        df_yeo.to_csv(save_csv, index=False)

    return {"display": display, "view": view, "vmax": vmax, "thr": thr}

# ------------------------ Prova 3 ------------------------
from nilearn import plotting as nplt
import numpy as np, nibabel as nib
from matplotlib.colors import ListedColormap, to_rgb

def view_yeo7_alpha_overlay_white_html(
    pair,             # {"error": (X,Y,Z) float, "label": (X,Y,Z) int in {0..7}}
    affine,           # affine del volume (stesso di error/label)
    vmax_percentile=99.5,   # max robusto per la normalizzazione (come nel tuo plot)
    normalize="per_label",  # "per_label" (consigliato) | "global"
    alpha_min=0.15,         # alpha minimo per voxel con errore basso
    alpha_max=0.90,         # alpha massimo per errore alto
    title="07/t1vst1gen_Error_Yeo-7",
    wandb=None, tag="07/error_view_html"
):
    """
    HTML interattivo stile 'plot_pixelwise_zone_overlay' ma 3D:
      - 7 colori fissi (Yeo-7)
      - alpha ∝ errore normalizzato (per rete o globale)
      - sfondo bianco (anche fuori cervello)
    """
    err = np.asarray(pair["error"], np.float32)
    lab = np.asarray(pair["label"], np.int16)

    # ---------- 1) Normalizzazione dell'errore in [0,1] ----------
    #    Se 'per_label': ogni rete ha la sua scala → tutte risultano visibili
    nerr = np.zeros_like(err, np.float32)
    if normalize == "per_label":
        for k in range(1, 8):
            m = (lab == k) & np.isfinite(err)
            if m.any():
                vmax_k = float(np.percentile(err[m], vmax_percentile))
                vmax_k = max(vmax_k, 1e-8)
                nerr[m] = np.clip(err[m] / vmax_k, 0, 1)
    else:
        m = np.isfinite(err)
        vmax = float(np.percentile(err[m], vmax_percentile)) if m.any() else 1.0
        vmax = max(vmax, 1e-8)
        nerr[m] = np.clip(err[m] / vmax, 0, 1)

    # ---------- 2) “Encode” dell’overlay per usarlo in un’unica immagine ----------
    #  Trucchetto: costruiamo un volume 'packed' in cui l’intensità è l’alpha desiderata
    #  e il "colore" lo dà la cmap (una cmap per rete con RGB fisso e alpha che cresce).
    #  Fuori rete mettiamo 0 → verrà nascosto con threshold e sotto si vedrà il bianco.
    packed = np.zeros_like(err, np.float32)
    for k in range(1, 8):
        mk = (lab == k)
        # rimappiamo nerr [0..1] in [a_min..a_max] così l’alpha non scende mai a 0
        packed[mk] = alpha_min + (alpha_max - alpha_min) * nerr[mk]

    # ---------- 3) Colormap “a segmenti”: 7 blocchi, uno per rete ----------
    #  Ogni blocco ha **colore fisso** (RGB di YEO7_COLOR_LIST[k]) e alpha = 1.
    #  L'intensità del voxel non cambia il colore: serve solo per decidere
    #  se il voxel passa la soglia (vedi threshold più sotto).
    #  NB: il "vero" alpha lo otteniamo passando 'opacity=1' e sfruttando
    #      la trasparenza sui valori sotto threshold (=0 → trasparente).
    ramps = []
    for k in range(1, 8):
        rgb = np.array(to_rgb(YEO7_COLOR_LIST[k]))
        rgba = np.hstack([np.tile(rgb, (256, 1)), np.ones((256, 1))])  # alpha=1 fisso
        ramps.append(rgba)
    cmap = ListedColormap(np.vstack(ramps), name="yeo7_alpha_like")
    # Colore "under/bad": bianco → sfondo bianco ovunque non disegniamo nulla
    cmap.set_under((1, 1, 1, 1))
    cmap.set_bad((1, 1, 1, 1))

    # ---------- 4) Packing per segmenti ----------
    #  Spostiamo ogni rete nel suo segmento [k-1, k) sommando (k-1).
    #  Così una sola cmap “sa” qual è il colore giusto.
    seg = np.zeros_like(err, np.float32)
    for k in range(1, 8):
        mk = (lab == k)
        seg[mk] = (k - 1) + packed[mk]  # in [k-1 + alpha_min, k-1 + alpha_max]

    stat_img = nib.Nifti1Image(seg, affine)

    # ---------- 5) Background bianco ----------
    #  Usiamo un bg a 1 costante (bianco) così anche fuori cervello non è nero.
    bg_white = nib.Nifti1Image(np.ones_like(err, np.float32), affine)

    # ---------- 6) Viewer HTML ----------
    #  threshold > 0 nasconde i voxel = 0 (fuori rete) → si vede il bg bianco.
    #  vmin molto piccolo → i valori < vmin usano 'under' = bianco.
    view = nplt.view_img(
        stat_img, bg_img=bg_white, cmap=cmap,
        vmin=1e-6, vmax=7.0, threshold=1e-6,
        colorbar=False, black_bg=False, dim=False, opacity=1.0,
        title=title
    )

    # ---------- 7) (opzionale) log su W&B ----------
    if wandb is not None:
        wandb.log({tag: wandb.Html(view._repr_html_())})

    return {"view": view}

#-------------------------------------------------------
#------------ singol PNG avg difference 3D -------------
#-------------------------------------------------------

from nilearn import datasets, surface, plotting as nplt

def plot_surface_error_abs(
    pair, affine,
    title="T1 vs T1-generated — surface absolute error",
    hemi_mesh="fsaverage5",          # "fsaverage5" o "fsaverage7"
    normalize_percentile=99.5,       # finestra colori robusta
    radius=3.0,                      # raggio (mm) per vol_to_surf
    views=("lateral","dorsal"),      # viste principali
    vmax=None,                       # scala colori; se None usa percentile
    wandb=None, tag="07/surface_error"
):
    """Mosaico 2×3: left/right/both × lateral/dorsal per l'errore assoluto."""
    vol = np.asarray(pair["error"], np.float32)
    stat_img = nib.Nifti1Image(vol, affine)

    # 1) limiti colore robusti
    finite = np.isfinite(vol)
    if vmax is None:
        vmax = float(np.percentile(vol[finite], normalize_percentile)) if finite.any() else 1.0
    vmin = 0.0

    # 2) superfici fsaverage
    fsavg = datasets.fetch_surf_fsaverage(hemi_mesh)
    meshes = {
        "left":  (fsavg.pial_left,  fsavg.sulc_left),
        "right": (fsavg.pial_right, fsavg.sulc_right),
    }

    # 3) proiezione volume→superficie
    tex = {}
    for hemi in ("left","right"):
        mesh = meshes[hemi][0]
        t = surface.vol_to_surf(stat_img, mesh, interpolation="linear", radius=radius)
        tex[hemi] = np.clip(t, vmin, vmax)

    # 4) figura 2×3
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True,subplot_kw={'projection': '3d'})
    fig.subplots_adjust(right=0.88, wspace=0.08, hspace=0.08)  # <-- lascia margine a destra

    fig.suptitle(title, y=0.98)

    def panel(ax, hemi, view):
        mesh, sulc = meshes[hemi]
        nplt.plot_surf_stat_map(
            surf_mesh=mesh,
            stat_map=tex[hemi],
            hemi=hemi,
            view=view,
            bg_map=sulc,           # “cervello grigio”
            cmap="Reds",
            colorbar=False,
            bg_on_data=True,
            darkness=0.5,
            vmin=vmin, vmax=vmax,
            axes=ax
        )

    # riga 1: lateral
    panel(axes[0,0], "left",  views[0]);  axes[0,0].set_title(f"left - {views[0]}")
    panel(axes[0,1], "right", views[0]);  axes[0,1].set_title(f"right - {views[0]}")
    # "both": sovrapponiamo left+right nello stesso pannello
    panel(axes[0,2], "left",  views[0]);  panel(axes[0,2], "right", views[0])
    axes[0,2].set_title(f"both - {views[0]}")

    # riga 2: dorsal
    panel(axes[1,0], "left",  views[1]);  axes[1,0].set_title(f"left - {views[1]}")
    panel(axes[1,1], "right", views[1]);  axes[1,1].set_title(f"right - {views[1]}")
    panel(axes[1,2], "left",  views[1]);  panel(axes[1,2], "right", views[1])
    axes[1,2].set_title(f"both - {views[1]}")

    # barra colori sobria
    import matplotlib as mpl
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    mpl.colorbar.ColorbarBase(cax, cmap=plt.get_cmap("Reds"), norm=norm, orientation='vertical',
                              label="absolute error")
    
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=plt.get_cmap("Reds"))
    sm.set_array([])
    
    cb = fig.colorbar(
        sm, ax=axes.ravel().tolist(),
        location="right", fraction=0.03, pad=0.02
    )
    cb.set_label("absolute error")

    if wandb is not None:
        fig.canvas.draw()
        wandb.log({tag: wandb.Image(fig)})

    return fig, axes
