
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from matplotlib.lines import Line2D
from sklearn.utils import check_random_state
import torch.nn.functional as F

from data_service import get_data_fromPID, get_dict_partecipant_mris
from shift_3D_image import get_latent_representations, decode_from_latent_shift, compute_latent_shift_opt1, MRIfromDelta_opt1

#---------------------------------------------------------------------------------
# Test regressor with dataset out-of-the-box
#---------------------------------------------------------------------------------
@torch.no_grad
def test_age_3D_regressor_loader(opts, age_3D_regressor, test_loader):
    age_3D_regressor.eval()
    preds = []
    gts = []
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(test_loader):

        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        participant_labels = participant_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]

        pred_age = age_3D_regressor(images)

        preds.append(pred_age.detach().cpu())
        gts.append(age_labels.detach().cpu())
    
    preds = torch.cat(preds).numpy()
    gts   = torch.cat(gts).numpy()
    mae   = float(np.mean(np.abs(preds - gts)))
    return preds, gts, mae

#---------------------------------------------------------------------------------
# Test regressor with reconstructed data from model 
#---------------------------------------------------------------------------------
@torch.no_grad
def test_age_3D_regressor_model(opts, model, age_3D_regressor, test_loader):
    age_3D_regressor.eval()
    #1 - Enc: Ottenere la rapp latente di una MRI -> mri_ls
    mri_ls, mri_age_label, _ = get_latent_representations(model, test_loader, opts)

    #2 - Dec: utilizzare le mri_ls per ottenere le generazioni mri_shifted
    new_mri = decode_from_latent_shift(model, mri_ls, test_loader, opts)

    #5 - Allenare un regressore utilizzando Xtrain ||mriLSShift|| e Ytrain ||mriLSShift'|

    shape = new_mri.shape[2:]
    x_test = new_mri.to(opts.device)
    y_test = mri_age_label.view(-1).cpu().numpy()

    y_result = age_3D_regressor_bsz(age_3D_regressor, x_test).cpu().numpy()

    mae_test = float(np.mean(np.abs(y_result - y_test)))
    return mae_test

#---------------------------------------------------------------------------------
# Test regressor with reconstructed shifted data from model 
#---------------------------------------------------------------------------------
@torch.no_grad
def test_age_3D_regressor_shift(opts, model, age_3D_regressor, test_loader, delta=[1,2,3,5,7]):
    age_3D_regressor.eval()
    #1 - Enc: Ottenere la rapp latente di una MRI -> mri_ls
    mri_ls, mri_age_label, _ = get_latent_representations(model, test_loader, opts)

    #2 - Modificare mri_ls effettuando uno shift di delta anni -> mri_ls_shifted
    mri_ls_shifted, mri_age_label_shifted = compute_latent_shift_opt1(mri_ls, delta, mri_age_label)

    #3 - Dec: utilizzare le mri_ls_shifted per ottenere le generazioni mri_shifted
    mri_shifted = decode_from_latent_shift(model, mri_ls_shifted, test_loader, opts)

    #5 - Allenare un regressore utilizzando Xtrain ||mriLSShift|| e Ytrain ||mriLSShift'||
    shape = mri_shifted.shape[2:]
    x_test = mri_shifted.to(opts.device)
    y_test = mri_age_label.view(-1).cpu().numpy()

    y_result = age_3D_regressor_bsz(age_3D_regressor, x_test).cpu().numpy()

    mae_test = float(np.mean(np.abs(y_result - y_test)))
    return mae_test

#---------------------------------------------------------------------------------
# Function
#---------------------------------------------------------------------------------
# use regressor with batch size
@torch.no_grad
def age_3D_regressor_bsz(age_3D_regressor,x_all,bsz=8,device='cuda', use_amp=True):
    age_3D_regressor.eval()

    # lascia x_all su CPU:
    x_all = x_all.cpu()

    preds = []
    N = x_all.shape[0]
    for i in range(0, N, bsz):
        xb = x_all[i:i+bsz].to(device, non_blocking=True)  # solo questo batch va in GPU
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = age_3D_regressor(xb)                     # ResNet: [b]; AlexNet: (ŷ, feats)
            yb  = out[0] if isinstance(out, (tuple, list)) else out
        preds.append(yb.detach().cpu())
        del xb, out, yb
        torch.cuda.empty_cache()                           # opzionale

    return torch.cat(preds, dim=0).view(-1)

"""
generando solo immagini che esistono (data una MRI e le sue mri future genero le altre mri)
es: mri reale 50 - 52 - 54 - 55
io genero da50a52 - da50a54 - da50a55 - da52a54 - da52a55 - da54a55

cosa voglio ottenere
ottengo un mae
ottengo per ogni età l'età predetta
ottengo //same// ma con un gap prestabilito

ho bisogno di 3 vettori
-[etaReale,etaReale,etaReale,...]
-[etaPrede,etaPrede,etaPrede,...]
-[AgeGapEt,AgeGapEt,AgeGapEt,...]


nel mio esempio saranno:
-[50,50,50,52,52,54]
-[52,54,55,54,55,55]
-[2,4,5,2,3,1]
"""
def print_mae_shifted(wandb,opts, unet, age_regressor, dataloader, prefix="10/", line=None):
    eta_src, eta_pred, gap, y_true, mae_all = evaluate_existing_pairs_with_utils(opts, unet, age_regressor, dataloader)
    print("MAE (tutte le coppie):", mae_all)

    # mae_0_3, n_0_3 = mae_in_gap(eta_src, eta_pred, gap, y_true, 0.0, 3.0)
    # print(f"MAE (gap∈[0,3], N={n_0_3}):", mae_0_3)
    # mae_3_6, n_3_6 = mae_in_gap(eta_src, eta_pred, gap, y_true, 3.0, 6.0)
    # print(f"MAE (gap∈[3,6], N={n_3_6}):", mae_3_6)

    fig, ax = plot_real_vs_pred_mean(y_true, eta_pred, gap=gap,title="Predetta vs Reale")
    if line is not None: clone_line_to_ax(line, ax, color="orange", linestyle="--")
    if wandb: wandb.log({f"{prefix} Predetta vs Reale": wandb.Image(fig)})

    fig, ax = plot_real_vs_pred_mean(y_true, eta_pred, gap=gap,title="Predetta vs Reale", gap_range=(0,3))
    if line is not None: clone_line_to_ax(line, ax, color="orange", linestyle="--")
    if wandb: wandb.log({f"{prefix} Predetta vs Reale gap tange 0-3": wandb.Image(fig)})

    gap_bins = [(0,2), (2,4), (4,6),(6,15)]
    fig1, ax = plot_real_vs_pred_mean(y_true, eta_pred, gap=gap,
                    gap_bins=gap_bins,
                    bin_width=1.0, err='sem', pointsize='count',
                    title="Predetta vs Reale per bucket di gap")
    if wandb: wandb.log({f"{prefix} Predetta vs Reale per bucket di gap": wandb.Image(fig1)})

@torch.no_grad()
def print_all_graph(wandb,opts, unet, age_regressor, test_loader,ad_loader, prefix="10_all/"):
    
    # data
    eta_src_r, eta_pred_r, gap_r, y_true_r, mae_all_r = evaluate_existing_mri(opts, unet, age_regressor, test_loader)
    print(f"Dati normali etá predetta: {eta_pred_r} ; etá reale: {y_true_r}")
    eta_src_s, eta_pred_s, gap_s, y_true_s, mae_all_s = evaluate_existing_pairs_with_utils(opts, unet, age_regressor, test_loader)
    eta_src_as, eta_pred_as, gap_as, y_true_as, mae_all_as = evaluate_existing_pairs_with_utils(opts, unet, age_regressor, ad_loader)

    # 1 Regressore sui dati normali + trend di esso
    fig, ax = plot_real_vs_pred_mean(y_true_r, eta_pred_r, gap=gap_r)
    _, _, line_1 = _fit_and_plot_trend(ax, y_true_r, eta_pred_r,kind="linear", color="blue")
    if wandb: wandb.log({f"{prefix} 1": wandb.Image(fig)})
    r, p = pearsonr(y_true_r, eta_pred_r); print(f"Corr (dati normali): r={r}, p={p}")


    # 2 - Regressore su dati shiftati + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_s, eta_pred_s, gap=gap_s)
    _, _, line_2 = _fit_and_plot_trend(ax, y_true_s, eta_pred_s,kind="linear", color="green")
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    if wandb: wandb.log({f"{prefix} 2": wandb.Image(fig)})
    r, p = pearsonr(y_true_s, eta_pred_s); print(f"Corr (dati shiftati): r={r}, p={p}")

    # 3 - Regressore su dati shiftati AD + trend 3 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_as, eta_pred_as, gap=gap_as)
    _, _, line_3 = _fit_and_plot_trend(ax, y_true_as, eta_pred_as,kind="linear", color="orange")
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    clone_line_to_ax(line_2, ax, color="green", linestyle="--")
    if wandb: wandb.log({f"{prefix} 3": wandb.Image(fig)})
    r, p = pearsonr(y_true_as, eta_pred_as); print(f"Corr (dati shiftati AD): r={r}, p={p}")
    
    # 4 - Regressore su dati shiftati 0-2 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_s, eta_pred_s, gap=gap_s, gap_range=(0,2))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_s, eta_pred_s,kind="linear", color="green",gap=gap_s, gap_range=(0,2))
    if wandb: wandb.log({f"{prefix} 4": wandb.Image(fig)})
    # 5 - Regressore su dati shiftati 2-6 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_s, eta_pred_s, gap=gap_s, gap_range=(2,6))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_s, eta_pred_s,kind="linear", color="green",gap=gap_s, gap_range=(2,6))
    if wandb: wandb.log({f"{prefix} 5": wandb.Image(fig)})
    # 6 - Regressore su dati shiftati 6-15 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_s, eta_pred_s, gap=gap_s, gap_range=(6,15))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_s, eta_pred_s,kind="linear", color="green", gap=gap_s, gap_range=(6,15))
    if wandb: wandb.log({f"{prefix} 6": wandb.Image(fig)})

    # 7 - Regressore su dati shiftati AD 0-2 + trend 3 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_as, eta_pred_as, gap=gap_as, gap_range=(0,2))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    clone_line_to_ax(line_2, ax, color="green", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_as, eta_pred_as,kind="linear", color="orange", gap=gap_as, gap_range=(0,2))
    if wandb: wandb.log({f"{prefix} 7": wandb.Image(fig)})
    # 8 - Regressore su dati shiftati AD 2-6 + trend 3 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_as, eta_pred_as, gap=gap_as, gap_range=(2,6))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    clone_line_to_ax(line_2, ax, color="green", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_as, eta_pred_as,kind="linear", color="orange", gap=gap_as, gap_range=(2,6))
    if wandb: wandb.log({f"{prefix} 8": wandb.Image(fig)})
    # 9 - Regressore su dati shiftati AD 6-15 + trend 3 + trend 2 + trend 1
    fig, ax = plot_real_vs_pred_mean(y_true_as, eta_pred_as, gap=gap_as, gap_range=(6,15))
    clone_line_to_ax(line_1, ax, color="blue", linestyle="--")
    clone_line_to_ax(line_2, ax, color="green", linestyle="--")
    _, _, _ = _fit_and_plot_trend(ax, y_true_as, eta_pred_as,kind="linear", color="orange", gap=gap_as, gap_range=(6,15))
    if wandb: wandb.log({f"{prefix} 9": wandb.Image(fig)})

@torch.no_grad()
def print_mae(wandb,opts, unet, age_regressor, dataloader, prefix="10/"):
    eta_src, eta_pred, gap, y_true, mae_all = evaluate_existing_mri(opts, unet, age_regressor, dataloader)
    print("MAE (tutte le coppie):", mae_all)

    fig, ax = plot_real_vs_pred_mean(y_true, eta_pred, gap=gap,)

    _, _, line = _fit_and_plot_trend(ax, y_true, eta_pred,kind="poly2", color="red")

    if wandb: wandb.log({f"{prefix} Predetta vs Reale": wandb.Image(fig)})

    return line

@torch.no_grad()
def evaluate_existing_pairs_with_utils(opts, unet, age_regressor, dataloader):
    """
    Usa get_dict_partecipant_mris, get_data_fromPID, MRIfromdelta per generare:
      - eta_src  : età di partenza (per coppia)
      - eta_pred : età predetta dal regressore sulla MRI generata (src -> tgt)
      - gap      : differenza d'età (tgt - src)
      - y_true   : età target reale (src + gap)
    Ritorna anche la MAE su tutte le coppie.
    """
    device = opts.device
    unet.eval(); age_regressor.eval()
    amp = bool(getattr(opts, "amp", False))

    eta_src_list, eta_pred_list, gap_list = [], [], []

    # 1) pids dal dict
    pid_dict = get_dict_partecipant_mris(dataloader)   # {pid: [(age, idx), ...]}
    pids = sorted(pid_dict.keys())

    for pid in pids:
        # 2) dati del soggetto (già ordinati per età dalla tua funzione)
        items = get_data_fromPID(dataloader, pid)      # list of dicts
        if len(items) < 2:
            continue

        # estrai tensori e età
        imgs = []
        ages = []
        for d in items:
            img = d["image"]            # [1,D,H,W]
            if img.dim() == 4:          # aggiungi batch: [1,1,D,H,W]
                img = img.unsqueeze(0)
            elif img.dim() == 5:
                pass                    # già [1,1,D,H,W]
            else:
                raise ValueError(f"Forma immagine inattesa: {tuple(img.shape)}")
            imgs.append(img)            # restano su CPU
            ages.append(float(d["age_label"].flatten()[0].item()))
        ages = np.array(ages, dtype=float)

        # 3) tutte le coppie reali t1<t2
        K = len(ages)
        for a in range(K-1):
            src_img_cpu = imgs[a]                       # [1,1,D,H,W] CPU
            src_age     = ages[a]
            for b in range(a+1, K):
                tgt_age = ages[b]
                delta   = tgt_age - src_age

                # genera MRI target con MRIfromdelta (usa TUTTI i livelli)
                gen = MRIfromDelta_opt1(
                    unet, opts,
                    src_img_cpu.to(device, non_blocking=True),
                    src_age,delta) # [1,1,D,H,W]

                # predizione del regressore 3D
                with torch.cuda.amp.autocast(enabled=amp):
                    out = age_regressor(gen)          # ResNet: [1] ; AlexNet: (ŷ, feats)
                    yhat = out[0]
                yhat = yhat.detach().cpu().float()

                if yhat.ndim == 2 and yhat.shape[1] > 1:
                    yhat = yhat[:, 0]              # <<< prendi la prima head/colonna
                yhat_scalar = float(yhat.view(-1)[0].item())

                eta_src_list.append(src_age)
                eta_pred_list.append(yhat)
                gap_list.append(delta)

                del gen, out
                torch.cuda.empty_cache()

        # cleanup soggetto
        del imgs
        torch.cuda.empty_cache()

    eta_src  = np.array(eta_src_list, dtype=float)
    eta_pred = np.array(eta_pred_list, dtype=float)
    gap      = np.array(gap_list, dtype=float)
    y_true   = eta_src + gap
    mae_all  = float(np.mean(np.abs(eta_pred - y_true))) if eta_pred.size else float("nan")
    return eta_src, eta_pred, gap, y_true, mae_all

@torch.no_grad()
def evaluate_existing_mri (opts, unet, age_regressor, dataloader):

    age_regressor.eval()
    unet.eval()
    eta_src_list, eta_pred_list, gap_list = [], [], []

    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(dataloader):

        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        participant_labels = participant_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]


        feature = age_regressor(images)
        y_hat = feature[0] if isinstance(feature, (tuple, list)) else feature

        y_hat = y_hat.detach().cpu().view(-1).numpy()
        ages = age_labels.detach().cpu().view(-1).numpy()

        eta_src_list.extend(ages)
        eta_pred_list.extend(y_hat)
        gap_list.extend(np.zeros_like(ages))

        del images, feature, y_hat, ages
        torch.cuda.empty_cache()
    # eta_src  = np.concatenate(eta_src_list, dtype=float)
    # eta_pred = np.concatenate(eta_pred_list, dtype=float)
    # gap      = np.concatenate(gap_list, dtype=float)
    eta_src = np.array(eta_src_list, dtype=float)
    eta_pred = np.array(eta_pred_list, dtype=float)
    gap = np.array(gap_list, dtype=float)
    y_true   = eta_src.copy()
    mae_all  = float(np.mean(np.abs(eta_pred - y_true))) if eta_pred.size else float("nan")

    return eta_src, eta_pred, gap, y_true, mae_all

def mae_in_gap(eta_src, eta_pred, gap, y_true, min_gap=0.0, max_gap=3.0):
    mask = (gap >= min_gap) & (gap <= max_gap)
    if not np.any(mask):
        return float("nan"), 0
    mae = float(np.mean(np.abs(eta_pred[mask] - y_true[mask])))
    return mae, int(mask.sum())

def plot_real_vs_pred_mean(y_true, y_pred, gap=None,
                           bin_width=1.0, err='sem', pointsize='count',
                           title=None, gap_range=None, gap_bins=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if gap is not None:
        gap = np.asarray(gap, dtype=float)

    # filtro per gap opzionale
    mask = np.ones_like(y_true, dtype=bool)
    if gap_range is not None:
        if gap is None:
            raise ValueError("gap_range richiede 'gap'.")
        gmin, gmax = gap_range
        mask &= (gap >= gmin) & (gap <= gmax)

    y_true_f = y_true[mask]; y_pred_f = y_pred[mask]
    gap_f    = None if gap is None else gap[mask]

    def aggregate(y_t, y_p):
        keys = np.round(y_t / bin_width) * bin_width if bin_width is not None else y_t
        uniq, inv = np.unique(keys, return_inverse=True)
        means, stds, ns = [], [], []
        for k in range(len(uniq)):
            vals = y_p[inv == k]
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if vals.size > 1 else 0.0)
            ns.append(vals.size)
        means = np.array(means); stds = np.array(stds); ns = np.array(ns)
        sems  = stds / np.sqrt(np.maximum(ns, 1))
        return uniq, means, stds, sems, ns

    plt.rcParams.update({
        "font.size": 17,        # base per tutto
        "axes.titlesize": 11,   # titolo grafico
        "axes.labelsize": 18,   # etichette assi
    })
    #figsize=(6,6)
    fig, ax = plt.subplots(figsize=(7,7))

    if gap_bins is None:
        x, m, s, se, n = aggregate(y_true_f, y_pred_f)
        yerr = se if err == 'sem' else (s if err == 'std' else None)
        if pointsize == 'count':
            sizes = 10 + 10 * (n / n.max()) if n.max() > 0 else 10
            ax.scatter(x, m, s=sizes)
            if yerr is not None:
                ax.errorbar(x, m, yerr=yerr, fmt='none', elinewidth=1, capsize=2)
        else:
            ax.errorbar(x, m, yerr=yerr, fmt='o', capsize=3, linestyle='none')
    else:
        if gap_f is None:
            raise ValueError("gap_bins richiede 'gap'.")
        for (glo, ghi) in gap_bins:
            mask_bin = (gap_f >= glo) & (gap_f <= ghi)
            if not np.any(mask_bin): continue
            x, m, s, se, n = aggregate(y_true_f[mask_bin], y_pred_f[mask_bin])
            yerr = se if err == 'sem' else (s if err == 'std' else None)
            lbl  = f"gap∈[{glo},{ghi}] (N={int(n.sum())})"
            sizes = 10 + 10 * (n / n.max()) if (pointsize=='count' and n.max()>0) else 10
            ax.scatter(x, m, s=sizes, label=lbl)
            if yerr is not None:
                ax.errorbar(x, m, yerr=yerr, fmt='none', elinewidth=1, capsize=2)
        ax.legend()

    xmin = float(np.min(y_true_f)) if y_true_f.size else 0.0
    xmax = float(np.max(y_true_f)) if y_true_f.size else 1.0
    ax.plot([xmin, xmax], [xmin, xmax], linestyle='--', linewidth=1)

    ax.set_xlabel("Età reale (target)")
    ax.set_ylabel("Età predetta")
    if title: ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax

#---------------------------------------------------------------------------------
# Singol PID
#---------------------------------------------------------------------------------

@torch.no_grad()
def print_all_graph_singolPID(wandb,opts, unet, age_regressor, test_loader,ad_loader, prefix="10_singol/",pids=None, seed=42):
    # 2) scegli i pid
    if pids is None:
        dct = get_dict_partecipant_mris(test_loader)
        eligible = [pid for pid, items in dct.items() if len(items) >= 4]
        if len(eligible) == 0:
            print("[Wrapper] Nessun paziente con ≥4 MRI nel test."); return
        rng = check_random_state(seed)
        pids = rng.choice(eligible, size=min(3, len(eligible)), replace=False).tolist()

    # 3) plot per ciascun pid
    for pid in pids:
        # data
        eta_src_r, eta_pred_r, gap_r, y_true_r, mae_all_r = evaluate_existing_mri_singlePID(opts, unet, age_regressor, test_loader,pid)
        eta_src_s, eta_pred_s, gap_s, y_true_s, mae_all_s = evaluate_single_patient_shift(opts, unet, age_regressor, test_loader,pid)

        print(f"PID={pid}: dati reali: {eta_src_r} ; dati predetti: {eta_pred_r}")
        print(f"PID={pid}: dati shiftati: {y_true_s} ; dati predetti: {eta_pred_s}")
        # 1 Regressore sui dati normali + trend di esso
        fig, ax = fig, ax = plot_real_vs_shifted(
            y_true_r, eta_pred_r,
            y_true_s, eta_pred_s,
            color_real="tab:blue",
            color_shift="tab:green",
            title=f"PID {pid} — real vs shifted"
        )
        if wandb: wandb.log({f"10_singol/real_vs_shifted_PID_{pid}": wandb.Image(fig)})

@torch.no_grad()
def evaluate_existing_mri_singlePID (opts, unet, age_regressor, dataloader,pid):

    device = opts.device
    unet.eval(); age_regressor.eval()
    amp = bool(getattr(opts, "amp", False))

    eta_src_list, eta_pred_list, gap_list = [], [], []

    # 2) dati del soggetto (già ordinati per età dalla tua funzione)
    items = get_data_fromPID(dataloader, pid)      # list of dicts

    # estrai tensori e età
    imgs = []
    ages = []
    for d in items:
        img = d["image"]            # [1,D,H,W]
        if img.dim() == 4: img = img.unsqueeze(0)
        elif img.dim() == 5: pass                    # già [1,1,D,H,W]
        else: raise ValueError(f"Forma immagine inattesa: {tuple(img.shape)}")
        imgs.append(img)            # restano su CPU
        ages.append(float(d["age_label"].flatten()[0].item()))
    ages = np.array(ages, dtype=float)
    # 3) tutte le coppie reali t1<t2
    K = len(ages)

    for b in range(0, K):
        tgt_age = ages[b]
        gen= imgs[b].to(device, non_blocking=True)

        # predizione del regressore 3D
        with torch.cuda.amp.autocast(enabled=amp):
            out = age_regressor(gen)
            yhat = out[0]
        yhat = yhat.detach().cpu().float()
        if yhat.ndim == 2 and yhat.shape[1] > 1:
            yhat = yhat[:, 0]              # <<< prendi la prima head/colonna
        yhat_scalar = float(yhat.view(-1)[0].item())

        eta_src_list.append(tgt_age)
        eta_pred_list.append(yhat)
        gap_list.append(0)

        del gen, out
        torch.cuda.empty_cache()

    # cleanup soggetto
    del imgs
    torch.cuda.empty_cache()

    eta_src  = np.array(eta_src_list, dtype=float)
    eta_pred = np.array(eta_pred_list, dtype=float)
    gap      = np.array(gap_list, dtype=float)
    y_true   = eta_src + gap
    mae_all  = float(np.mean(np.abs(eta_pred - y_true))) if eta_pred.size else float("nan")
    return eta_src, eta_pred, gap, y_true, mae_all

@torch.no_grad()
def evaluate_single_patient_shift(opts, unet, age_regressor, dataloader,pid):
    """
    Usa get_dict_partecipant_mris, get_data_fromPID, MRIfromdelta per generare:
      - eta_src  : età di partenza (per coppia)
      - eta_pred : età predetta dal regressore sulla MRI generata (src -> tgt)
      - gap      : differenza d'età (tgt - src)
      - y_true   : età target reale (src + gap)
    Ritorna anche la MAE su tutte le coppie.
    """
    device = opts.device
    unet.eval(); age_regressor.eval()
    amp = bool(getattr(opts, "amp", False))

    eta_src_list, eta_pred_list, gap_list = [], [], []

    # 2) dati del soggetto (già ordinati per età dalla tua funzione)
    items = get_data_fromPID(dataloader, pid)      # list of dicts

    # estrai tensori e età
    imgs = []
    ages = []
    for d in items:
        img = d["image"]            # [1,D,H,W]
        if img.dim() == 4:          # aggiungi batch: [1,1,D,H,W]
            img = img.unsqueeze(0)
        elif img.dim() == 5:
            pass                    # già [1,1,D,H,W]
        else:
            raise ValueError(f"Forma immagine inattesa: {tuple(img.shape)}")
        imgs.append(img)            # restano su CPU
        ages.append(float(d["age_label"].flatten()[0].item()))
    ages = np.array(ages, dtype=float)
    # 3) tutte le coppie reali t1<t2
    K = len(ages)
    src_img_cpu = imgs[0]
    src_age     = ages[0]
        
    for b in range(1, K):
        tgt_age = ages[b]
        delta   = (tgt_age - src_age) / 2.0 # shift di metà strada

        # genera MRI target con MRIfromdelta (usa TUTTI i livelli)
        gen = MRIfromDelta_opt1(unet, opts,src_img_cpu.to(device, non_blocking=True),src_age,delta)
        # predizione del regressore 3D
        with torch.cuda.amp.autocast(enabled=amp):
            out = age_regressor(gen)
            yhat = out[0]
        yhat = yhat.detach().cpu().float()
        if yhat.ndim == 2 and yhat.shape[1] > 1:
            yhat = yhat[:, 0]              # <<< prendi la prima head/colonna
        yhat_scalar = float(yhat.view(-1)[0].item())

        eta_src_list.append(src_age)
        eta_pred_list.append(yhat)
        gap_list.append(delta)

        del gen, out
        torch.cuda.empty_cache()

    # cleanup soggetto
    del imgs
    torch.cuda.empty_cache()

    eta_src  = np.array(eta_src_list, dtype=float)
    eta_pred = np.array(eta_pred_list, dtype=float)
    gap      = np.array(gap_list, dtype=float)
    y_true   = eta_src + gap
    mae_all  = float(np.mean(np.abs(eta_pred - y_true))) if eta_pred.size else float("nan")
    return eta_src, eta_pred, gap, y_true, mae_all

def plot_real_vs_shifted(
    y_true_r, eta_pred_r,
    y_true_s, eta_pred_s,
    color_real="tab:blue",
    color_shift="tab:green",
    title="Predicted age vs Target age (real vs shifted)",
    alpha=0.8, s=45
):
    """
    Plotta in un'unica figura:
      - punti REALI:  y = eta_pred_r  vs  x = y_true_r   (colore color_real)
      - punti SHIFTATI: y = eta_pred_s vs  x = y_true_s  (colore color_shift)
    Disegna anche la diagonale y=x. Ritorna (fig, ax).
    """
    # safety: cast a numpy
    y_true_r = np.asarray(y_true_r).reshape(-1)
    eta_pred_r = np.asarray(eta_pred_r).reshape(-1)
    y_true_s = np.asarray(y_true_s).reshape(-1)
    eta_pred_s = np.asarray(eta_pred_s).reshape(-1)

    # limiti asse coerenti
    all_targets = np.concatenate([y_true_r, y_true_s]) if y_true_r.size and y_true_s.size else \
                  (y_true_r if y_true_r.size else y_true_s)
    all_preds   = np.concatenate([eta_pred_r, eta_pred_s]) if eta_pred_r.size and eta_pred_s.size else \
                  (eta_pred_r if eta_pred_r.size else eta_pred_s)
    if all_targets.size == 0 or all_preds.size == 0:
        fig, ax = plt.subplots(figsize=(6,6))
        ax.text(0.5, 0.5, "Nessun dato da plottare", ha="center", va="center")
        ax.axis("off")
        return fig, ax

    vmin = float(min(all_targets.min(), all_preds.min()))
    vmax = float(max(all_targets.max(), all_preds.max()))
    pad = 0.02 * (vmax - vmin + 1e-6)
    lo, hi = vmin - pad, vmax + pad

    # metriche rapide
    def _mae(y, yhat): 
        return float(np.mean(np.abs(yhat - y))) if y.size else np.nan
    def _corr(y, yhat):
        return float(np.corrcoef(y, yhat)[0,1]) if y.size > 1 else np.nan

    mae_r, corr_r = _mae(y_true_r, eta_pred_r), _corr(y_true_r, eta_pred_r)
    mae_s, corr_s = _mae(y_true_s, eta_pred_s), _corr(y_true_s, eta_pred_s)

    # plot
    fig, ax = plt.subplots(figsize=(7,7))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1.2, color="gray", alpha=0.8, label="y = x")

    if y_true_r.size:
        ax.scatter(y_true_r, eta_pred_r, s=s, alpha=alpha, edgecolor="k", linewidths=0.3,
                   color=color_real, label=f"Real (MAE={mae_r:.2f}, r={corr_r:.2f})")
    if y_true_s.size:
        ax.scatter(y_true_s, eta_pred_s, s=s, alpha=alpha, edgecolor="k", linewidths=0.3,
                   color=color_shift, label=f"Shifted (MAE={mae_s:.2f}, r={corr_s:.2f})")

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Target age")
    ax.set_ylabel("Predicted age")
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig, ax


#---------------------------------------------------------------------------------
# Funzioni per grafici
#---------------------------------------------------------------------------------

def clone_line_to_ax(src_line: Line2D, dest_ax, with_label=True, **overrides):
    """
    Clona una linea (Line2D) su un altro Axes senza rifare il fit.
    - src_line: la linea restituita da _fit_and_plot_trend (o qualsiasi ax.plot(...))
    - dest_ax: Axes di destinazione
    - with_label: se mantenere l'etichetta
    - overrides: kwargs opzionali per sovrascrivere stile (es. color="k", linestyle="--", linewidth=3)
    Ritorna: la nuova Line2D aggiunta a dest_ax
    """
    # Dati
    x = src_line.get_xdata()
    y = src_line.get_ydata()

    # Stile base preso dalla sorgente
    style = dict(
        color      = src_line.get_color(),
        linestyle  = src_line.get_linestyle(),
        linewidth  = src_line.get_linewidth(),
        marker     = src_line.get_marker(),
        markersize = src_line.get_markersize(),
        alpha      = src_line.get_alpha(),
        zorder     = src_line.get_zorder(),
    )
    if with_label:
        style["label"] = src_line.get_label()

    # Sovrascritture richieste dall'utente
    style.update({k:v for k,v in overrides.items() if v is not None})

    # Disegno sul nuovo Axes
    (new_line,) = dest_ax.plot(x, y, **{k:v for k,v in style.items() if v is not None})
    return new_line


def _fit_and_plot_trend(
    ax,
    x,
    y,
    kind="linear",            # "linear" | "poly2" | None
    color=None,               # colore della linea (None = default Matplotlib)
    label_suffix="",
    fit_on_means=True,        # se True fa il fit su (x-binnato, y medio)
    bin_width=1.0,            # ampiezza bin quando fit_on_means=True
    linewidth=2,
    gap=None,                 # array-like opzionale per filtro
    gap_range=None            # (min,max) per filtro su 'gap' (richiede
):
    """
    Disegna una trendline su 'ax' e ritorna (coeffs, R2, line).

    Parametri
    ---------
    ax : matplotlib.axes.Axes
        L'axes su cui disegnare la trendline.
    x, y : array-like
        Dati di input.
    kind : {"linear","poly2",None}
        Tipo di trendline. Se None non disegna nulla e ritorna (None, None, None).
    color : any
        Colore della trendline (es. "red", "#33aa99"). Se None usa il default.
    label_suffix : str
        Suffix per l'etichetta della linea in legenda.
    fit_on_means : bool
        Se True fa il fit su y-medi per x-binnata (riduce rumore); altrimenti sui dati grezzi.
    bin_width : float
        Larghezza del bin per x quando fit_on_means=True.
    linewidth : float
        Spessore linea plot.

    Ritorna
    -------
    coeffs : tuple | None
        - "linear" -> (m, q) con y = m*x + q
        - "poly2"  -> (a, b, c) con y = a*x^2 + b*x + c
    R2 : float | None
        Coefficiente di determinazione calcolato sui punti usati per il fit.
    line : matplotlib.lines.Line2D | None
        L'oggetto linea disegnato (utile per clonare su altri Axes).

    Note
    ----
    - Se vuoi riutilizzare la stessa linea in un altro Axes, puoi copiare x/y e lo stile:
        new_line = dest_ax.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), ...)[0]
    - Se ti serve estendere il range della linea su un altro grafico, usa 'coeffs' per rigenerare i punti.
    """
    if kind is None:
        return None, None, None

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if gap is not None:
        gap = np.asarray(gap, dtype=float)

    # filtro per gap opzionale
    mask = np.ones_like(x, dtype=bool)
    if gap_range is not None:
        if gap is None:
            raise ValueError("gap_range richiede 'gap'.")
        gmin, gmax = gap_range
        mask &= (gap >= gmin) & (gap <= gmax)

    x = x[mask]; y = y[mask]

    # x = np.asarray(x, dtype=float)
    # y = np.asarray(y, dtype=float)

    # Prepara i punti per il fit
    if fit_on_means:
        # Binning di x e media di y
        keys = np.round(x / bin_width) * bin_width
        uniq, inv = np.unique(keys, return_inverse=True)
        x_fit, y_fit = [], []
        for k in range(len(uniq)):
            idx = (inv == k)
            if np.any(idx):
                x_fit.append(uniq[k])
                y_fit.append(np.mean(y[idx]))
        x_fit = np.asarray(x_fit, dtype=float)
        y_fit = np.asarray(y_fit, dtype=float)
    else:
        x_fit, y_fit = x, y

    # Controlli minimi
    if kind == "linear" and x_fit.size < 2:
        return None, None, None
    if kind == "poly2"  and x_fit.size < 3:
        return None, None, None

    # Fit
    if kind == "linear":
        m, q = np.polyfit(x_fit, y_fit, 1)
        coeffs = (m, q)
        y_pred_fit = m * x_fit + q
        base_lbl = f"trend{label_suffix}: y={m:.3f}x+{q:.3f}"
        # Per disegnare una linea liscia, ordina x_fit e usa quello stesso range
        order = np.argsort(x_fit)
        xx = x_fit[order]
        yy = y_pred_fit[order]
    elif kind == "poly2":
        a, b, c = np.polyfit(x_fit, y_fit, 2)
        coeffs = (a, b, c)
        y_pred_fit = a * x_fit**2 + b * x_fit + c
        base_lbl = f"trend{label_suffix}: y={a:.3f}x²+{b:.3f}x+{c:.3f}"
        order = np.argsort(x_fit)
        xx = x_fit[order]
        yy = y_pred_fit[order]
    else:
        return None, None, None

    # R^2 calcolato sui punti usati per il fit
    ss_res = float(np.sum((y_fit - y_pred_fit)**2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit))**2))
    R2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    label = f"{base_lbl}  (R²={R2:.3f})"

    # Disegno sullo stesso Axes
    (line,) = ax.plot(xx, yy, linewidth=linewidth, color=color, label=label)

    return coeffs, R2, line



