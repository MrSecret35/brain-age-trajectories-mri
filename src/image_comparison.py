import torch
import torch.nn.functional as F
import math
import numpy as np
from collections import defaultdict

from data_service import get_data_fromPID, get_dict_partecipant_mris
from shift_3D_image import MRIfromDelta_opt1


# ========== Utils per metriche ==========
def gm_mask(x, thr=0.1):
    """Crea una mask binaria per la GM se x è GM-like (0..1)."""
    return (x > thr).float()

def mae3d(x, y, mask=None):
    if mask is not None:
        x, y = x*mask, y*mask
        denom = mask.sum().clamp_min(1)
    else:
        denom = x.numel()
    return ((x - y).abs().sum() / denom).item()

def rmse3d(x, y, mask=None):
    if mask is not None:
        x, y = x*mask, y*mask
        denom = mask.sum().clamp_min(1)
    else:
        denom = x.numel()
    return torch.sqrt(((x - y)**2).sum() / denom).item()

def psnr3d(x, y, data_range=None, mask=None):
    mse = rmse3d(x, y, mask=mask)**2
    if data_range is None:
        mx = max(x.max().item(), y.max().item())
        mn = min(x.min().item(), y.min().item())
        data_range = max(mx - mn, 1e-6)
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(max(mse, 1e-12))

def center_crop_to_match(source, target):
    """
    Croppa il tensor `source` per farlo combaciare spazialmente con `target`.
    Assume shape [N, C, D, H, W].
    """
    _, _, d_s, h_s, w_s = source.shape
    _, _, d_t, h_t, w_t = target.shape

    d_start = (d_s - d_t) // 2
    h_start = (h_s - h_t) // 2
    w_start = (w_s - w_t) // 2

    return source[:, :, d_start:d_start+d_t, h_start:h_start+h_t, w_start:w_start+w_t]

# ===== SSIM 3D =====
def _gaussian_1d(kernel_size, sigma, device):
    coords = torch.arange(kernel_size, device=device) - (kernel_size - 1)/2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()

def _gaussian_3d_kernel(window_size, sigma, device):
    g1 = _gaussian_1d(window_size, sigma, device)
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]
    return g3.unsqueeze(0).unsqueeze(0)  # [1,1,k,k,k]

def ssim3d(x, y, window_size=11, sigma=1.5, data_range=None, eps=1e-8):
    assert x.shape == y.shape and x.dim() == 5 and x.size(1) == 1
    N = x.shape[0]
    device = x.device
    if data_range is None:
        mx = torch.max(x.reshape(N, -1), dim=1).values
        mn = torch.min(x.reshape(N, -1), dim=1).values
        data_range = (mx - mn).clamp_min(1e-6).view(N,1,1,1,1)
    else:
        data_range = torch.tensor(data_range, device=device).view(1,1,1,1,1)

    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range)**2
    C2 = (K2 * data_range)**2

    k = _gaussian_3d_kernel(window_size, sigma, device)
    pad = window_size // 2

    mu_x = F.conv3d(x, k, padding=pad)
    mu_y = F.conv3d(y, k, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x*mu_x, mu_y*mu_y, mu_x*mu_y

    sigma_x2 = F.conv3d(x*x, k, padding=pad) - mu_x2
    sigma_y2 = F.conv3d(y*y, k, padding=pad) - mu_y2
    sigma_xy = F.conv3d(x*y, k, padding=pad) - mu_xy

    num = (2*mu_xy + C1) * (2*sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map = num / (den + eps)
    return ssim_map.mean().item()

# ===== Funzione principale =====
def compute_all_metrics(x_real, x_gen, mask=None):
    """
    x_real, x_gen: torch.Tensor [1,1,D,H,W]
    mask: torch.Tensor [1,1,D,H,W] opzionale
    """
    metrics = {}

    # --- metriche globali ---
    metrics["MAE_global"]  = mae3d(x_real, x_gen)
    metrics["RMSE_global"] = rmse3d(x_real, x_gen)
    metrics["PSNR_global"] = psnr3d(x_real, x_gen)
    metrics["SSIM_global"] = ssim3d(x_real, x_gen)

    # --- metriche in mask (se fornita) ---
    if mask is not None:
        metrics["MAE_mask"]  = mae3d(x_real, x_gen, mask=mask)
        metrics["RMSE_mask"] = rmse3d(x_real, x_gen, mask=mask)
        metrics["PSNR_mask"] = psnr3d(x_real, x_gen, mask=mask)
        metrics["SSIM_mask"] = ssim3d(x_real*mask, x_gen*mask)

    return metrics

@torch.no_grad()
def evaluate_longitudinal_reconstruction_metrics(test_loader,model,opts):
    """
    Per ogni paziente in test_loader:
      - usa la prima MRI come baseline,
      - per ciascuna MRI futura genera la MRI con MRIfromDelta_opt1,
      - calcola MAE/RMSE/PSNR/SSIM 
      - ritorna una lista di dict “row” per ogni coppia baseline→follow-up.

    Output: list[dict] con chiavi:
      pid, pair_index, age_base, age_target, gap_years, 
      MAE_global, RMSE_global, PSNR_global, SSIM_global,
    """
    # mappa longitudinale: pid → scans ordinate per età
    longi = get_dict_partecipant_mris(test_loader)  # 

    rows = []
    for pid in longi.keys():
        scans = get_data_fromPID(test_loader, pid)  # lista di dict con 'image','age_label', ... 
        if not scans or len(scans) < 2:
            continue

        base = scans[0]
        x0 = base['image'].to(opts.device)    # [1,1,D,H,W]
        a0 = float(base['age_label'][0])

        for t_idx, follow in enumerate(scans[1:], start=1):
            xt = follow['image'].to(opts.device)   # [1,1,D,H,W]
            at = float(follow['age_label'][0])
            delta_years = at - a0
            if delta_years <= 0:
                continue

            # genera MRI al tempo t dalla baseline
            xgen = MRIfromDelta_opt1(model, opts, x0, a0, delta_age=delta_years)  # 
            xgen = center_crop_to_match(xgen, xt)                                 # 

            # calcola tutte le metriche
            mets = compute_all_metrics(xt, xgen)

            row = {
                "pid": int(pid),
                "pair_index": t_idx,
                "age_base": a0,
                "age_target": at,
                "gap_years": delta_years,
            }
            row.update(mets)
            rows.append(row)

    return rows

@torch.no_grad()
def evaluate_longitudinal_reconstruction_metrics_modeGEN(test_loader,model,opts):
    """
    Per ogni paziente in test_loader:
      - usa la prima MRI come baseline,
      - per ciascuna MRI futura genera la MRI con MRIfromDelta_opt1,
      - calcola MAE/RMSE/PSNR/SSIM 
      - ritorna una lista di dict “row” per ogni coppia baseline→follow-up.

    Output: list[dict] con chiavi:
      pid, pair_index, age_base, age_target, gap_years, 
      MAE_global, RMSE_global, PSNR_global, SSIM_global,
    """
    # mappa longitudinale: pid → scans ordinate per età
    longi = get_dict_partecipant_mris(test_loader)  

    results = []
    for pid in longi.keys():
        scans = get_data_fromPID(test_loader, pid)  # lista di dict con 'image','age_label', ... 
        if not scans or len(scans) < 2:
            continue

        base = scans[0]
        x0 = base['image'].to(opts.device)    # [1,1,D,H,W]
        a0 = float(base['age_label'][0])
        # scorri tutte le coppie consecutive e non (t_i, t_j)
        for i, base in enumerate(scans[:-1]):
            x_i = base['image'].to(opts.device)
            a_i = float(base['age_label'][0])

            for j, follow in enumerate(scans[i+1:], start=i+1):
                x_j = follow['image'].to(opts.device)
                a_j = float(follow['age_label'][0])
                delta_years = a_j - a_i

                # genera MRI al tempo t_j partendo da t_i
                x_gen = MRIfromDelta_opt1(model, opts, x_i, a_i, delta_age=delta_years)
                x_gen = center_crop_to_match(x_gen, x_j)

                # calcola metriche di ricostruzione
                mets = compute_all_metrics(x_j, x_gen)

                # salva record
                row = {
                    "pid": int(pid),
                    "from_index": i,
                    "to_index": j,
                    "age_from": a_i,
                    "age_to": a_j,
                    "gap_years": delta_years,

                }
                row.update(mets)
                results.append(row)

    return results 


def mean_of_metrics(rows):
    """
    rows: lista di dict con chiavi:
      'MAE_global', 'RMSE_global', 'PSNR_global', 'SSIM_global'
    Ritorna: tuple (MAE_mean, RMSE_mean, PSNR_mean, SSIM_mean)
    """
    mae_vals  = [r["MAE_global"]  for r in rows if not np.isnan(r["MAE_global"])]
    rmse_vals = [r["RMSE_global"] for r in rows if not np.isnan(r["RMSE_global"])]
    psnr_vals = [r["PSNR_global"] for r in rows if not np.isnan(r["PSNR_global"])]
    ssim_vals = [r["SSIM_global"] for r in rows if not np.isnan(r["SSIM_global"])]

    m1 = float(np.mean(mae_vals))  if mae_vals else float('nan')
    m2 = float(np.mean(rmse_vals)) if rmse_vals else float('nan')
    m3 = float(np.mean(psnr_vals)) if psnr_vals else float('nan')
    m4 = float(np.mean(ssim_vals)) if ssim_vals else float('nan')

    return m1, m2, m3, m4

def mean_metrics_per_gap(rows, bin_years=0.5):
    """
    Raggruppa per gap_years (arrotondati a bin_years) e calcola la media di
    MAE_global, RMSE_global, PSNR_global, SSIM_global.

    Ritorna:
      mae_list, rmse_list, psnr_list, ssim_list
    dove ciascuno è una lista di tuple (media, gap_bin) ordinata per gap_bin.
    """
    bins = defaultdict(lambda: {"mae": [], "rmse": [], "psnr": [], "ssim": []})

    for r in rows:
        gap = r["gap_years"]
        b = bin_years * round(gap / bin_years)
        bins[b]["mae"].append(r["MAE_global"])
        bins[b]["rmse"].append(r["RMSE_global"])
        bins[b]["psnr"].append(r["PSNR_global"])
        bins[b]["ssim"].append(r["SSIM_global"])

    mae_list, rmse_list, psnr_list, ssim_list = [], [], [], []

    for b in sorted(bins.keys()):
        mae_list.append( (float(np.mean(bins[b]["mae"])), b) )
        rmse_list.append((float(np.mean(bins[b]["rmse"])), b))
        psnr_list.append((float(np.mean(bins[b]["psnr"])), b))
        ssim_list.append((float(np.mean(bins[b]["ssim"])), b))

    return mae_list, rmse_list, psnr_list, ssim_list

@torch.no_grad()
def compute_mean_diff_volumes_longitudinal(test_loader, model, opts, brain_mask=None,age=None, delta_age=None, gap=None, delta_gap=None):
    """
    Calcola i tre volumi medi voxel-wise su tutto il dataset longitudinale:
      - mean_diff01   = media(|x0 - xt|)         --> "invecchiamento reale medio"
      - mean_diff0gen = media(|x0 - xgen|)       --> "come il modello immagina"
      - mean_diff1gen = media(|xt - xgen|)       --> "errore medio del modello"

    Args:
        test_loader: dataloader (come in evaluate_longitudinal_reconstruction_metrics)
        model: rete già su opts.device
        opts: opzioni (serve .device)
        brain_mask: opzionale [1,1,D,H,W] torch.bool per limitare ai voxel cerebrali

    Returns:
        mean_diff01, mean_diff0gen, mean_diff1gen  [D,H,W] float32 cpu
    """
    model.eval()

    longi = get_dict_partecipant_mris(test_loader)

    sum01   = None
    sum0gen = None
    sum1gen = None
    count   = None

    for pid, scans in longi.items():
        scans = get_data_fromPID(test_loader, pid)
        if not scans or len(scans) < 2:
            continue

        base = scans[0]
        x0 = base['image'].to(opts.device)        # [1,1,D,H,W]
        a0 = float(base['age_label'][0])

        for follow in scans[1:]:
            xt = follow['image'].to(opts.device)  # [1,1,D,H,W]
            at = float(follow['age_label'][0])
            delta_years = at - a0
            if delta_years <= 0:
                continue
            
            # === FILTRI AGGIUNTI ===
            if age is not None and delta_age is not None:
                if not (age - delta_age <= a0 <= age + delta_age):
                    continue
            
            if gap is not None and delta_gap is not None:
                if not (gap - delta_gap <= delta_years <= gap + delta_gap):
                    continue
            # genera MRI al tempo t dalla baseline
            xgen = MRIfromDelta_opt1(model, opts, x0, a0, delta_age=delta_years)
            xgen = center_crop_to_match(xgen, xt)

            # differenze voxel-wise
            d01   = (x0 - xt).abs()[0,0]    # [D,H,W]
            d0gen = (x0 - xgen).abs()[0,0]
            d1gen = (xt - xgen).abs()[0,0]

            if sum01 is None:
                shape = d01.shape
                sum01   = torch.zeros_like(d01, dtype=torch.float64, device=opts.device)
                sum0gen = torch.zeros_like(d01, dtype=torch.float64, device=opts.device)
                sum1gen = torch.zeros_like(d01, dtype=torch.float64, device=opts.device)
                count   = torch.zeros_like(d01, dtype=torch.float64, device=opts.device)

            if brain_mask is not None:
                M = brain_mask[0,0].to(opts.device).bool()
            else:
                M = torch.ones_like(d01, dtype=torch.bool, device=opts.device)

            sum01[M]   += d01[M]
            sum0gen[M] += d0gen[M]
            sum1gen[M] += d1gen[M]
            count[M]   += 1.0

    mean01   = (sum01   / (count + 1e-8)).float().cpu()
    mean0gen = (sum0gen / (count + 1e-8)).float().cpu()
    mean1gen = (sum1gen / (count + 1e-8)).float().cpu()

    return mean01, mean0gen, mean1gen
