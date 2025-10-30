import matplotlib.pyplot as plt
import numpy as np
import wandb

from image_comparison import evaluate_longitudinal_reconstruction_metrics, mean_of_metrics, mean_metrics_per_gap
from image_comparison import evaluate_longitudinal_reconstruction_metrics_modeGEN
from plot_image import plot_graph_double_value

#---------------------------------------------------------------------------------
# Function
# Stampa le metriche di contronto per le ricostruzioni
#---------------------------------------------------------------------------------

def return_mean_metrics_two_loaders( model, opts, loader):
    # 1) valuta i due loader
    rows_test = evaluate_longitudinal_reconstruction_metrics(loader, model, opts)

    # 2) medie globali
    mae, rmse, psnr, ssim = mean_of_metrics(rows_test)
    return mae, rmse, psnr, ssim

def log_mean_metrics_two_loaders_vs_ageGap(wandb, model, opts, test_loader, ad_loader, title_prefix="Global Means"):
    """
    Calcola le medie globali delle metriche su test_loader e ad_loader e
    logga 4 grafici (uno per metrica) su Weights & Biases:
      - test (verde)
      - AD   (rosso)
    """
    # helper per plottare una barra doppia (test vs AD)
    def _bar2(wandb, title_prefix, metric_name, v_test, v_ad, ylabel=None):
        plt.figure()
        xs = ["test", "AD"]
        ys = [v_test, v_ad]
        colors = ["green", "red"]
        plt.bar(xs, ys, color=colors)
        plt.title(f"{title_prefix}: {metric_name}")
        plt.ylabel(ylabel or metric_name)
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        wandb.log({f"{title_prefix}/{metric_name}": wandb.Image(plt)})
        plt.close()

    # 1) valuta i due loader
    rows_test = evaluate_longitudinal_reconstruction_metrics_modeGEN(test_loader, model, opts)
    rows_ad   = evaluate_longitudinal_reconstruction_metrics_modeGEN(ad_loader, model, opts)

    rows_test = [r for r in rows_test if r["gap_years"] <= 8]
    rows_ad   = [r for r in rows_ad   if r["gap_years"] <= 8]

    # 2) medie globali
    t_mae, t_rmse, t_psnr, t_ssim = mean_of_metrics(rows_test)
    a_mae, a_rmse, a_psnr, a_ssim = mean_of_metrics(rows_ad)

    # 3) 4 grafici (uno per metrica)
    _bar2(wandb, "Global Means", "MAE (global)",  t_mae,  a_mae,  ylabel="MAE")
    _bar2(wandb, "Global Means", "RMSE (global)", t_rmse, a_rmse, ylabel="RMSE")
    _bar2(wandb, "Global Means", "PSNR (global)", t_psnr, a_psnr, ylabel="PSNR (dB)")
    _bar2(wandb, "Global Means", "SSIM (global)", t_ssim, a_ssim, ylabel="SSIM")

    # opzionale: loggare anche i valori numerici come summary
    # wandb.log({
    #     f"{title_prefix}/values": {
    #         "test/MAE": t_mae, "AD/MAE": a_mae,
    #         "test/RMSE": t_rmse, "AD/RMSE": a_rmse,
    #         "test/PSNR": t_psnr, "AD/PSNR": a_psnr,
    #         "test/SSIM": t_ssim, "AD/SSIM": a_ssim
    #     }
    # })

    # ritorno i valori nel caso servano
    return (t_mae, t_rmse, t_psnr, t_ssim), (a_mae, a_rmse, a_psnr, a_ssim)

def log_gapwise_metrics_two_loaders(wandb, model, opts, test_loader, ad_loader,bin_years=0.5, title_prefix="Per-Gap Means"):
    """
    Plotta 4 grafici orizzontali (barh) per metrica (MAE, RMSE, PSNR, SSIM),
    con asse Y = gap (binnato), asse X = valore medio,
    e due serie: test (verde) vs AD (rosso).

    Ritorna un dict con i dati aggregati per eventuale salvataggio.
    """

    # 1) Calcola le righe di valutazione per i due loader
    rows_test = evaluate_longitudinal_reconstruction_metrics_modeGEN(test_loader, model, opts)
    rows_ad   = evaluate_longitudinal_reconstruction_metrics_modeGEN(ad_loader,   model, opts)
    
    # 2) Medie per gap (binnato)
    mae_t, rmse_t, psnr_t, ssim_t = mean_metrics_per_gap(rows_test, bin_years=bin_years)
    mae_a, rmse_a, psnr_a, ssim_a = mean_metrics_per_gap(rows_ad,   bin_years=bin_years)

    # 3) Allinea i gap tra test e AD (unione dei bin)
    def _to_map(lst):  # [(mean, gap)] -> {gap: mean}
        return {gap: val for (val, gap) in lst}

    M_t, R_t, P_t, S_t = map(_to_map, (mae_t, rmse_t, psnr_t, ssim_t))
    M_a, R_a, P_a, S_a = map(_to_map, (mae_a, rmse_a, psnr_a, ssim_a))

    all_gaps = sorted(set(M_t.keys()) | set(M_a.keys()) |
                      set(R_t.keys()) | set(R_a.keys()) |
                      set(P_t.keys()) | set(P_a.keys()) |
                      set(S_t.keys()) | set(S_a.keys()))

    def _aligned_vals(m_test, m_ad, gaps):
        v_test = [m_test.get(g, np.nan) for g in gaps]
        v_ad   = [m_ad.get(g,   np.nan) for g in gaps]
        return v_test, v_ad

    mae_test, mae_ad = _aligned_vals(M_t, M_a, all_gaps)
    rmse_test, rmse_ad = _aligned_vals(R_t, R_a, all_gaps)
    psnr_test, psnr_ad = _aligned_vals(P_t, P_a, all_gaps)
    ssim_test, ssim_ad = _aligned_vals(S_t, S_a, all_gaps)

    # 5) Quattro grafici (uno per metrica)

    plot_graph_double_value(wandb,opts,mae_test,mae_ad,all_gaps,xLabel="Age Gap",yLabel="MAE",title=f"{title_prefix}/Confronto MAE ricostruzione su Age Gap (Healthy vs AD)",color_1="green",color_2="red")
    plot_graph_double_value(wandb,opts,rmse_test,rmse_ad,all_gaps,xLabel="Age Gap",yLabel="RMSE",title=f"{title_prefix}/Confronto RMSE ricostruzione su Age Gap (Healthy vs AD)",color_1="green",color_2="red")
    plot_graph_double_value(wandb,opts,psnr_test,psnr_ad,all_gaps,xLabel="Age Gap",yLabel="PSNR",title=f"{title_prefix}/Confronto PSNR ricostruzione su Age Gap (Healthy vs AD)",color_1="green",color_2="red")
    plot_graph_double_value(wandb,opts,ssim_test,ssim_ad,all_gaps,xLabel="Age Gap",yLabel="SSIM",title=f"{title_prefix}/Confronto SSIM ricostruzione su Age Gap (Healthy vs AD)",color_1="green",color_2="red")
    
    # 7) Ritorna i dati, se servono
    return {
        "gaps": all_gaps,
        "MAE":  {"test": mae_test,  "AD": mae_ad},
        "RMSE": {"test": rmse_test, "AD": rmse_ad},
        "PSNR": {"test": psnr_test, "AD": psnr_ad},
        "SSIM": {"test": ssim_test, "AD": ssim_ad},
    }
