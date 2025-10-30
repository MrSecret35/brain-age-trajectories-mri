import torch
import wandb
import io
from data_service import get_dict_partecipant_mris, get_data_fromPID, pick_valid_pid_from_dict
from shift_3D_image import MRIfromDelta_opt1
from plot_image import center_crop_to_match
import io
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import wandb
from matplotlib.patches import Rectangle

#---------------------------------------------------------------------------------
# 
# Prende un singolo paziente e stampa una griglia 3x3 mostrando le diff tra aging reale e generato
#---------------------------------------------------------------------------------
def compare_patient_progression(wandb, model, dataloader, opts, tag_prefix):
    """
    Per un partecipante nel dataloader:
    - prende la prima e ultima MRI
    - genera una versione invecchiata della prima
    - visualizza base, diff reale, diff generata
    """

    # 1. Prendi un partecipante valido
    pid = pick_valid_pid_from_dict(get_dict_partecipant_mris(dataloader), min_mri=3, min_years_gap=4)
    if pid is None:
        print(f"[{tag_prefix}] Nessun paziente valido trovato.")
        return

    mri_list = get_data_fromPID(dataloader, pid)
    if len(mri_list) < 2:
        print(f"[{tag_prefix}] Paziente {pid} ha meno di 2 MRI.")
        return

    # 2. Prima e ultima MRI
    first = mri_list[0]
    last = mri_list[-1]
    img_base = first['image'].to(opts.device)
    img_target = last['image'].to(opts.device)
    age_base = first['age_label'][0].item()
    age_target = last['age_label'][0].item()
    delta = age_target - age_base


    # 3. Calcolo Img shifted
    img_fake = MRIfromDelta_opt1(model, opts, img_base, age_base,delta_age= delta )
    img_fake = center_crop_to_match(img_fake, img_base)

    # 4. Visualizzazione
    # grid = visualize_mri_with_differences(base_img=img_base,real_target_img=img_target,generated_img=img_fake,tag_prefix=tag_prefix)
    grid3x3 = visualize_pairwise_grid_3x3(
        img_base=img_base, 
        img_real=img_target, 
        img_gen=img_fake,
        brain_mask=None,   # opzionale
        slice_axis=-1,
        percentile_hi=99.5,
        percentile_lo=0.5,
        use_signed=False,                # metti True se vuoi distinguere segno in futuro
        gamma=0.8                        # <1 = più sensibile a differenze piccole
    )
    # add label to grid
    pretty_tensor = pretty_grid_tensor(grid3x3)
    print(f"[{tag_prefix}] Paziente {pid}, età: {age_base} → {age_target} shift: {delta}")
    # if writer: writer.add_images(f"{tag_prefix}/pairwise_3x3", pretty_tensor.unsqueeze(0))
    if wandb: wandb.log({f"{tag_prefix}/pairwise_3x3": wandb.Image(pretty_tensor.unsqueeze(0), caption=f"pairwise_3x3")})
    return grid3x3

@torch.no_grad()
def visualize_pairwise_grid_3x3(img_base, img_real, img_gen, 
                                brain_mask=None, slice_axis=-1, 
                                percentile_hi=99.5, percentile_lo=0.5,
                                use_signed=False, gamma=1.0, alpha=0.8):
    """
    Griglia 3x3 (A vs B) con overlay di differenze.
    Se use_signed=True usa colormap blu→bianco→rosso (bwr) su diff firmata.
    Se use_signed=False usa intensità |diff| (rosso come prima, ma continuo).
    Immagini attese shape [B=1, C=1, X, Y, Z] (float).
    Righe = [base, real, gen], Colonne = [base, real, gen].
    """
    # 1) estrai il primo canale/batch e seleziona la slice centrale
    def center_slice(x):
        x = x[0,0]
        D = x.shape[slice_axis]
        idx = D // 2
        slicer = [slice(None)] * x.ndim
        slicer[slice_axis] = idx
        return x[tuple(slicer)].float()

    A = [center_slice(img_base), center_slice(img_real), center_slice(img_gen)]

    # 2) brain mask (sulla stessa slice)
    if brain_mask is not None:
        m = center_slice(brain_mask)
        mask = (m > 0).to(torch.bool)
    else:
        mask = torch.ones_like(A[0], dtype=torch.bool)

    # 3) normalizzazione robusta per la base grigia (per display)
    def robust_minmax(x):
        flat = x[mask].flatten()
        lo = torch.quantile(flat, percentile_lo/100.0)
        hi = torch.quantile(flat, percentile_hi/100.0)
        x = (x - lo) / (hi - lo + 1e-8)
        return x.clamp(0,1)

    A_disp = [robust_minmax(a) for a in A]

    # 4) prepara differenze e raccogli valori per scaling comune
    vals = []
    for i in range(3):
        for j in range(3):
            d = (A[j] - A[i])
            vals.append((d.abs() if use_signed else d.abs())[mask])
    all_vals = torch.cat([v.flatten() for v in vals]) if vals else torch.tensor([1.0], device=A[0].device)
    p_hi = torch.quantile(all_vals, percentile_hi/100.0) + 1e-8  # per normalizzare

    # 5) colorizzazione: bwr su diff firmata, rosso continuo su |diff| se non firmata
    def overlay_bwr(base_gray, diff_signed):
        """
        diff_signed normalizzata in [-1,1] → colore bwr
        alpha controlla quanto 'pesa' il colore sul grigio.
        gamma comprime/espande la coda (|x|**gamma).
        """
        # normalizza in [-1, 1]
        s = (diff_signed / p_hi).clamp(-1, 1)
        # curva gamma su magnitudine
        mag = s.abs()
        if gamma != 1.0:
            mag = mag**gamma
        # bwr lineare: s>0 → rosso, s<0 → blu, 0 → bianco
        # costruiamo RGB: partiamo da bianco e togliamo i canali “opposti”
        r = torch.ones_like(s)
        g = torch.ones_like(s) - mag   # meno verde quando l'errore cresce
        b_pos = torch.ones_like(s) - mag  # per la parte rossa, togli blu
        b_neg = torch.ones_like(s)        # per la parte blu, mantieni blu pieno
        # selezione per segno
        b = torch.where(s >= 0, b_pos, b_neg)
        r = torch.where(s >= 0, torch.ones_like(s), torch.ones_like(s) - mag)  # per la parte blu, togli rosso
        g = g.clamp(0,1); r = r.clamp(0,1); b = b.clamp(0,1)

        color = torch.stack([r, g, b], dim=0)  # CxHxW
        base_rgb = torch.stack([base_gray, base_gray, base_gray], dim=0)
        blended = (1 - alpha*mag) * base_rgb + (alpha*mag) * color
        return blended.clamp(0,1)

    def overlay_abs_red(base_gray, diff_abs):
        # come prima ma continuo: |diff| → rosso
        w = (diff_abs / p_hi).clamp(0,1)
        if gamma != 1.0:
            w = w**gamma
        red = torch.ones_like(base_gray)
        zero = torch.zeros_like(base_gray)
        tint = torch.stack([red, zero, zero], dim=0)
        base_rgb = torch.stack([base_gray, base_gray, base_gray], dim=0)
        blended = (1 - 0.6*w) * base_rgb + (0.6*w) * tint
        return (blended * (1 - 0.3*w)).clamp(0,1)

    # 6) costruisci le 9 celle
    cells = []
    for i in range(3):
        for j in range(3):
            d = (A[j] - A[i])
            if use_signed:
                cell = overlay_bwr(A_disp[i], d)
            else:
                cell = overlay_abs_red(A_disp[i], d.abs())
            cells.append(cell.cpu())

    # 7) griglia 3x3
    grid = make_grid(torch.stack(cells), nrow=3)
    return grid  # in [0,1], CxHxW

def pretty_grid_tensor(grid_tensor):
    """Ritorna un torch.Tensor [C,H,W] 'abbellito' a partire dal tuo grid_tensor."""
    buf = io.BytesIO()
    make_pretty_table_from_grid(
        grid_tensor,
        col_labels=("Base","Real","Gen"),
        row_labels=("Base","Real","Gen"),
        cell_captions=False,              # True se vuoi testo dentro le celle
        line_color="white",
        line_alpha=0.7,
        line_width=2.0,
        outer_width=3.0,
        title="Pairwise Differences",
        out_path=buf,                      # invece di un file
        dpi=150
    )
    buf.seek(0)
    pil_img = Image.open(buf).convert("RGB")
    img_np = np.array(pil_img) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2,0,1).float()
    return img_tensor

def make_pretty_table_from_grid(
    grid_tensor,                      # CxHxW, in [0,1]
    col_labels=("Base","Real","Gen"),
    row_labels=("Base","Real","Gen"),
    cell_captions=False,              # True per scritte dentro le celle
    line_color="white",               # o "black" se sfondo chiaro
    line_alpha=0.7,
    line_width=2.0,
    outer_width=3.0,
    title="Intersezioni A × B",
    out_path="pairwise_grid_pretty.png",
    dpi=300
):
    assert grid_tensor.ndim == 3, "Atteso CxHxW"
    C, H, W = grid_tensor.shape
    img = np.moveaxis(grid_tensor.detach().cpu().numpy(), 0, -1)  # HxWxC

    # figura grande abbastanza da mantenere i pixel
    fig = plt.figure(figsize=(W/100, H/100), dpi=100)
    # ax = plt.axes([0.16, 0.12, 0.78, 0.78])  # margini per labels
    ax = plt.axes([0.14, 0.12, 0.78, 0.72])  # meno altezza -> più margine sopra
    ax.imshow(img, interpolation="nearest")
    ax.set_axis_off()

    # separatori (1/3 e 2/3)
    xs = [W/3, 2*W/3]
    ys = [H/3, 2*H/3]
    for x in xs:
        ax.plot([x, x], [0, H], lw=line_width, color=line_color, alpha=line_alpha)
    for y in ys:
        ax.plot([0, W], [y, y], lw=line_width, color=line_color, alpha=line_alpha)

    # bordo esterno
    ax.add_patch(Rectangle((0,0), W, H, fill=False,
                           lw=outer_width, edgecolor=line_color, alpha=0.9))

    # titoli colonne
    for j, txt in enumerate(col_labels):
        x = (j + 0.5) * W/3
        ax.text(x, -0.06*H, txt, ha="center", va="bottom",
                fontsize=14, weight="bold", color="black")

    # titoli righe (ruotati sul lato sinistro)
    for i, txt in enumerate(row_labels):
        y = (i + 0.5) * H/3
        ax.text(-0.02*W, y, txt, ha="right", va="center",
                rotation=90, fontsize=14, weight="bold", color="black")

    # didascalie dentro le celle
    if cell_captions:
        for i, rlab in enumerate(row_labels):
            for j, clab in enumerate(col_labels):
                x = (j + 0.5) * W/3
                y = (i + 0.86) * H/3
                ax.text(x, y, f"{rlab} × {clab}",
                        ha="center", va="center", fontsize=10, alpha=0.75, color="white")

    # titolo
    if title:
        fig.suptitle(title, fontsize=16, weight="bold", y=0.98)

    # salva in più formati se vuoi
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    # fig.savefig(out_path.replace(".png",".pdf"), dpi=dpi, bbox_inches="tight")
    # fig.savefig(out_path.replace(".png",".svg"), bbox_inches="tight")
    plt.close(fig)
    return out_path

def visualize_mri_with_differences(base_img, real_target_img, generated_img, tag_prefix):
    """
    Plotta e logga 3 immagini:
    - base MRI
    - overlay differenza con MRI reale
    - overlay differenza con MRI generata
    """
    # Calcolo differenze voxel-wise
    diff_real = (real_target_img - base_img).abs()
    diff_gen = (generated_img - base_img).abs()

    # Soglia su 90° percentile
    thresh_real = torch.quantile(diff_real, 0.9)
    thresh_gen = torch.quantile(diff_gen, 0.9)

    overlay_real = (diff_real > thresh_real).float()
    overlay_gen = (diff_gen > thresh_gen).float()

    # Slice assiale centrale (es. asse z)
    slice_idx = base_img.shape[-1] // 2
    base_slice = base_img[0, 0, :, :, slice_idx]
    real_overlay_slice = overlay_real[0, 0, :, :, slice_idx]
    gen_overlay_slice = overlay_gen[0, 0, :, :, slice_idx]

    def to_rgb(base, overlay):
        base_np = base.cpu().numpy()
        overlay_np = overlay.cpu().numpy()
        rgb = np.stack([base_np, base_np * (1 - overlay_np), base_np * (1 - overlay_np)], axis=0)
        return torch.tensor(rgb)

    img_base = to_rgb(base_slice, torch.zeros_like(real_overlay_slice))
    img_real = to_rgb(base_slice, real_overlay_slice)
    img_gen = to_rgb(base_slice, gen_overlay_slice)

    grid = make_grid(torch.stack([img_base, img_real, img_gen]), nrow=3)
    return grid


