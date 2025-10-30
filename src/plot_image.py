import matplotlib.pyplot as plt
import wandb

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

#---------------------------------------------------------------------------------
# Function
# plot graph
#---------------------------------------------------------------------------------
def plot_graph_double_value(wandb, opts, listY_1, listY_2, listX, xLabel="Epochs", yLabel="Value", title="Comparison Graph", color_1="green", color_2="red"):
    plt.rcParams.update({
        "font.size": 14,        # base per tutto
        "axes.titlesize": 11,   # titolo grafico
        "axes.labelsize": 15,   # etichette assi
    })
    plt.figure()
    plt.plot(listX, listY_1, label="Healthy", color="green", marker="o")
    plt.plot(listX, listY_2, label="AD", color="red", marker="o")

    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    # plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    wandb.log({title: wandb.Image(plt)})
    plt.close()


