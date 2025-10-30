"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 25/03/24
"""

import torch.utils.data
import numpy as np
import os

from data import ADNI


class BigMRIDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None, target='all',
                 drop_duplicates=True, subset=["participant_id", "age"],
                 fold=None, train=None, val=None, n_splits=5,
                 datasets=["openbhb", "adni", "icbm", "oasis"],
                 load_followup=False):

        self.datasets = []

        if "adni" in datasets:
            print("=> Loading ADNI")
            self.adni = ADNI(
                root, transform=transform,
                target=target, drop_duplicates=drop_duplicates,
                subset=["participant_id", "Acq Date"], fold=fold,
                train=train, val=val, n_splits=n_splits,
                load_followup=load_followup
            )
            self.datasets.append(self.adni)

        self.lens = [len(x) for x in self.datasets]
        self.offsets = np.cumsum(self.lens)
        self.tot_len = sum(self.lens)
        print(f"BigMRIDataset - Read {self.tot_len} total records")

        if target != "all":
            assert len(target) == max([len(data.df.diagnosis.unique()) for data in self.datasets])

    def __len__(self):
        return self.tot_len

    def __getitem__(self, index):
        for dataset_idx, end in enumerate(self.offsets):
            if index < end:
                return self.datasets[dataset_idx][index - self.offsets[dataset_idx]]


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    from torchvision import transforms
    from torchvision.utils import make_grid

    T_train = transforms.Compose([
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    dataset = BigMRIDataset(
        os.path.join(os.path.expanduser("~"), "scratch/data/cat12vbm"),
        transform=T_train, target=["control"], drop_duplicates=True,
        subset=["participant_id", "age"], fold=0,
        train=True, val=False, n_splits=5,
        datasets=["openbhb", "adni"]
    )

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=10,
        shuffle=True, num_workers=8,
        persistent_workers=False
    )

    batch = next(iter(dataloader))
    images = batch[0]

    slice_index = 100

    print("Images.shape:", images.shape)
    images = images[:8]

    fig, ax = plt.subplots(1, 1)
    grid = make_grid(images[:, :, :, slice_index, :], nrow=4)
    img = ax.imshow(grid.permute(1, 2, 0))

    ax_index = fig.add_axes([0.01, 0.01, 0.90, 0.03])
    index_slider = Slider(
        ax=ax_index,
        label="Index",
        valmin=0,
        valmax=images.shape[3] - 1,
        valinit=slice_index
    )


    def update(val):
        slice_index = int(index_slider.val)
        img.set_data(make_grid(images[:, :, :, slice_index, :], nrow=4).permute(1, 2, 0))
        fig.canvas.draw_idle()


    index_slider.on_changed(update)

    plt.show()

