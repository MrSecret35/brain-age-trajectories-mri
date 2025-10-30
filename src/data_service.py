import torch
import torch.utils.data
import torch.utils.tensorboard
from torchvision import transforms

import losses
import models
from data.adni import ADNI
from data import BigMRIDataset
from data.transforms import Crop, Pad, Cutout
from util import MAE, NViewTransform
from collections import defaultdict


def get_transforms(opts):
    """
    Returns the data augmentation and normalization transforms for training and testing.
    Args:
        opts: Options object containing configuration parameters.
    Returns:
        T_train: Transform for training data.
        T_test: Transform for test/validation data.
    """
    if opts.tf == 'none':
        aug = transforms.Lambda(lambda x: x)

    elif opts.tf == 'crop':
        aug = transforms.Compose([
            Crop((1, 121, 128, 121), type="random"),
            Pad((1, 128, 128, 128))
        ])

    elif opts.tf == 'cutout':
        aug = Cutout(patch_size=[1, 32, 32, 32], probability=0.5)

    elif opts.tf == 'all':
        aug = transforms.Compose([
            Cutout(patch_size=[1, 32, 32, 32], probability=0.5),
            Crop((1, 121, 128, 121), type="random"),
            Pad((1, 128, 128, 128))
        ])

    T_train = transforms.Compose([
        aug,
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    T_test = transforms.Compose([
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    return T_train, T_test

def load_optimizer(model, opts):
    """
    Initializes and returns the optimizer for the model.
    Args:
        model: The neural network model.
        opts: Options object containing optimizer settings.
    Returns:
        optimizer: The initialized optimizer.
    """
    if opts.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=opts.lr,
            momentum=opts.momentum,
            weight_decay=opts.weight_decay
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=opts.lr,
            weight_decay=opts.weight_decay
        )

    return optimizer

def load_data(opts, val=False, nview=True, load_followup=False, shuffle_train=True):
    """
    Loads and returns the train, test, and optionally validation DataLoaders.
    Args:
        opts: Options object with data and loader settings.
        val (bool): Whether to also return a validation loader.
        nview (bool): Whether to use NViewTransform for data augmentation.
        load_followup (bool): Whether to load follow-up scans.
        shuffle_train (bool): Whether to shuffle the training data.
    Returns:
        train_loader: DataLoader for training data.
        test_loader: DataLoader for test data.
        val_loader (optional): DataLoader for validation data (if val=True).
    """
    T_train, T_test = get_transforms(opts)

    if nview:
        T_train = NViewTransform(T_train, opts.n_views)

    train_dataset = BigMRIDataset(opts.data_dir, transform=T_train, target=["control"], drop_duplicates=True,
                                  subset=["participant_id", "age"], fold=opts.fold,
                                  train=True, val=False, n_splits=opts.n_splits,
                                  datasets=opts.datasets, load_followup=load_followup)

    if val:
        val_dataset = BigMRIDataset(opts.data_dir, transform=T_test, target=["control"], drop_duplicates=True,
                                    subset=["participant_id", "age"], fold=opts.fold,
                                    train=True, val=True, n_splits=opts.n_splits,
                                    datasets=opts.datasets, load_followup=load_followup)

    test_dataset = BigMRIDataset(opts.data_dir, transform=T_test, target=["control"], drop_duplicates=True,
                                 subset=["participant_id", "age"], fold=opts.fold,
                                 train=False, n_splits=opts.n_splits,
                                 datasets=opts.datasets, load_followup=load_followup)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opts.batch_size,
                                               shuffle=shuffle_train, num_workers=8, persistent_workers=False)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opts.batch_size, shuffle=False,
                                              num_workers=8, persistent_workers=True)

    if val:
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=opts.batch_size, shuffle=False,
                                                num_workers=8, persistent_workers=True)
        return train_loader, val_loader, test_loader

    return train_loader, test_loader

def load_data_target(opts, val=False, nview=True, load_followup=False, shuffle_train=True,target=None):
    """
    Loads and returns a DataLoader for a specific target group (e.g., AD, control).
    Args:
        opts: Options object with data and loader settings.
        val (bool): Whether to also return a validation loader.
        nview (bool): Whether to use NViewTransform for data augmentation.
        load_followup (bool): Whether to load follow-up scans.
        shuffle_train (bool): Whether to shuffle the data.
        target (str): Target group label (e.g., "AD", "control").
    Returns:
        loader: DataLoader for the specified target group.
    """
    T_train, T_test = get_transforms(opts)

    if nview:
        T_train = NViewTransform(T_train, opts.n_views)

    dataset = BigMRIDataset(opts.data_dir, transform=T_train, target=[target], drop_duplicates=True,
                                  subset=["participant_id", "age"], fold=opts.fold,
                                  train=False, val=False, n_splits=opts.n_splits,
                                  datasets=opts.datasets, load_followup=load_followup)

    loader = torch.utils.data.DataLoader(dataset, batch_size=opts.batch_size, shuffle=False,
                                              num_workers=8, persistent_workers=True)

    return loader

def dataset_ADNI_diagnosis(opts):
    """
    Returns the valid values for the 'Diagnosis' column in the ADNI dataset.
    Args:
        opts: Options object with data settings.
    Returns:
        np.ndarray: Array of unique diagnosis labels (e.g., 'AD', 'CN', 'MCI').
    """
    adni = ADNI(
        root=opts.data_dir,
        drop_duplicates=False,
        subset=["participant_id", "age"],
        fold=opts.fold,
        train=True,
        val=False,
        n_splits=opts.n_splits
    )

    # La funzione read_data ritorna X, df → salvalo
    _, df = adni.read_data(opts.data_dir, drop_duplicates=False,
                        subset=["participant_id", "age"],
                        fold=opts.fold, train=True, val=False,
                        n_splits=opts.n_splits)

    return(df['diagnosis'].unique())

def get_dict_partecipant_mris(dataloader):
    """
    Creates a dictionary mapping each participant_id to a list of tuples (age, global index).
    Each tuple represents an MRI scan and its global index in the dataloader.
    Args:
        dataloader (torch.utils.data.DataLoader): DataLoader containing images and ages.
    Returns:
        dict: {participant_id: [(age, global_index), ...]}, sorted by age for each participant.
    """
    patients_dict = defaultdict(list)
    global_idx = 0

    for batch_idx, (images, age_labels, _, participant_ids, _, _) in enumerate(dataloader):
        for idx in range(len(participant_ids)):
            pid = int(participant_ids[idx].flatten()[0].item())
            age = float(age_labels[idx].flatten()[0].item())
            
            patients_dict[pid].append((age, global_idx))
            global_idx += 1

    longitudinal = {
        pid: sorted(items, key=lambda x: x[0])  # ordina per età
        for pid, items in patients_dict.items()
    }
    return longitudinal

def print_dict(dict):
    for pid, scans in dict.items():
        print(f"Patient {pid} : {scans}")

def get_data_fromPID(dataloader, pid):
    """
    Extracts all data for a given participant_id (pid) from the dataloader.
    Args:
        dataloader (torch.utils.data.DataLoader): DataLoader containing images and ages.
        pid (int): The participant_id to look up.
    Returns:
        list: List of dictionaries with matching images, ages, and participant_ids.
    """
    results = []

    for _, (images, age_labels, _, participant_ids, _, _) in enumerate(dataloader):
        for i in range(len(participant_ids)):
            current_pid = int(participant_ids[i].flatten()[0].item())
            if current_pid == pid:
                results.append({
                    'image': images[i],
                    'age_label': age_labels[i],
                    'pid': participant_ids[i]
                })
    results.sort(key=lambda x: x['age_label'][0].item())
    return results

def pick_valid_pid_from_dict(patients_dict, min_mri=2, min_years_gap=2):
    """
    Selects a valid participant_id from the patients_dict based on minimum MRI count and years gap.
    Args:
        patients_dict (dict): {pid: [(age, idx), ...]}.
        min_mri (int): Minimum number of MRI scans required.
        min_years_gap (int/float): Minimum difference in years between first and last MRI.
    Returns:
        int or None: A valid participant_id, or None if not found.
    """
    valid_pids = []
    for pid, items in patients_dict.items():
        ages = [age for age, _ in items]
        if len(ages) >= min_mri:
            age_min, age_max = min(ages), max(ages)
            if (age_max - age_min) >= min_years_gap:
                valid_pids.append(pid)

    if not valid_pids:
        print("❌ Nessun PID valido trovato!")
        return None

    return valid_pids[0]


def pick_valid_pids_from_dict(patients_dict, min_mri=2, min_years_gap=2):
    """
    Selects a valid participant_id from the patients_dict based on minimum MRI count and years gap.
    Args:
        patients_dict (dict): {pid: [(age, idx), ...]}.
        min_mri (int): Minimum number of MRI scans required.
        min_years_gap (int/float): Minimum difference in years between first and last MRI.
    Returns:
        int or None: A valid participant_id, or None if not found.
    """
    valid_pids = []
    for pid, items in patients_dict.items():
        ages = [age for age, _ in items]
        if len(ages) >= min_mri:
            age_min, age_max = min(ages), max(ages)
            if (age_max - age_min) >= min_years_gap:
                valid_pids.append(pid)

    if not valid_pids:
        print("❌ Nessun PID valido trovato!")
        return None

    return valid_pids[0]

def get_filtered_dataloader(opts, min_age, max_age,train=False, load_followup=False):
    T_train, T_test = get_transforms(opts)

    dataset = BigMRIDataset(opts.data_dir, transform=T_test, target=["control"], drop_duplicates=True,
                             subset=["participant_id", "age"], fold=opts.fold,
                             train=False, n_splits=opts.n_splits,
                             datasets=opts.datasets, load_followup=load_followup)
    
    # Filtra gli indici con una list comprehension
    filtered_indices = [
        i for i in range(len(dataset))
        if min_age <= (dataset[i][1].item() if isinstance(dataset[i][1], torch.Tensor) else dataset[i][1]) <= max_age
    ]
    
    filtered_dataset = torch.utils.data.Subset(dataset, filtered_indices)


    filtered_loader = torch.utils.data.DataLoader(filtered_dataset, batch_size=opts.batch_size, shuffle=False,
                                              num_workers=8, persistent_workers=True)

    return filtered_loader

