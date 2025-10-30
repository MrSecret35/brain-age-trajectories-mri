import models
import torch
import matplotlib.pyplot as plt

from shift_3D_image import get_latent_representations_last_layer as get_latent_representations
from shift_3D_image import decode_from_latent_shift_last_layer as decode_from_latent_shift
from shift_3D_image import compute_latent_shift_opt1, encode_mri
#
# opt1 = option 1 = use as scaling factor y+/y
#   y+ = age after shift
#   y = age before shift
#

@torch.no_grad()
def mae_age_estimator_norm_onShift(train_loader, test_loader, ad_loader, model, opts, delta, fit_on_shift=True):
    """
    Trains and evaluates the age estimator simulator pipeline.
    Steps:
        1. Encode MRI to latent representation.
        2. Shift latent representation by delta years.
        3. Decode shifted latent to generate new MRI.
        4. Encode generated MRI to new latent.
        5. Train a regressor using shifted latent representations.
    Args:
        train_loader: DataLoader for training data.
        test_loader: DataLoader for test data.
        ad_loader: DataLoader for AD group.
        model: The neural network model.
        opts: Options/config object.
        delta: List or number of year shifts.
    Returns:
        mae_train: MAE on training set.
        mae_test: MAE on test set.
        mae_test_ad: MAE on AD test set.
        age_estimator: Trained regressor.
    """
    #1 - Enc: Ottenere la rapp latente di una MRI -> MriLS
    #2 - Modificare MriLS effettuando uno shift di delta anni -> mriLSShift
    #3 - Dec: utilizzare le mriLSShift per ottenere le generazioni mriShift
    #4 - Enc: utilizzare mriShift per ottenere le rapp latente -> mriLSShift'
    #5 - Allenare un regressore utilizzando Xtrain ||mriLSShift|| e Ytrain ||mriLSShift'||

    #----------------------------------TRAIN SET------------------------------------

    if fit_on_shift:
        mae_train, age_estimator = fit_ageEstimator_shift(model, train_loader, opts, delta)
        mae_test = test_ageEstimator(model, test_loader, opts, delta, age_estimator)
        mae_test_ad = test_ageEstimator(model, ad_loader, opts, delta, age_estimator)
    else:
        mae_train, age_estimator = fit_ageEstimator(model, train_loader, opts)
        mae_test = test_ageEstimator(model, test_loader, opts, delta, age_estimator)
        mae_test_ad = test_ageEstimator(model, ad_loader, opts, delta, age_estimator)
    
    #----------------------------------TEST SET------------------------------------
    # mae_test = test_ageEstimator(model, test_loader, opts, delta, age_estimator)
    #----------------------------------TEST SET AD------------------------------------
    # mae_test_ad = test_ageEstimator(model, ad_loader, opts, delta, age_estimator)


    #---------------------------------- RESULT ------------------------------------
    return mae_train, mae_test, mae_test_ad, age_estimator

#---------------------------------------------------------------------------------
# Function
# stampa un grafico che mostra un MAE per ogni AGE Gap
#---------------------------------------------------------------------------------
def plot_mae_on_gap(wandb, model, test_loader, ad_loader, opts, age_estimator):
    age_gaps = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    mae_est_sim_tests_list = test_every_delta(model, test_loader, opts, age_estimator, delta=age_gaps)
    mae_est_sim_ad_tests_list = test_every_delta(model, ad_loader, opts, age_estimator, delta=age_gaps)

    mae_healthy = [x[1] for x in mae_est_sim_tests_list]
    mae_ad = [x[1] for x in mae_est_sim_ad_tests_list]

    plt.figure()
    plt.plot(age_gaps, mae_healthy, label="Healthy", color="green", marker="o")
    plt.plot(age_gaps, mae_ad, label="AD", color="red", marker="o")

    plt.xlabel("Age Gap")
    plt.ylabel("MAE Test")
    plt.title("Confronto MAE su Age Gap (Healthy vs AD)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    # Log su wandb come immagine
    if wandb: wandb.log({"MAE_vs_AgeGap": wandb.Image( plt )})
    return plt

#---------------------------------------------------------------------------------
# Fit and Test Age Estimator
#---------------------------------------------------------------------------------

@torch.no_grad()
def fit_ageEstimator_shift(model,train_loader,opts,delta):
    """
    Fits the age estimator (regressor) on the shifted latent representations from the training set.
    Args:
        model: The neural network model.
        train_loader: DataLoader for training data.
        opts: Options/config object.
        delta: List of year shifts.
    Returns:
        mae_train: MAE on training set.
        age_estimator: Trained regressor.
    """
    #1 - Enc: Ottenere la rapp latente di una MRI -> mri_ls
    mri_ls, mri_age_label, _ = get_latent_representations(model, train_loader, opts)

    #2 - Modificare mri_ls effettuando uno shift di delta anni -> mri_ls_shifted
    mri_ls_shifted,mri_age_label_shifted = compute_latent_shift_opt1(mri_ls, delta, mri_age_label)

    #3 - Dec: utilizzare le mri_ls_shifted per ottenere le generazioni mri_shifted
    mri_shifted = decode_from_latent_shift(model, mri_ls_shifted, train_loader, opts)

    #4 - Enc: utilizzare mri_shifted per ottenere le rapp latente -> mri_ls_shifted_new
    mri_ls_shifted_new = encode_mri(model, mri_shifted, opts)

    #5 - Allenare un regressore utilizzando Xtrain ||mriLSShift|| e Ytrain ||mriLSShift'||
    x_train = mri_ls_shifted_new.cpu().numpy()
    y_train = mri_age_label_shifted.detach().cpu().numpy()
    y_train = mri_age_label_shifted.detach().cpu().numpy()
    
    assert x_train.shape[0] == y_train.shape[0], "Mismatch tra feature e label"

    age_estimator = models.AgeEstimator()
    mae_train = age_estimator.fit(x_train, y_train)

    return mae_train, age_estimator

@torch.no_grad()
def fit_ageEstimator(model,train_loader,opts):

    #1 - Enc: Ottenere la rapp latente di una MRI -> mri_ls
    mri_ls, mri_age_label, _ = get_latent_representations(model, train_loader, opts)

    #3 - Dec: utilizzare le mri_ls per ottenere le generazioni mri_new
    mri_new = decode_from_latent_shift(model, mri_ls, train_loader, opts)

    #4 - Enc: utilizzare mri_new per ottenere le rapp latente -> mri_ls_new
    mri_ls_new = encode_mri(model, mri_new, opts)

    #5 - Allenare un regressore utilizzando 
    x_train = mri_ls_new.cpu().numpy()
    y_train = (mri_age_label).detach().cpu().numpy()

    assert x_train.shape[0] == y_train.shape[0], "Mismatch tra feature e label"

    age_estimator = models.AgeEstimator()
    mae_train = age_estimator.fit(x_train, y_train)

    return mae_train, age_estimator

@torch.no_grad()
def test_ageEstimator(model,test_loader,opts,delta,age_estimator):
    """
    Evaluates the trained age estimator on the test set.
    Args:
        model: The neural network model.
        test_loader: DataLoader for test data.
        opts: Options/config object.
        delta: List of year shifts.
        age_estimator: Trained regressor.
    Returns:
        mae_test: MAE on test set.
    """
    #1 - Enc: Ottenere la rapp latente di una MRI -> mri_ls
    mri_ls, mri_age_label, _ = get_latent_representations(model, test_loader, opts)

    #2 - Modificare mri_ls effettuando uno shift di delta anni -> mri_ls_shifted
    mri_ls_shifted, mri_age_label_shifted = compute_latent_shift_opt1(mri_ls, delta, mri_age_label)

    #3 - Dec: utilizzare le mri_ls_shifted per ottenere le generazioni mri_shifted
    mri_shifted = decode_from_latent_shift(model, mri_ls_shifted, test_loader, opts)

    #4 - Enc: utilizzare mri_shifted per ottenere le rapp latente -> mri_ls_shifted_new
    mri_ls_shifted_new = encode_mri(model, mri_shifted, opts)

    #5 - Allenare un regressore utilizzando Xtrain ||mriLSShift|| e Ytrain ||mriLSShift'||
    x_test = mri_ls_shifted_new.cpu().numpy()
    y_test = mri_age_label_shifted.detach().cpu().numpy()

    # print(f"[TM8] x_test shape: {getattr(x_test,'shape',None)}  y_test shape: {getattr(y_test,'shape',None)}")
    assert x_test.shape[0] == y_test.shape[0], "Mismatch tra feature e label"

    mae_test = age_estimator.score(x_test, y_test)
    return mae_test

@torch.no_grad()
def test_every_delta(model,test_loader,opts,age_estimator,delta):
    """
    Evaluates the age estimator for multiple age gaps (deltas).
    Args:
        model: The neural network model.
        test_loader: DataLoader for test data.
        opts: Options/config object.
        age_estimator: Trained regressor.
        delta: List of year shifts to test.
    Returns:
        results: List of tuples (age_gap, mae_test) for each delta.
    """
    results = []
    for age_gap in delta:
        mae_test = test_ageEstimator(model, test_loader, opts, [age_gap], age_estimator)
        results.append((age_gap, mae_test)) 
        print(age_gap,mae_test)
    return results
