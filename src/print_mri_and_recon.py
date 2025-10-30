import torch
import wandb

from shift_3D_image import MRIfromDelta_opt1

#---------------------------------------------------------------------------------
# Function
# Stampa tutte le scan di un paziente e le sue ricostruzioni
#---------------------------------------------------------------------------------
@torch.no_grad()
def print_MRI_and_recostructedMRI(wandb,model,test_image_0, test_list_mri, test_age_0, opts, tag_prefix="05"):
    print(f"image shape: {test_image_0.shape}, age: {test_age_0}")
    test_image_0= test_image_0[0:1]
    print("età mri 0: ", test_age_0)
    wandb.log({f"{tag_prefix}/image t0": wandb.Image(test_image_0[0:1][:8, :, :, :, 47], caption=f"image t0")})

    print(f"image shape: {test_image_0.shape}, age: {test_age_0}")
    reconstructed = model(test_image_0)
    print(f"image rec shape: {reconstructed.shape}, age: {test_age_0}")
    print("Reconstructed stats:", reconstructed.mean(), reconstructed.min(), reconstructed.max())
    # writer.add_images(
    #     "05/reconstructed",
    #     reconstructed[:8, :, :, :, 47],
    #     0
    # )
    wandb.log({f"{tag_prefix}/reconstructed": wandb.Image(reconstructed[:8, :, :, :, 47], caption=f"reconstructed")})

    for i in range(1, len(test_list_mri)):
        test_image = test_list_mri[i]['image'][0:1].to(opts.device)
        test_age = test_list_mri[i]['age_label'][0].item()
        age_gap = test_age-test_age_0
        # print("Età nuova MRI",test_age)
        # print("Age gap",age_gap)
        # writer.add_images(
        #     f"05/image_{age_gap}",
        #     test_image[:, :, :, :, 47],
        #     0
        # )
        wandb.log({f"{tag_prefix}/image_{i}_{age_gap}": wandb.Image(test_image[:, :, :, :, 47], caption=f"image_{age_gap}")})
        reconstructed_i = MRIfromDelta_opt1(model, opts, test_image_0, test_age_0, delta_age= age_gap)
        print(f"Reconstructed {age_gap} stats:", reconstructed_i.mean(), reconstructed_i.min(), reconstructed_i.max())
        # writer.add_images(
        #     f"05/reconstructed_{age_gap}",
        #     reconstructed_i[:8, :, :, :, 47],
        #     0
        # )
        wandb.log({f"{tag_prefix}/reconstructed_{i}_{age_gap}": wandb.Image(reconstructed_i[:8, :, :, :, 47], caption=f"reconstructed_{age_gap}")})
