"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 18/04/24

Generate params array for SLURM scripts
"""


if __name__ == '__main__':
    folds = [0, 1, 2, 3, 4]
    l1 = [1.0]  # reconstruction loss, should always be > 0
    l2 = [0.0, 1.0]  # infonce loss
    l3 = [0.0, 1.0]  # norm loss
    l4 = [0.0, 1.0]  # encoder consistency loss
    l5 = [0.0, 1.0]  # decoder consistency loss

    params_array = []
    for l1_param in l1:
        for l2_param in l2:
            for l3_param in l3:
                for l4_param in l4:
                    for l5_param in l5:
                        method_param = f"--l1 {l1_param} --l2 {l2_param} --l3 {l3_param} --l4 {l4_param} --l5 {l5_param}"
                        for fold in folds:
                            params_array.append(f"{method_param} --fold {fold}")

    # Add baseline
    for fold in folds:
        params_array.append(f"--l1 1.0 --l2 0.0 --l3 0.0 --l4 0.0 --l5 0.0 --fold {fold}")

    for params in params_array:
        print(params)
