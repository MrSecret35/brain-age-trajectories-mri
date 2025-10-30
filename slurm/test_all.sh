for l2 in 0.0 1.0; do
  for l3 in 0.0 1.0; do
    for l4 in 0.0 1.0; do
      for l5 in 0.0 1.0; do
        sbatch slurm/run_unet_test.sh src/test_unet.py output/bigmri_models/1_unet_resnet18_adam_tf_none_lambdas1.0_${l2}_${l3}_${l4}_${l5}_temp0.1_eps0.0_views1_k1_lr0.0001_step_step100_rate0.1_wd5e-05_bsz10_trainall_False_fold*_splits5_trial0/weights.pth
        # sbatch slurm/run_unet_test.sh src/test_unet_recon.py output/bigmri_models/1_unet_resnet18_adam_tf_none_lambdas1.0_${l2}_${l3}_${l4}_${l5}_temp0.1_eps0.0_views1_k1_lr0.0001_step_step100_rate0.1_wd5e-05_bsz10_trainall_False_fold*_splits5_trial0/weights.pth
      done
    done
  done
done