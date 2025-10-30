# Caricare i propi file nel percorso hssh
rsync -avz <percorso locale> <user>@hssh1.di.unito.it:<percorso server>
# se si hanno problemi con i permessi: dare i permessi a tutto e poi caricare
sudo chmod -R 777 src/


#rimuvere i service inutilizzati
docker service rm <user>-k(nome servizio)
# posizionarsi in percorso server
# se necessario dare i permessi di build
chmod +x build.sh
# build
./build.sh
# avviare
submit --name k --gpus 1 eidos-service.di.unito.it/gmecca/aging-trajectories:latest main_unet.py --data_dir=/shared/neuroimaging/cat12vbm --batch_size=8 --save_dir=/scratch/aging-trajectories-mri/output/fold0_300e --save_regressor_dir=/scratch/aging-trajectories-mri/output/ --l1 1 --l2 1 --l3 1 --l4 1 --l5 1 --amp=true --epochs 300 --fold 0 --just_test=true
# --data_dir= dove prendere il dataset
# --save_dir= dove salvare il modello
# --save_regressor_dir= dove salvare/é salvato il regresosre Immagine3d--Age (andrá a creare automaticamente la sottocartella con il nome del regressore)
# --just_test=true permette di caricare il modello e effettuare solo i test senza train e save


rsync -avz . gmecca@hssh1.di.unito.it:scratch/aging-trajectories-mri/
sudo chmod -R 777 src/

chmod 644 src/main_unet.py 

docker service rm gmecca-k
chmod +x build.sh
./build.sh
submit --name k --gpus 1 eidos-service.di.unito.it/gmecca/aging-trajectories:latest main_unet.py --data_dir=/shared/neuroimaging/cat12vbm --batch_size=8 --save_dir=/scratch/aging-trajectories-mri/output/fold0_300e --save_regressor_dir=/scratch/aging-trajectories-mri/output/ --l1 1 --l2 1 --l3 1 --l4 1 --l5 1 --amp=true --epochs 300 --fold 0 --just_test=true

