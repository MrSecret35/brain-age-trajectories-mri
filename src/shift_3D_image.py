import torch

#----------------------------------------1----------------------------------------
# Encode MRI to latent representation
#---------------------------------------------------------------------------------
@torch.no_grad()
def get_latent_representations(model, dataloader, opts):
    """
    Extracts latent representations, age labels, and participant IDs for all images in the dataloader.

    Args:
        model: The neural network model.
        dataloader: DataLoader to extract from.
        opts: Options/config object.

    Returns:
        zs: Tensor of latent representations [N, D].
        age_labels_all: Tensor of ages [N].
        partecipants_ids_all: Tensor of participant IDs [N].
    """
    print("Extracting latent representations...")
    zs = []
    age_labels_all = []
    partecipants_ids_all = []
    model.eval()

    for idx, (images, age_labels, _, partecipants_ids, _, _) in enumerate(dataloader):
        # Estrai shape 3D
        shape = images.shape[2:]  # (D, H, W) — ignora batch e canali
        
        # Reshape per un batch piatto, per unificare batch e numero immagini per soggetto
        images = images.view(-1, *shape).to(opts.device) # Appiattisce le prime 1–2 dim - [B, N, D, H, W] → [B×N, D, H, W]
        age_labels = age_labels.view(-1).to(opts.device) # age_labels = [age1, age2, age3, ...]
        partecipants_ids = partecipants_ids.view(-1).to(opts.device) # age_labels = [age1, age2, age3, ...]
        bsz = images.size(0) # prima dimensione del tensore images - numero MRI correnti

        # Forward
        features, _ = do_forward(model, images) #feature per ogni livello dell’encoder
        
        flats = [f.contiguous().view(f.size(0), -1) for f in features] # ogni livello -> [B*, d_l]
        projected = torch.cat(flats, dim=1)

        # Salva
        zs.append(projected.cpu())
        age_labels_all.append(age_labels.cpu())
        partecipants_ids_all.append(partecipants_ids.cpu())


    return torch.cat(zs, dim=0), torch.cat(age_labels_all, dim=0), torch.cat(partecipants_ids_all, dim=0)

#latent representations last layer only
@torch.no_grad()
def get_latent_representations_last_layer(model, dataloader, opts):
    """
    Extracts latent representations, age labels, and participant IDs for all images in the dataloader.

    Args:
        model: The neural network model.
        dataloader: DataLoader to extract from.
        opts: Options/config object.

    Returns:
        zs: Tensor of latent representations [N, D].
        age_labels_all: Tensor of ages [N].
        partecipants_ids_all: Tensor of participant IDs [N].
    """
    zs = []
    age_labels_all = []
    partecipants_ids_all = []

    for idx, (images, age_labels, _, partecipants_ids, _, _) in enumerate(dataloader):
        # Estrai shape 3D
        shape = images.shape[2:]  # (D, H, W) — ignora batch e canali
        
        # Reshape per un batch piatto, per unificare batch e numero immagini per soggetto
        images = images.view(-1, *shape).to(opts.device) # Appiattisce le prime 1–2 dim - [B, N, D, H, W] → [B×N, D, H, W]
        age_labels = age_labels.view(-1).to(opts.device) # age_labels = [age1, age2, age3, ...]
        partecipants_ids = partecipants_ids.view(-1).to(opts.device) # age_labels = [age1, age2, age3, ...]
        bsz = images.size(0) # prima dimensione del tensore images - numero MRI correnti

        # Forward
        features, _ = do_forward(model, images) #feature per ogni livello dell’encoder
        last_feature = features[-1] # ultimo blocco - last_feature.shape == [bsz, C, D, H, W]

        # Flatten latente
        projected = last_feature.view(bsz, -1) # Ottieni un vettore per ogni MRI - shape: [bsz, C×D×H×W]

        # Salva
        zs.append(projected.cpu())
        age_labels_all.append(age_labels.cpu())
        partecipants_ids_all.append(partecipants_ids.cpu())


    return torch.cat(zs, dim=0), torch.cat(age_labels_all, dim=0), torch.cat(partecipants_ids_all, dim=0)

# latent rappresentations shifted by delta years
@torch.no_grad()
def get_latent_representations_shifted(model, test_loader, mri_ls, mri_age_label, opts, delta):
    #2 - Modificare mri_ls effettuando uno shift di delta anni -> mri_ls_shifted
    mri_ls_shifted,mri_age_label_shifted = compute_latent_shift_opt1(mri_ls, delta, mri_age_label)

    #3 - Dec: utilizzare le mri_ls_shifted per ottenere le generazioni mri_shifted
    mri_shifted = decode_from_latent_shift(model, mri_ls_shifted, test_loader, opts)

    #4 - Enc: utilizzare mri_shifted per ottenere le rapp latente -> mri_ls_shifted_new
    mri_ls_shifted_new = encode_mri(model, mri_shifted, opts)

    return mri_ls_shifted_new, mri_age_label_shifted

#----------------------------------------2----------------------------------------
# Shift latent representation by delta years
#---------------------------------------------------------------------------------
@torch.no_grad()
def compute_latent_shift_opt1(z_ls, delta, mri_age_label):
    """
    Applica uno scaling radiale uniforme sull'intero vettore latente (concat di TUTTI i livelli).
    Mantiene la forma [N, D_all] così che possa andare direttamente in decode_from_latent_shift.

    Args:
        z_ls           : Tensor [N, D_all]  (concat flatten di TUTTI i livelli encoder)
        delta          : float | list | 1D tensor  (shift d'età in anni; per-sample o scalare)
        mri_age_label  : Tensor [N]  (età originali)

    Returns:
        z_shifted  : Tensor [N, D_all]
        age_shifted: Tensor [N]
    """
    # device/dtype coerenti
    device   = z_ls.device
    z_ls     = z_ls.float()                 # lavoriamo in fp32
    ages     = mri_age_label.to(device).float().view(-1)  # [N]
    N, D_all = z_ls.shape

    # delta -> tensor [N]
    delta_t = torch.as_tensor(delta, dtype=torch.float32, device=device).view(-1)
    if delta_t.numel() == 1:
        delta_expanded = delta_t.expand(N)
    else:
        # ripeti ciclicamente se serve
        repeats = (N + delta_t.numel() - 1) // delta_t.numel()
        delta_expanded = delta_t.repeat(repeats)[:N]

    # età shiftate
    age_shifted = ages + delta_expanded  # [N]

    # fattore di scala per campione (evita /0)
    scale = (age_shifted / ages.clamp_min(1e-6)).view(N, 1)  # [N,1]

    # scaling radiale su TUTTO il vettore latente concatenato
    z_shifted = z_ls * scale  # [N, D_all]

    return z_shifted, age_shifted

#----------------------------------------3----------------------------------------
# Decode shifted latent to generate new MRI
#---------------------------------------------------------------------------------
@torch.no_grad()
def decode_from_latent_shift(model, z_ls, dataloader, opts):
    """
    Decodes MRI volumes from shifted latent codes using the decoder, batch-wise.
    Args:
        model: The neural network model (UNet).
        z_ls: Shifted latent codes [N_total, D].
        dataloader: DataLoader for shape/template.
        opts: Options/config object.
    Returns:
        Tensor: Reconstructed MRIs [N_total, 1, 121, 145, 121].
    """
    model.eval()
    reconstructed_list = []

    start_idx = 0  # indicatore per leggere i pezzi di z_ls

    for idx, (images, _, _, _, _, _) in enumerate(dataloader):
        # Step 1: shape input (es: [B, N, 1, D, H, W]) → [B×N, 1, D, H, W]
        images = images.to(opts.device)
        B, N = images.shape[:2]
        shape = images.shape[2:]  # (1, D, H, W)
        flat_images = images.view(-1, *shape)  # [B×N, 1, D, H, W]

        # Step 2: ottieni template delle feature
        features_template = model.encoder(flat_images)
        per_image_shape = features_template[-1].shape[1:]  # [C, dD, dH, dW]
        C, dD, dH, dW = per_image_shape
        current_batch_size = flat_images.shape[0]

        # === Step 3: slice di z_ls corrispondente a questo batch ===
        z_slice = z_ls[start_idx:start_idx + current_batch_size]           # [B, D?]  (cpu o gpu, ok)
        z_slice = z_slice.to(opts.device, non_blocking=True)
        if z_slice.dim() == 1: z_slice = z_slice.unsqueeze(0)                                 # [1, D]

        # ricavo le shape dei livelli dall'encoder del batch corrente
        level_shapes = [f.shape[1:] for f in features_template]            # [(C_l, dD_l, dH_l, dW_l), ...]
        level_sizes  = [int(C)*int(dD)*int(dH)*int(dW) for (C,dD,dH,dW) in level_shapes]
        D_last = level_sizes[-1]
        D_all  = sum(level_sizes)

        # === Step 4: prendo il pezzo giusto e faccio il reshape del SOLO ultimo livello ===
        if z_slice.shape[1] == D_last:
            # caso A: z_ls contiene SOLO l'ultimo livello (raccomandato)
            z_last = z_slice
        elif z_slice.shape[1] == D_all:
            # caso B: z_ls è il concat di tutti i livelli → estraggo l'ULTIMO chunk
            offset = D_all - D_last
            z_last = z_slice[:, offset:offset + D_last]
        else:
            raise AssertionError(
                f"Latent D mismatch: got {z_slice.shape[1]}, expected {D_last} (last-level) "
                f"or {D_all} (all-level concat)."
            )

        # reshape in [B, C_last, dD_last, dH_last, dW_last]
        C, dD, dH, dW = level_shapes[-1]
        z_reshaped = z_last.contiguous().reshape(current_batch_size, int(C), int(dD), int(dH), int(dW))


       # Step 5: ricostruisci TUTTE le feature maps a partire da z_slice (concat di tutti i livelli)
        level_shapes = [f.shape[1:] for f in features_template]             # [(C_l, dD_l, dH_l, dW_l), ...]
        level_sizes  = [int(C)*int(dD)*int(dH)*int(dW) for (C,dD,dH,dW) in level_shapes]
        D_expected   = sum(level_sizes)
        assert z_slice.shape[1] == D_expected, \
            f"Latent D mismatch: got {z_slice.shape[1]} vs expected {D_expected}"
        
        newFeature, offset = [], 0
        for (C, dD, dH, dW), L in zip(level_shapes, level_sizes):
            chunk = z_slice[:, offset:offset+L].view(current_batch_size, int(C), int(dD), int(dH), int(dW))
            newFeature.append(chunk.to(opts.device))
            offset += L
        
        # Step 6: decoding + head
        decoder_output    = model.decoder(*newFeature)
        mri_reconstructed = model.segmentation_head(decoder_output)

        reconstructed_list.append(mri_reconstructed.cpu())  # salviamo su CPU
        start_idx += current_batch_size  # aggiorna offset

    # Concatenazione finale
    return torch.cat(reconstructed_list, dim=0)  # [N_total, 1, 121, 145, 121]

# decode only from last layer latent
@torch.no_grad()
def decode_from_latent_shift_last_layer(model, z_shifted, dataloader, opts):
    """
    Decodes MRI volumes from shifted latent codes using the decoder, batch-wise.
    Args:
        model: The neural network model (UNet).
        z_shifted: Shifted latent codes [N_total, D].
        dataloader: DataLoader for shape/template.
        opts: Options/config object.
    Returns:
        Tensor: Reconstructed MRIs [N_total, 1, 121, 145, 121].
    """
    model.eval()
    reconstructed_list = []

    start_idx = 0  # indicatore per leggere i pezzi di z_shifted

    for idx, (images, _, _, _, _, _) in enumerate(dataloader):
        # Step 1: shape input (es: [B, N, 1, D, H, W]) → [B×N, 1, D, H, W]
        images = images.to(opts.device)
        B, N = images.shape[:2]
        shape = images.shape[2:]  # (1, D, H, W)
        flat_images = images.view(-1, *shape)  # [B×N, 1, D, H, W]

        # Step 2: ottieni template delle feature
        features_template = model.encoder(flat_images)
        per_image_shape = features_template[-1].shape[1:]  # [C, dD, dH, dW]
        C, dD, dH, dW = per_image_shape
        current_batch_size = flat_images.shape[0]

        # Step 3: slice di z_shifted corrispondente a questo batch
        z_slice = z_shifted[start_idx:start_idx + current_batch_size]
        assert z_slice.shape[1] == C * dD * dH * dW, \
            f"Mismatch nella dimensione latente: {z_slice.shape[1]} vs expected {C*dD*dH*dW}"

        # Step 4: reshape e invio su device
        z_reshaped = z_slice.view(current_batch_size, C, dD, dH, dW).to(opts.device)

        # Step 5: costruzione delle fake feature maps
        num_levels = len(features_template)
        # fake_features = [torch.zeros_like(f[:current_batch_size]) for f in features_template]
        fake_features = [f[:current_batch_size].to(opts.device) for f in features_template]
        fake_features[-1] = z_reshaped  # solo l'ultimo livello è reale

        # Step 6: decoding + testa
        decoder_output = model.decoder(*fake_features)
        mri_reconstructed = model.segmentation_head(decoder_output)  # [B×N, 1, 121, 145, 121]

        reconstructed_list.append(mri_reconstructed.cpu())  # salviamo su CPU
        start_idx += current_batch_size  # aggiorna offset

    # Concatenazione finale
    return torch.cat(reconstructed_list, dim=0)  # [N_total, 1, 121, 145, 121]


#----------------------------------------4----------------------------------------
# Encode generated MRI to new latent
#---------------------------------------------------------------------------------
@torch.no_grad()
def encode_mri(model, mri_tensor, opts):
    """
    Encodes MRI tensors to flattened latent representations.

    Args:
        model: The neural network model.
        mri_tensor: Tensor of MRIs [N, 1, D, H, W].
        opts: Options/config object.

    Returns:
        Tensor: Encoded latent representations [N, D].
    """
    model.eval()
    zs = []

    N = mri_tensor.shape[0]
    for i in range(0, N, opts.batch_size):
        # Slice del batch
        batch = mri_tensor[i:i+opts.batch_size].to(opts.device)  # [B, 1, D, H, W]

        # Encoding
        features = model.encoder(batch)
        last_feature = features[-1]  # [B, C, dD, dH, dW]
        bsz = last_feature.shape[0]

        # Flatten
        z = last_feature.view(bsz, -1).cpu()  # su CPU per sicurezza
        zs.append(z)

    return torch.cat(zs, dim=0)  # [N, D]


#---------------------------------------------------------------------------------
# From an 3d image to a 3d image shifted by delta years
#---------------------------------------------------------------------------------
@torch.no_grad()
def MRIfromDelta_opt1(model, opts, images, test_age, delta_age):
    """
    Applies a radial scaling shift of +delta years to MRI images and decodes them.
    Args:
        model: The neural network model.
        opts: Options/config object.
        images: Tensor of MRIs [N, 1, D, H, W].
        test_age: Real age of the MRI.
        delta_age: Year shift (int or float).
    Returns:
        reconstructed: Tensor of reconstructed MRIs [N, 1, D, H, W].
    """
    model.eval()
    images = images.to(opts.device)

    # Step 1: encode
    features, _ = model.encoder(images), None
    
    # Step 2: Calcola il fattore di scaling y+/y
    delta = (test_age+delta_age) / test_age  
    
    # Se delta è [N], aggiusta la forma per il broadcasting
    if isinstance(delta, torch.Tensor) and delta.dim() == 1:
        delta = delta.view(-1, 1, 1, 1, 1)  # [N, 1, 1, 1, 1]

    # Step 3: Applica scaling a tutti i livelli delle feature
    scaled_features = [f * delta for f in features]

    # Step 4: Decode
    decoder_out = model.decoder(*scaled_features)
    reconstructed = model.segmentation_head(decoder_out)

    return reconstructed

#---------------------------------------------------------------------------------
# Function
#---------------------------------------------------------------------------------
@torch.no_grad()
def do_forward(model, x):
    """
    Runs a forward pass and collects encoder activations.
    Args:
        model: The neural network model.
        x: Input tensor.
    Returns:
        activations: List of encoder activations.
        output: Model output.
    """
    activations = []

    def get_activations(self, input, output):
        for idx, features in enumerate(output):
            activations.append(features)
    
    if hasattr(model, 'encoder'):
        handle = model.encoder.register_forward_hook(get_activations)
    else:
        handle = model.module.encoder.register_forward_hook(get_activations)
    output = model(x)
    handle.remove()

    return activations, output

