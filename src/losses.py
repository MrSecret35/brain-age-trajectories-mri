"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 25/03/24
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import torch_segmentation_3d as seg3d


class EpsSupInfoNCE(nn.Module):
    """Unbiased Supervised Contrastive Learning: https://arxiv.org/pdf/2211.05568.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    """
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07, epsilon=0):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.omega = np.exp(-epsilon)
        print(f"EpsInfoNCE(eps={epsilon}, omega={self.omega})")

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to InfoNCE loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        exp_logits = self.omega*exp_logits*mask + (exp_logits*(~mask.bool())*logits_mask).sum(1, keepdim=True)
        log_prob = logits - torch.log(exp_logits + 1e-6)

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1, keepdim=True) / \
                                torch.max(mask.sum(1, keepdim=True),
                                          torch.ones_like(mask.sum(1, keepdim=True)))

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


class LongNormLoss(nn.Module):
    def __init__(self, lambdas=(1., 1.), temperature=0.07, epsilon=0, k=1e-2):
        super().__init__()
        self.infonce = EpsSupInfoNCE(temperature=temperature, epsilon=epsilon)
        self.lambdas = lambdas
        self.k = k

    def norm_loss(self, features, age_labels):
        return F.l1_loss(torch.norm(features, p=2, dim=1), self.k*age_labels)

    def forward(self, features, patient_labels, age_labels):
        """
        Args:
            features: vector of shape [bsz, n_views, n_feats].
            patient_labels: ground truth of shape [bsz].
            age_labels: ground truth of shape [bsz].
        """
        return self.lambdas[0] * self.infonce(
            features=F.normalize(features, p=2, dim=2),
            labels=patient_labels
        ) + self.lambdas[1]*self.norm_loss(
            features[:, 0],
            age_labels
        )


class NormConsistencyLoss(nn.Module):
    """
    NormConsistencyLoss: ||z^+||_2 - k||z||_2 where k = y^+ / y
    """
    def __init__(self):
        super().__init__()

    def forward(self, features, age_labels, patient_labels):
        """
        Args:
            features: vector of shape [bsz, n_feats].
            age_labels: ground truth of shape [bsz].
            patient_labels: ground truth of shape [bsz].
        """

        if len(features.shape) > 2:
            raise ValueError('`features` needs to be [bsz, n_feats],'
                             'got {}'.format(features.shape))

        device = features.device
        batch_size = features.shape[0]

        age_labels = age_labels.unsqueeze(-1)
        ratio_matrix = torch.matmul(age_labels, 1. / age_labels.T)

        norm_z = torch.norm(features, p=2, dim=1).unsqueeze(-1)
        norm_ratio = torch.matmul(norm_z, 1. / norm_z.T)

        patient_labels = patient_labels.contiguous().view(-1, 1)
        if patient_labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')

        mask = torch.eq(patient_labels, patient_labels.T).float().to(device)
        # mask-out diagonal
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        return F.l1_loss(norm_ratio*mask, ratio_matrix*mask, reduction='sum') / mask.sum()


class CompConsistencyLoss(nn.Module):
    """
    Upper-bound of NormConsistencyLoss (|| z^+ - kz||_2) with k = y^+ / y
    """
    def __init__(self):
        super().__init__()

    def forward(self, features, age_labels, patient_labels):
        """
        Args:
            features: vector of shape [bsz, n_feats].
            age_labels: ground truth of shape [bsz].
            patient_labels: ground truth of shape [bsz].
        """

        if len(features.shape) > 2:
            raise ValueError('`features` needs to be [bsz, n_feats],'
                             'got {}'.format(features.shape))

        device = features.device
        batch_size = features.shape[0]

        age_labels = age_labels.unsqueeze(-1)
        ratio_matrix = torch.matmul(1. / age_labels, age_labels.T)

        patient_labels = patient_labels.contiguous().view(-1, 1)
        if patient_labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')

        mask = torch.eq(patient_labels, patient_labels.T).float().to(device)
        # mask-out diagonal
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        scaled_features = torch.einsum("ijk,ij->ijk", features.unsqueeze(1), ratio_matrix*mask)
        repeated = (features.unsqueeze(0).repeat(batch_size, 1, 1) * mask.unsqueeze(-1))
        diff = torch.norm(scaled_features - repeated, p=2, dim=-1)  # torch.sqrt(((scaled_features - repeated)**2).sum(dim=-1))
        # diff = diff * mask

        return diff.sum() / mask.sum()


class CompConsistencyLossFast(nn.Module):
    def forward(self, features, age_labels):
        """
        Args:
            features: vector of shape [bsz, n_views, n_feats].
            age_labels: ground truth of shape [bsz, 2].
            patient_labels: ground truth of shape [bsz, 2].
        """

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, n_feats],'
                             'got {}'.format(features.shape))

        if len(age_labels.shape) < 2:
            raise ValueError('`age_labels` needs to be [bsz, 2],'
                             'got {}'.format(age_labels.shape))

        age_ratio = age_labels[:, 1] / age_labels[:, 0]
        diff = features[:, 1] - age_ratio[:, None] * features[:, 0]
        return torch.norm(diff, p=2, dim=1).mean()


class ReconstructionConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, age_labels, features, model: seg3d.models.Unet):
        """
        Args:
            x: input tensor of shape [bsz, 2, c, x, y, z].
            age_labels: ground truth of shape [bsz, 2].
            features: list of shape of length n_layers and shape [bsz * 2, n_features].
            model: unet model
        """

        if len(x.shape) < 5:
            raise ValueError('`x` needs to be [bsz, 2, c, x, y, z],'
                             'got {}'.format(x.shape))

        if len(age_labels.shape) < 2:
            raise ValueError('`age_labels` needs to be [bsz, 2],'
                             'got {}'.format(age_labels.shape))

        if age_labels.shape[0] != x.shape[0]:
            raise ValueError('Num of labels does not match num of features',
                             f'{age_labels.shape[0]} != {x.shape[0]}')

        def scale_features(features, age_ratio):
            scaled_features = []

            # Select only base features
            for i in range(len(features)):
                shape = features[i].shape
                scaled_features.append(features[i].view(x.shape[0], 2, *shape[1:])[:, 0])

            # Scale bottleneck features
            scaled_features[-1] = scaled_features[-1] * age_ratio[:, None, None, None, None]
            return scaled_features

        def predict(model, features):
            decoder_output = model.decoder(*features)
            masks = model.segmentation_head(decoder_output)
            if model.interp_output_size:
                masks = F.interpolate(masks, size=x.shape[3:], mode="trilinear")
            return masks

        age_ratio = (age_labels[:, 1] / age_labels[:, 0]).float()
        scaled_features = scale_features(features, age_ratio)
        x_pred = predict(model, scaled_features)

        return F.l1_loss(x_pred, x[:, 1]), scaled_features


class KernelizedSupCon(nn.Module):
    """Supervised contrastive loss: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    Based on: https://github.com/HobbitLong/SupContrast"""
    def __init__(self, method: str, temperature: float=0.07, contrast_mode: str='all',
                 base_temperature: float=0.07, kernel: callable=None, delta_reduction: str='sum'):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.method = method
        self.kernel = kernel
        self.delta_reduction = delta_reduction

        if kernel is not None and method == 'supcon':
            raise ValueError('Kernel must be none if method=supcon')
        
        if kernel is None and method != 'supcon':
            raise ValueError('Kernel must not be none if method != supcon')

        if delta_reduction not in ['mean', 'sum']:
            raise ValueError(f"Invalid reduction {delta_reduction}")

    def __repr__(self):
        return f'{self.__class__.__name__} ' \
               f'(t={self.temperature}, ' \
               f'method={self.method}, ' \
               f'kernel={self.kernel is not None}, ' \
               f'delta_reduction={self.delta_reduction})'

    def forward(self, features, labels=None):
        """Compute loss for model. If `labels` is None, 
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, n_features]. 
                input has to be rearranged to [bsz, n_views, n_features] and labels [bsz],
            labels: ground truth of shape [bsz].
        Returns:
            A loss scalar.
        """
        device = features.device

        if len(features.shape) != 3:
            raise ValueError('`features` needs to be [bsz, n_views, n_feats],'
                             '3 dimensions are required')

        batch_size = features.shape[0]
        n_views = features.shape[1]

        if labels is None:
            mask = torch.eye(batch_size, device=device)
        
        else:
            labels = labels.view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            
            if self.kernel is None:
                mask = torch.eq(labels, labels.T)
            else:
                mask = self.kernel(labels)
            
        view_count = features.shape[1]
        features = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            features = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            features = features
            anchor_count = view_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # Tile mask
        mask = mask.repeat(anchor_count, view_count)

        # Inverse of torch-eye to remove self-contrast (diagonal)
        inv_diagonal = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size*n_views, device=device).view(-1, 1),
            0
        )

        # compute similarity
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        alignment = logits 

        # base case is:
        # - supcon if kernel = none 
        # - y-aware is kernel != none
        uniformity = torch.exp(logits) * inv_diagonal 

        if self.method == 'threshold':
            repeated = mask.unsqueeze(-1).repeat(1, 1, mask.shape[0]) # repeat kernel mask

            delta = (mask[:, None].T - repeated.T).transpose(1, 2) # compute the difference w_k - w_j for every k,j
            delta = (delta > 0.).float()

            # for each z_i, repel only samples j s.t. K(z_i, z_j) < K(z_i, z_k)
            uniformity = uniformity.unsqueeze(-1).repeat(1, 1, mask.shape[0])

            if self.delta_reduction == 'mean':
                uniformity = (uniformity * delta).mean(-1)
            else:
                uniformity = (uniformity * delta).sum(-1)
    
        elif self.method == 'expw':
            # exp weight e^(s_j(1-w_j))
            uniformity = torch.exp(logits * (1 - mask)) * inv_diagonal

        uniformity = torch.log(uniformity.sum(1, keepdim=True))


        # positive mask contains the anchor-positive pairs
        # excluding <self,self> on the diagonal
        positive_mask = mask * inv_diagonal

        log_prob = alignment - uniformity # log(alignment/uniformity) = log(alignment) - log(uniformity)
        log_prob = (positive_mask * log_prob).sum(1) / positive_mask.sum(1) # compute mean of log-likelihood over positive
 
        # loss
        loss = - (self.temperature / self.base_temperature) * log_prob
        return loss.mean()

