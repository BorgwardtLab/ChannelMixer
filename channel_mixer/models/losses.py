# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in licenses/Apache-2.0.txt in this repository.
# Modified for ChannelMixer: Lightning integration and additional loss functions.

from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import lightning as L
from torch import nn


def pairwise_distance(proxies, x, squared=False):
    """Compute pairwise distances between proxies and embeddings."""
    if squared:
        return (torch.cdist(x, proxies, p=2)) ** 2
    else:
        return torch.cdist(x, proxies, p=2)


def proxy_loss(proxies, img_emb, gt_imgs, scale):
    """
    Compute proxy loss as in CHAMMI.

    Parameters
    ----------
    proxies : torch.Tensor
        Proxy embeddings (num_classes, embed_dim).
    img_emb : torch.Tensor
        Image embeddings (B, embed_dim).
    gt_imgs : torch.Tensor
        Ground truth labels (B,).
    scale : float
        Scale parameter for normalization.

    Returns
    -------
    torch.Tensor
        Loss value.
    """
    # Normalize proxies and embeddings, then scale
    proxies_emb = scale * F.normalize(proxies, p=2, dim=-1)
    img_emb = scale * F.normalize(img_emb, p=2, dim=-1)

    # Compute pairwise distances
    img_dist = pairwise_distance(proxies=proxies_emb, x=img_emb, squared=True)
    img_dist = img_dist * -1.0

    # Cross-entropy on distances
    cross_entropy = nn.CrossEntropyLoss(reduction="mean")
    img_loss = cross_entropy(img_dist, gt_imgs)
    return img_loss


def lossfunc(t, s, temp):
    """Compute cross entropy loss between teacher and student outputs.

    Parameters
    ----------
    t : torch.Tensor
        Teacher output tensor
    s : torch.Tensor
        Student output tensor
    temp : float
        Temperature parameter for softmax

    Returns
    -------
    torch.Tensor
        Cross entropy loss
    """
    return torch.sum(t * F.log_softmax(s / temp, dim=-1), dim=-1)


class DINOLoss(L.LightningModule):
    """DINO (Distillation with No Labels) loss module.
    This module implements the loss function used in the DINO self-supervised learning method,
    which involves a student and teacher network.

    Parameters
    ----------
    out_dim : int
        Output dimension of the projection head
    student_temp : float, optional
        Temperature for student softmax, by default 0.1
    center_momentum : float, optional
        Momentum for updating the center, by default 0.9
    """

    def __init__(
        self,
        out_dim,
        student_temp=0.1,
        center_momentum=0.9,
        warmup_teacher_temp=0.04,
        teacher_temp=0.07,
        warmup_teacher_temp_iters=37500,
        total_iters=187500,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.updated = True
        self.reduce_handle = None
        self.len_teacher_output = None
        self.async_batch_center = None

        # Build iteration-based teacher temperature schedule
        # Warmup from warmup_teacher_temp to teacher_temp over warmup_iters
        # Then stay at teacher_temp for remaining iterations
        warmup_schedule = np.linspace(
            warmup_teacher_temp, teacher_temp, warmup_teacher_temp_iters
        )
        constant_schedule = (
            np.ones(total_iters - warmup_teacher_temp_iters) * teacher_temp
        )
        self.teacher_temp_schedule = np.concatenate(
            [warmup_schedule, constant_schedule]
        )

    @property
    def world_size(self) -> int:
        """Get world_size at runtime (DDP may not be initialized at __init__ time)."""
        return dist.get_world_size() if dist.is_initialized() else 1

    @torch.no_grad()
    def softmax_center_teacher(self, teacher_output, teacher_temp):
        self.apply_center_update()
        # teacher centering and sharpening
        return F.softmax((teacher_output - self.center) / teacher_temp, dim=-1)

    @torch.no_grad()
    @torch.compiler.disable
    def sinkhorn_knopp_teacher(self, teacher_output, teacher_temp, n_iterations=3):
        teacher_output = teacher_output.float()
        Q = torch.exp(
            teacher_output / teacher_temp
        ).t()  # Q is K-by-B for consistency with notations from our paper
        B = Q.shape[1] * self.world_size  # number of samples to assign
        K = Q.shape[0]  # how many prototypes

        # make the matrix sums to 1
        sum_Q = torch.sum(Q)
        if dist.is_initialized():
            dist.all_reduce(sum_Q, op=dist.ReduceOp.SUM)
        Q /= sum_Q

        for it in range(n_iterations):
            # normalize each row: total weight per prototype must be 1/K
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if dist.is_initialized():
                dist.all_reduce(sum_of_rows, op=dist.ReduceOp.SUM)
            Q /= sum_of_rows
            Q /= K

            # normalize each column: total weight per sample must be 1/B
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B  # the columns must sum to 1 so that Q is an assignment
        return Q.t()

    def forward(self, student_output_list, teacher_out_softmaxed_centered_list):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        total_loss = 0
        for s in student_output_list:
            lsm = F.log_softmax(s / self.student_temp, dim=-1)
            for t in teacher_out_softmaxed_centered_list:
                loss = torch.sum(t * lsm, dim=-1)
                total_loss -= loss.mean()
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        self.reduce_center_update(teacher_output)

    @torch.no_grad()
    @torch.compiler.disable
    def reduce_center_update(self, teacher_output):
        self.updated = False
        self.len_teacher_output = len(teacher_output)
        self.async_batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        if dist.is_initialized():
            dist.all_reduce(self.async_batch_center, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def apply_center_update(self):
        if self.updated is False:
            _t = self.async_batch_center / (self.len_teacher_output * self.world_size)

            self.center = self.center * self.center_momentum + _t * (
                1 - self.center_momentum
            )

            self.updated = True

    def get_teacher_temp(self, iteration):
        """Get current teacher temperature for this iteration.

        Parameters
        ----------
        iteration : int
            Current global training iteration (global_step)

        Returns
        -------
        float
            Teacher temperature for this iteration
        """
        iter_idx = min(iteration, len(self.teacher_temp_schedule) - 1)
        return float(self.teacher_temp_schedule[iter_idx])


class iBOTPatchLoss(L.LightningModule):
    """iBOT (Image-level and Patch-level self-supervised learning) loss module.

    This module implements the loss function used in the iBOT self-supervised learning method,
    which combines image-level and patch-level learning objectives.

    Parameters
    ----------
    patch_out_dim : int
        Output dimension of the patch projection head
    student_temp : float, optional
        Temperature for student softmax, by default 0.1
    center_momentum : float, optional
        Momentum for updating the center, by default 0.9
    """

    def __init__(
        self,
        patch_out_dim: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, 1, patch_out_dim))
        self.updated = True
        self.reduce_handle = None
        self.len_teacher_patch_tokens = None
        self.async_batch_center = None

    @property
    def world_size(self) -> int:
        """Get world_size at runtime (DDP may not be initialized at __init__ time)."""
        return dist.get_world_size() if dist.is_initialized() else 1

    @torch.no_grad()
    def softmax_center_teacher(
        self, teacher_patch_tokens: torch.Tensor, teacher_temp: float
    ) -> torch.Tensor:
        """Apply softmax with centering to teacher patch tokens.

        Parameters
        ----------
        teacher_patch_tokens : torch.Tensor
            Patch tokens from teacher network
        teacher_temp : float
            Temperature for softmax

        Returns
        -------
        torch.Tensor
            Softmax output with centering
        """
        self.apply_center_update()
        return F.softmax((teacher_patch_tokens - self.center) / teacher_temp, dim=-1)

    @torch.no_grad()
    @torch.compiler.disable
    def sinkhorn_knopp_teacher(
        self,
        teacher_output: torch.Tensor,
        teacher_temp: float,
        n_masked_patches_tensor: torch.Tensor,
        n_iterations: int = 3,
    ) -> torch.Tensor:
        """Apply Sinkhorn-Knopp algorithm to teacher output.

        Parameters
        ----------
        teacher_output : torch.Tensor
            Output from teacher network
        teacher_temp : float
            Temperature for softmax
        n_masked_patches_tensor : torch.Tensor
            Number of masked patches
        n_iterations : int, optional
            Number of Sinkhorn iterations, by default 3

        Returns
        -------
        torch.Tensor
            Sinkhorn-Knopp processed output
        """
        teacher_output = teacher_output.float()
        Q = torch.exp(teacher_output / teacher_temp).t()
        B = n_masked_patches_tensor
        if dist.is_initialized():
            dist.all_reduce(B, op=dist.ReduceOp.SUM)
        K = Q.shape[0]

        sum_Q = torch.sum(Q)
        if dist.is_initialized():
            dist.all_reduce(sum_Q, op=dist.ReduceOp.SUM)
        Q /= sum_Q

        for it in range(n_iterations):
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if dist.is_initialized():
                dist.all_reduce(sum_of_rows, op=dist.ReduceOp.SUM)
            Q /= sum_of_rows
            Q /= K

            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B
        return Q.t()

    def forward(
        self,
        student_patch_tokens: torch.Tensor,
        teacher_patch_tokens: torch.Tensor,
        student_masks_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass computing the loss between student and teacher patch tokens.

        Parameters
        ----------
        student_patch_tokens : torch.Tensor
            Patch tokens from student network
        teacher_patch_tokens : torch.Tensor
            Patch tokens from teacher network
        student_masks_flat : torch.Tensor
            Flat masks for student patches

        Returns
        -------
        torch.Tensor
            Computed loss value
        """
        t = teacher_patch_tokens
        s = student_patch_tokens

        # Apply softmax with centering to teacher (like DINOv2)
        t = F.softmax((t - self.center) / 0.1, dim=-1)  # Use fixed temp for patches

        # Compute cross-entropy loss exactly like DINOv2
        loss = torch.sum(t * F.log_softmax(s / self.student_temp, dim=-1), dim=-1)

        # Apply masks and normalize by number of masked patches per sample
        loss = torch.sum(
            loss * student_masks_flat.float(), dim=-1
        ) / student_masks_flat.sum(dim=-1).clamp(min=1.0)

        return -loss.mean()

    def forward_masked(
        self,
        student_patch_tokens_masked: torch.Tensor,
        teacher_patch_tokens_masked: torch.Tensor,
        student_masks_flat: torch.Tensor,
        n_masked_patches: Optional[int] = None,
        masks_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for masked patches.

        Parameters
        ----------
        student_patch_tokens_masked : torch.Tensor
            Masked patch tokens from student network
        teacher_patch_tokens_masked : torch.Tensor
            Masked patch tokens from teacher network
        student_masks_flat : torch.Tensor
            Flat masks for student patches
        n_masked_patches : Optional[int], optional
            Number of masked patches, by default None
        masks_weight : Optional[torch.Tensor], optional
            Weights for masks, by default None

        Returns
        -------
        torch.Tensor
            Computed loss value for masked patches
        """
        t = teacher_patch_tokens_masked
        s = student_patch_tokens_masked
        loss = lossfunc(t, s, self.student_temp)
        if masks_weight is None:
            masks_weight = (
                (1 / student_masks_flat.sum(-1).clamp(min=1.0))
                .unsqueeze(-1)
                .expand_as(student_masks_flat)[student_masks_flat]
            )
        if n_masked_patches is not None:
            loss = loss[:n_masked_patches]
        loss = loss * masks_weight
        return -loss.sum() / student_masks_flat.shape[0]

    @torch.no_grad()
    def update_center(self, teacher_patch_tokens: torch.Tensor) -> None:
        """Update center used for teacher patch tokens.

        Parameters
        ----------
        teacher_patch_tokens : torch.Tensor
            Patch tokens from teacher network
        """
        self.reduce_center_update(teacher_patch_tokens)

    @torch.no_grad()
    @torch.compiler.disable
    def reduce_center_update(self, teacher_patch_tokens: torch.Tensor) -> None:
        """Reduce and update center for teacher patch tokens.

        Parameters
        ----------
        teacher_patch_tokens : torch.Tensor
            Patch tokens from teacher network
        """
        self.updated = False
        self.len_teacher_patch_tokens = len(teacher_patch_tokens)
        self.async_batch_center = torch.sum(
            teacher_patch_tokens.mean(1), dim=0, keepdim=True
        )
        if dist.is_initialized():
            dist.all_reduce(self.async_batch_center, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def apply_center_update(self) -> None:
        """Apply the center update after reduction."""
        if self.updated is False:
            if self.reduce_handle is not None:
                self.reduce_handle.wait()
            _t = self.async_batch_center / (
                self.len_teacher_patch_tokens * self.world_size
            )

            self.center = self.center * self.center_momentum + _t * (
                1 - self.center_momentum
            )

            self.updated = True


class KoLeoLoss(L.LightningModule):
    """Kozachenko-Leonenko entropic loss regularizer.

    This loss function is used to encourage uniform distribution of embeddings
    in the feature space, as described in "Spreading vectors for similarity search"
    by Sablayrolles et al. (2018).

    Parameters
    ----------
    None
    """

    def __init__(self) -> None:
        super().__init__()
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    def pairwise_NNs_inner(self, x: torch.Tensor) -> torch.Tensor:
        """Find pairwise nearest neighbors for L2-normalized vectors.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of L2-normalized vectors

        Returns
        -------
        torch.Tensor
            Index of the nearest neighbor of each vector
        """
        dots = torch.mm(x, x.t())
        n = x.shape[0]
        dots.view(-1)[:: (n + 1)].fill_(-1)
        _, I = torch.max(dots, dim=1)
        return I

    def forward(self, student_output: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Forward pass computing the Kozachenko-Leonenko loss.

        Parameters
        ----------
        student_output : torch.Tensor
            Output from student network
        eps : float, optional
            Small constant for numerical stability, by default 1e-8

        Returns
        -------
        torch.Tensor
            Computed loss value
        """
        with torch.cuda.amp.autocast(enabled=False):
            student_output = F.normalize(student_output, eps=eps, p=2, dim=-1)
            I = self.pairwise_NNs_inner(student_output)
            distances = self.pdist(student_output, student_output[I])
            loss = -torch.log(distances + eps).mean()
        return loss
