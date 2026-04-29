import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
import types

class DefenseStrategy(ABC):
    
    def __init__(self, **kwargs):
        self.config = kwargs
    
    @abstractmethod
    def get_optimizer(self, model_parameters, lr, **kwargs):
        pass
    
    @abstractmethod
    def training_step(self, model, images, labels, optimizer, criterion, device):
        """To be Implemented for every appraoch"""
        pass
    
    @abstractmethod
    def get_name(self):
        """Return the name of this strategy"""
        pass
    
    def on_epoch_start(self, epoch):
        """Hook called at the start of each epoch"""
        pass
    
    def on_epoch_end(self, epoch):
        """Hook called at the end of each epoch"""
        pass


class StandardTraining(DefenseStrategy):
    """Standard training without any defense mechanism"""
    
    def get_optimizer(self, model_parameters, lr, momentum=0.9, weight_decay=5e-4, **kwargs):
        return torch.optim.SGD(model_parameters, lr=lr, 
                              momentum=momentum, weight_decay=weight_decay)
    
    def training_step(self, model, images, labels, optimizer, criterion, device):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        _, predicted = outputs.max(1)
        return loss.item(), predicted
    
    def get_name(self):
        return "standard"


class DifferentialPrivacyTraining(DefenseStrategy):
    """
    Differential Privacy using DP-SGD
    """
    
    def __init__(self, noise_multiplier=1.0, max_grad_norm=1.0, **kwargs):
        super().__init__(**kwargs)
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        # bookkeeping for epsilon (not implemented here)
        self.steps = 0
        self.sample_count = 0
                
    def get_optimizer(self, model_parameters, lr, momentum=0.9, weight_decay=5e-4, **kwargs):
        return torch.optim.SGD(model_parameters, lr=lr, 
                              momentum=momentum, weight_decay=weight_decay)
    
    def setup_privacy_engine(self, model, optimizer, train_loader):
        """Setup privacy engine """
        if model is not None:
            sanitize_model(model)
        return model, optimizer, train_loader
        # model = sanitize_model(model)
        # self.privacy_engine = self.PrivacyEngine()
        # model, optimizer, train_loader = self.privacy_engine.make_private(
        #     module=model,
        #     optimizer=optimizer,
        #     data_loader=train_loader,
        #     noise_multiplier=self.noise_multiplier,
        #     max_grad_norm=self.max_grad_norm,
        # )
        # return model, optimizer, train_loader
    
    def training_step(self, model, images, labels, optimizer, criterion, device):
        model.train()
        images, labels = images.to(device), labels.to(device)
        batch_size = images.size(0)

        # forward pass compute outputs and per-sample losses
        outputs = model(images)
        # use loss with reduction='none' to get per-sample losses
        if hasattr(criterion, 'reduction'):
            # make sure we compute per-sample losses
            try:
                # some criterion objects allow setting reduction attribute directly
                old_reduction = criterion.reduction
                criterion.reduction = 'none'
                losses = criterion(outputs, labels)
                criterion.reduction = old_reduction
            except Exception:
                # fallback: use functional cross_entropy for classification
                losses = F.cross_entropy(outputs, labels, reduction='none')
        else:
            # fallback
            losses = F.cross_entropy(outputs, labels, reduction='none')

        # predicted (for reporting)
        _, predicted = outputs.max(1)
        avg_loss = float(losses.mean().item())

        # Collect parameters that require grad
        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise RuntimeError("Model has no trainable parameters.")

        # For numerical stability and consistent device placement
        device = next(model.parameters()).device

        # We'll build per-sample grad lists. For memory, we'll keep them as list of lists
        per_sample_grads: List[List[torch.Tensor]] = []

        # Compute per-sample gradients by looping over samples
        # This computes grad(loss_i, params) for each i
        retained_graph = True
        for i in range(batch_size):
            # scalar loss
            li = losses[i]
            grads_i = torch.autograd.grad(li, params, retain_graph=retained_graph, allow_unused=True)
            # grads_i is a tuple of tensors (or None if param not involved)
            # convert None to zeros of same shape for easier handling
            grads_i = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads_i, params)]
            per_sample_grads.append(grads_i)

        # Now clip per-sample grads and sum them
        # Initialize aggregated grads (same shapes as params)
        aggregated = [torch.zeros_like(p, device=device) for p in params]

        # For each sample, compute its total norm, compute clip factor, and add clipped grads
        eps = 1e-12
        for grads_i in per_sample_grads:
            # compute norm (L2) over all parameters for this sample
            total_norm_sq = torch.stack([g.detach().pow(2).sum() for g in grads_i]).sum()
            total_norm = torch.sqrt(total_norm_sq + eps)

            clip_coef = min(1.0, (self.max_grad_norm / (total_norm.item() + 1e-12)))
            # accumulate
            for idx, g in enumerate(grads_i):
                if clip_coef < 1.0:
                    aggregated[idx] += (g.detach() * clip_coef)
                else:
                    aggregated[idx] += g.detach()

        # Add Gaussian noise and set .grad on params
        # Noise std per parameter: noise_multiplier * max_grad_norm
        # final gradient used by optimizer is (aggregated / batch_size) + Gaussian_noise / batch_size
        # so noise std per param is noise_multiplier * max_grad_norm / batch_size
        std_dev = float(self.noise_multiplier * self.max_grad_norm)
        for p, agg in zip(params, aggregated):
            # generate noise term same shape as parameter
            if self.noise_multiplier > 0:
                noise = torch.normal(mean=0.0, std=std_dev, size=agg.shape, device=device)
            else:
                noise = torch.zeros_like(agg, device=device)
            # set final grad
            # Note dividing by batch_size to get mean gradient
            p.grad = (agg + noise) / float(batch_size)

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()  # ensure no leftover grads

        # bookkeeping
        self.steps += 1
        self.sample_count += batch_size

        return avg_loss, predicted
    
    def get_epsilon(self, delta=1e-5):
        """Get current privacy budget (epsilon)"""
        return None
    
    def get_name(self):
        return f"dp_sgd_noise{self.noise_multiplier}_clip{self.max_grad_norm}"


def sanitize_model(model):
    replace_batchnorm_with_groupnorm(model, num_groups=32)
    replace_inplace_relu(model)
    model = disable_densenet_inplace_forward(model)
    return model


def replace_batchnorm_with_groupnorm(module: nn.Module, num_groups: int = 32):
  
    for name, child in module.named_children():
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            num_channels = child.num_features
            groups = min(num_groups, num_channels)  # ensure valid grouping

            # Replace BN with GN
            gn = nn.GroupNorm(num_groups=groups, num_channels=num_channels, affine=True)

            setattr(module, name, gn)
        else:
            replace_batchnorm_with_groupnorm(child, num_groups)
    

def replace_inplace_relu(module: nn.Module):
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            if getattr(child, "inplace", False):
                setattr(module, name, nn.ReLU(inplace=False))
        else:
            replace_inplace_relu(child)

def disable_densenet_inplace_forward(model):
    """
    Replace DenseNet.forward that uses F.relu(features, inplace=True)
    with a version that uses inplace=False. Call this once (before Opacus).
    """

    def forward(self, x):
        # copy of torchvision.models.densenet.DenseNet.forward
        features = self.features(x)
        # NOTE: use inplace=False to avoid modifying views returned by custom Functions
        out = F.relu(features, inplace=False)
        # global pooling + classifier
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    model.forward = types.MethodType(forward, model)
    return model