"""Reference 300-step sign-ascent implementation, extracted without math changes."""
from __future__ import annotations
from typing import Optional
import torch
from torch import nn
from torchvision import transforms
from tqdm import tqdm

def fgsm_attack(
    cfg: MainConfig,
    ensemble_extractor: nn.Module,
    ensemble_loss: nn.Module,
    shared_patch_loss: Optional[nn.Module],
    source_crop: Optional[transforms.RandomResizedCrop],
    target_crop: Optional[transforms.RandomResizedCrop],
    img_index: int,
    image_org: torch.Tensor,
    image_tgt: torch.Tensor,
):
    """
    Perform FGSM attack on the image to generate adversarial examples.

    Args:
        cfg: Configuration parameters
        ensemble_extractor: Ensemble feature extractor model
        ensemble_loss: Ensemble loss function
        source_crop: Optional transform for cropping source images
        target_crop: Optional transform for cropping target images
        i: Index of the image (for logging)
        image_org: Original source image tensor
        image_tgt: Target image tensor to match features with

    Returns:
        torch.Tensor: Generated adversarial image
    """
    # Initialize perturbation
    delta = torch.zeros_like(image_org, requires_grad=True)

    # Progress bar for optimization
    pbar = tqdm(range(cfg.optim.steps), desc=f"Attack progress")

    # Main optimization loop
    for epoch in pbar:

        with torch.no_grad():
            ensemble_loss.set_ground_truth(target_crop(image_tgt))
            if shared_patch_loss is not None:
                shared_patch_loss.set_ground_truth(target_crop(image_tgt))

        # Forward pass
        adv_image = image_org + delta

        adv_features,adv_features_local = ensemble_extractor(adv_image)

        # Calculate metrics
        metrics = {
            "max_delta": torch.max(torch.abs(delta)).item(),
            "mean_delta": torch.mean(torch.abs(delta)).item(),
        }

        # Calculate loss based on configuration
        global_sim = ensemble_loss(adv_features,adv_features_local)
        metrics["global_similarity"] = global_sim.item()

        if cfg.model.use_source_crop:
            # If using source crop, calculate additional local similarity
            local_cropped = source_crop(adv_image)
            local_features,local_features_local = ensemble_extractor(local_cropped)
            local_sim = ensemble_loss(local_features,local_features_local)
            loss = local_sim
            metrics["local_similarity"] = local_sim.item()
        else:
            # Otherwise use global similarity as loss
            loss = global_sim

        if shared_patch_loss is not None:
            shared_input = local_cropped if cfg.model.use_source_crop else adv_image
            shared_sim = shared_patch_loss(shared_input)
            # Eq. (13): L_S-Attack = L_surr + η · L_shared.
            loss = loss + cfg.shared_patch_loss.weight * shared_sim
            metrics["shared_patch_similarity"] = shared_sim.item()

        # Log current metrics
        # log_metrics(pbar, metrics, img_index, epoch)

        grad = torch.autograd.grad(loss, delta, create_graph=False)[0]

        # print("loss",loss)
        # print(grad)
        # Update delta using FGSM
        delta.data = torch.clamp(
            delta + cfg.optim.alpha * torch.sign(grad),
            min=-cfg.optim.epsilon,
            max=cfg.optim.epsilon,
        )

    # Create final adversarial image
    adv_image = image_org + delta
    adv_image = torch.clamp(adv_image / 255.0, 0.0, 1.0)

    # Log final perturbation metrics
    final_metrics = {
        "max_delta": torch.max(torch.abs(delta)).item(),
        "mean_delta": torch.mean(torch.abs(delta)).item(),
    }
    # log_metrics(pbar, final_metrics, img_index)


    # print(delta)

    return adv_image
