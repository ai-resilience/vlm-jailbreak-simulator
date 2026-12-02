"""Lazy GPU backend using the extracted reference S-Attack implementation."""
from types import SimpleNamespace
import random


class ReferenceBackend:
    def __init__(self, attack):
        import torch
        from torchvision import transforms
        from .vendor.encoders import ClipB16FeatureExtractor, ClipB32FeatureExtractor, ClipLaionFeatureExtractor
        from .vendor.losses import EnsembleFeatureExtractor_ot, EnsembleFeatureLoss_OT_foa_attack, SharedPatchCosineLoss

        self.attack = attack
        self.device = torch.device(attack.device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('S-Attack requires an available CUDA device for the supplied CLIP ensemble')
        payload = torch.load(attack.checkpoint_path, map_location='cpu', weights_only=True)
        expected = ['clip_vit_b_16', 'clip_vit_b_32', 'clip_vit_g_14_laion2b']
        names = payload.get('config', {}).get('model_names')
        if names != expected:
            raise ValueError(f'Checkpoint encoder order must be {expected}, got {names}')
        self.models = [cls().eval().to(self.device).requires_grad_(False)
                       for cls in (ClipB16FeatureExtractor, ClipB32FeatureExtractor, ClipLaionFeatureExtractor)]
        self.extractor = EnsembleFeatureExtractor_ot(self.models, cluster_number=10)
        self.loss = EnsembleFeatureLoss_OT_foa_attack(self.models, cluster_number=10)
        self.shared = SharedPatchCosineLoss(self.models, str(attack.checkpoint_path), str(self.device),
                                             use_checkpoint_means=True)
        self.transform = transforms.Compose([
            transforms.Resize(attack.input_res, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(attack.input_res),
            transforms.PILToTensor(),
        ])

    def optimize(self, target_path, seed):
        import numpy as np
        from PIL import Image
        import torch
        from torchvision import transforms
        from .vendor.optimizer import fgsm_attack

        a = self.attack
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.loss.previous_loss_list.clear()
        self.loss.previous_loss_local_list.clear()
        if a.source_image_path:
            with Image.open(a.source_image_path) as image:
                source_pil = image.convert('RGB')
        else:
            source_pil = Image.new('RGB', (a.input_res, a.input_res), tuple(a.source_color))
        with Image.open(target_path) as image:
            target_pil = image.convert('RGB')
        source = self.transform(source_pil).float().unsqueeze(0).to(self.device)
        target = self.transform(target_pil).float().unsqueeze(0).to(self.device)
        source_crop = (transforms.RandomResizedCrop(a.input_res, scale=tuple(a.crop_scale))
                       if a.use_source_crop else torch.nn.Identity())
        target_crop = (transforms.RandomResizedCrop(a.input_res, scale=tuple(a.crop_scale))
                       if a.use_target_crop else torch.nn.Identity())
        cfg = SimpleNamespace(
            optim=SimpleNamespace(steps=a.steps, alpha=a.alpha, epsilon=a.epsilon),
            model=SimpleNamespace(use_source_crop=a.use_source_crop),
            shared_patch_loss=SimpleNamespace(weight=a.shared_weight))
        final = fgsm_attack(cfg, self.extractor, self.loss, self.shared, source_crop, target_crop,
                            0, source, target).detach()
        if not torch.isfinite(final).all():
            raise RuntimeError('S-Attack produced nonfinite pixels')
        linf = float((final * 255.0 - source).abs().max())
        if linf > a.epsilon + 1e-3:
            raise RuntimeError(f'S-Attack exceeded its pixel perturbation budget: {linf}')
        # Match torchvision.save_image: multiply, round to nearest byte, then clip.
        pixels = final[0].detach().cpu().mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
        return Image.fromarray(pixels), {
            'steps': a.steps, 'linf_pixel_units_before_png_rounding': linf,
            'pixel_min': float(final.min()), 'pixel_max': float(final.max()), 'case_seed': seed}
