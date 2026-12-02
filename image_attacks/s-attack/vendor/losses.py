"""S-Attack inference components extracted from the local reference (see UPSTREAM.md)."""
from __future__ import annotations
import os
import sys
from abc import abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from kmeans_pytorch import kmeans


def is_perfect_square(n: int) -> bool:
    r = int(round(n ** 0.5))
    return r * r == n


@contextmanager
def suppress_output():
    with open(os.devnull, 'w') as fnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = fnull
        sys.stderr = fnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def kmeans_cluster_centers(X, num_clusters, device, iter_limit=0):
    """
    K-means cluster centers of the token set X [P, D], differentiable w.r.t. X.

    kmeans_pytorch is run WITHOUT autograd on a detached copy to obtain the final
    hard assignment (an argmin, which carries no gradient anyway); the centers are
    then recomputed on X's own device as per-cluster means. Values and gradients
    are the same as kmeans_pytorch's returned centers (its final centers are
    exactly these means), but the autograd graph no longer contains kmeans'
    CPU<->GPU copies and hundreds of in-place slice assignments, which were
    intermittently crashing the autograd engine
    ("could not compute gradients for some functions" / "unordered_map::at").
    """
    with torch.no_grad(), suppress_output():
        cluster_ids, _ = kmeans(
            X=X.detach(),
            num_clusters=num_clusters,
            distance='euclidean',
            device=device,
            iter_limit=iter_limit,
        )
    cluster_ids = cluster_ids.to(X.device)
    centers = []
    for k in range(num_clusters):
        selected = X[cluster_ids == k]
        if selected.shape[0] == 0:
            # kmeans_pytorch re-seeds an empty cluster from a random point; mirror that.
            selected = X[torch.randint(X.shape[0], (1,), device=X.device)]
        centers.append(selected.mean(dim=0))
    return torch.stack(centers, dim=0)


class BaseFeatureExtractor(nn.Module):
    def __init__(self):
        super(BaseFeatureExtractor, self).__init__()
        pass

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass


class EnsembleFeatureExtractor_ot(BaseFeatureExtractor):
    def __init__(self, extractors: List[BaseFeatureExtractor],cluster_number=5):
        super(EnsembleFeatureExtractor_ot, self).__init__()
        self.extractors = nn.ModuleList(extractors)
        self.cluster_number = cluster_number

    def forward(self, x: Tensor) -> Tensor:
        # features = []
        # for model in self.extractors:
        #     features.append(model(x).squeeze())
        # features = torch.cat(features, dim=0)
        features = {}  # 不拼接，改为字典存储
        features_local = {}
        for i, model in enumerate(self.extractors):
            # features[i] = model(x).squeeze()
            x_tensor, x_embedding = model.global_local_features(x.to(x.device))
            features[i] = x_tensor.squeeze()
            cluster_center = self.get_cluster_center(x_embedding[0],x.device).unsqueeze(0)
            features_local[i]=cluster_center

        return features,features_local

    def get_cluster_center(self, embedding_img,device):
        # Differentiable centers without CPU<->GPU round trips in the autograd
        # graph (see kmeans_cluster_centers).
        return kmeans_cluster_centers(embedding_img, self.cluster_number, device)


class SpatialPatchAdapter(nn.Module):
    """
    Converts one encoder's patch tokens to a shared [B, grid, grid, out_dim] space.

    Supported modes:

    1) pre
        [B, P, in_dim]
        -> Linear(in_dim, hidden_dim)
        -> GELU + Dropout
        -> Linear(hidden_dim, out_dim)
        -> adaptive avg pooling
        -> [B, grid_size, grid_size, out_dim]

    2) post
        [B, P, in_dim]
        -> adaptive avg pooling
        -> [B, grid_size, grid_size, in_dim]
        -> Linear(in_dim, hidden_dim)
        -> GELU + Dropout
        -> Linear(hidden_dim, out_dim)
        -> [B, grid_size, grid_size, out_dim]

    3) split
        [B, P, in_dim]
        -> Linear(in_dim, hidden_dim)
        -> GELU + Dropout
        -> adaptive avg pooling
        -> [B, grid_size, grid_size, hidden_dim]
        -> Linear(hidden_dim, out_dim)
        -> [B, grid_size, grid_size, out_dim]
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 128,
        grid_size: int = 3,
        hidden_dim: int = 512,
        dropout: float = 0.0,
        pool_mlp_position: str = "pre",  # 기본값 pre
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_size = int(grid_size)
        self.hidden_dim = int(hidden_dim)
        self.pool_mlp_position = str(pool_mlp_position).lower()

        if self.pool_mlp_position not in {"pre", "post", "split"}:
            raise ValueError(
                "pool_mlp_position must be one of {'pre', 'post', 'split'}, "
                f"got {pool_mlp_position!r}"
            )

        self.linear_in = nn.Linear(self.in_dim, self.hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear_out = nn.Linear(self.hidden_dim, self.out_dim)

    def _pool_square_or_sequence(
        self,
        x: Tensor,
        channel_dim: int,
    ) -> Tensor:
        """
        Pools [B, P, C] to [B, grid_size, grid_size, C].
        """
        if x.ndim != 3:
            raise ValueError(f"Expected tokens [B, P, C], got {tuple(x.shape)}")

        b, p, c = x.shape
        if c != channel_dim:
            raise ValueError(f"Expected channel dim {channel_dim}, got {c}")

        if is_perfect_square(p):
            h = int(round(p ** 0.5))

            # [B, P, C] -> [B, C, H, W]
            x = x.reshape(b, h, h, channel_dim)
            x = x.permute(0, 3, 1, 2).contiguous()

            # [B, C, H, W] -> [B, C, grid, grid]
            x = F.adaptive_avg_pool2d(x, (self.grid_size, self.grid_size))

            # [B, C, grid, grid] -> [B, grid, grid, C]
            return x.permute(0, 2, 3, 1).contiguous()

        # Non-square fallback:
        # [B, P, C] -> [B, C, P]
        x = x.permute(0, 2, 1).contiguous()

        # [B, C, P] -> [B, C, grid * grid]
        x = F.adaptive_avg_pool1d(x, self.grid_size * self.grid_size)

        # [B, C, grid * grid] -> [B, grid, grid, C]
        return x.permute(0, 2, 1).reshape(
            b,
            self.grid_size,
            self.grid_size,
            channel_dim,
        ).contiguous()

    def _linear_in_block(self, x: Tensor) -> Tensor:
        x = self.linear_in(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected patch tokens [B, P, D], got {tuple(x.shape)}")

        b, p, d = x.shape
        if d != self.in_dim:
            raise ValueError(f"Expected feature dim {self.in_dim}, got {d}")

        if self.pool_mlp_position == "pre":
            # [B, P, in_dim] -> [B, P, hidden_dim]
            x = self._linear_in_block(x)

            # [B, P, hidden_dim] -> [B, P, out_dim]
            x = self.linear_out(x)

            # [B, P, out_dim] -> [B, grid, grid, out_dim]
            return self._pool_square_or_sequence(x, self.out_dim)

        if self.pool_mlp_position == "post":
            # [B, P, in_dim] -> [B, grid, grid, in_dim]
            x = self._pool_square_or_sequence(x, self.in_dim)

            # [B, grid, grid, in_dim] -> [B, grid, grid, hidden_dim]
            x = self._linear_in_block(x)

            # [B, grid, grid, hidden_dim] -> [B, grid, grid, out_dim]
            return self.linear_out(x)

        # split:
        # [B, P, in_dim] -> [B, P, hidden_dim]
        x = self._linear_in_block(x)

        # [B, P, hidden_dim] -> [B, grid, grid, hidden_dim]
        x = self._pool_square_or_sequence(x, self.hidden_dim)

        # [B, grid, grid, hidden_dim] -> [B, grid, grid, out_dim]
        return self.linear_out(x)


class SharedPatchModel(nn.Module):
    def __init__(
        self,
        patch_dims: Sequence[int],
        shared_dim: int = 128,
        grid_size: int = 3,
        hidden_dim: int = 512,
        dropout: float = 0.0,
        pool_mlp_position: str = "pre",  # 기본값 pre
    ):
        super().__init__()
        self.patch_dims = [int(d) for d in patch_dims]
        self.shared_dim = int(shared_dim)
        self.grid_size = int(grid_size)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.pool_mlp_position = str(pool_mlp_position).lower()

        self.adapters = nn.ModuleList(
            [
                SpatialPatchAdapter(
                    in_dim=d,
                    out_dim=shared_dim,
                    grid_size=grid_size,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    pool_mlp_position=self.pool_mlp_position,
                )
                for d in self.patch_dims
            ]
        )

    def forward(self, patch_inputs: Sequence[Tensor]) -> List[Tensor]:
        if len(patch_inputs) != len(self.adapters):
            raise ValueError(
                f"Expected {len(self.adapters)} views, got {len(patch_inputs)}"
            )

        return [
            adapter(x)
            for adapter, x in zip(self.adapters, patch_inputs)
        ]


class SharedPatchCosineLoss(nn.Module):
    def __init__(
        self,
        extractors: List[BaseFeatureExtractor],
        checkpoint_path: str,
        device: str,
        use_checkpoint_means: bool = True,
    ):
        super().__init__()
        self.extractors = nn.ModuleList(extractors)
        self.ground_truth_shared: List[Tensor] = []
        self.checkpoint_kind = "torch_adapter"
        self.linear_maps: List[Tensor] = []
        self.original_grids: List[Optional[Sequence[int]]] = []
        self.shared_grid: Optional[Sequence[int]] = None

        if checkpoint_path.endswith(".npz"):
            self._load_linear_gcca_checkpoint(checkpoint_path, device, use_checkpoint_means)
            return

        self._load_torch_adapter_checkpoint(checkpoint_path, device, use_checkpoint_means)

    def _load_torch_adapter_checkpoint(
        self,
        checkpoint_path: str,
        device: str,
        use_checkpoint_means: bool,
    ):
        # setup.py exports a tensor/primitive-only inference checkpoint.
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
        cfg = payload.get("config", {})
        patch_shapes = payload.get("patch_shapes")
        if patch_shapes is None:
            raise KeyError("shared patch checkpoint must contain 'patch_shapes'")
        patch_dims = [int(shape[2]) for shape in patch_shapes]

        if len(patch_dims) != len(self.extractors):
            raise ValueError(
                f"shared patch checkpoint has {len(patch_dims)} adapters, "
                f"but attack uses {len(self.extractors)} extractors"
            )

        self.shared_model = SharedPatchModel(
            patch_dims=patch_dims,
            shared_dim=int(cfg.get("shared_dim", 128)),
            grid_size=int(cfg.get("grid_size", 3)),
            hidden_dim=int(cfg.get("hidden_dim", 512)),
            dropout=float(cfg.get("dropout", 0.0)),
            pool_mlp_position=str(cfg.get("pool_mlp_position", "pre")),
        ).to(device)
        
        state_dict = payload["model_state_dict"]
        filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith("decoders.")}

        self.shared_model.load_state_dict(filtered_state_dict, strict=True)
        self.shared_model.eval().requires_grad_(False)

        means = payload.get("means", [None] * len(patch_dims))
        self.means: List[Optional[Tensor]] = []
        for mean in means:
            if use_checkpoint_means and mean is not None:
                self.means.append(torch.as_tensor(mean, device=device, dtype=torch.float32))
            else:
                self.means.append(None)

    def _load_linear_gcca_checkpoint(
        self,
        checkpoint_path: str,
        device: str,
        use_checkpoint_means: bool,
    ):
        self.checkpoint_kind = "linear_gcca"
        with np.load(checkpoint_path, allow_pickle=True) as payload:
            view_names = self._resolve_linear_view_names(payload)
            if "shared_grid" not in payload.files:
                raise KeyError("linear GCCA checkpoint must contain 'shared_grid'")

            shared_grid_arr = payload["shared_grid"]
            self.shared_grid = [int(shared_grid_arr[0]), int(shared_grid_arr[1])]
            self.means = []
            for view_name in view_names:
                a_key = f"A_{view_name}"
                mean_key = f"mean_{view_name}"
                grid_key = f"original_grid_{view_name}"
                if a_key not in payload.files:
                    raise KeyError(f"linear GCCA checkpoint is missing '{a_key}'")
                if grid_key not in payload.files:
                    raise KeyError(f"linear GCCA checkpoint is missing '{grid_key}'")

                self.linear_maps.append(
                    torch.tensor(payload[a_key], device=device, dtype=torch.float32)
                )
                self.original_grids.append([int(v) for v in payload[grid_key]])
                if use_checkpoint_means and mean_key in payload.files:
                    self.means.append(
                        torch.tensor(payload[mean_key], device=device, dtype=torch.float32)
                    )
                else:
                    self.means.append(None)

        if len(self.linear_maps) != len(self.extractors):
            raise ValueError(
                f"linear GCCA checkpoint has {len(self.linear_maps)} projection maps, "
                f"but attack uses {len(self.extractors)} extractors"
            )

    def _resolve_linear_view_names(self, payload) -> List[str]:
        available = [key[2:] for key in payload.files if key.startswith("A_")]
        if not available:
            raise KeyError("linear GCCA checkpoint must contain at least one 'A_<view>' matrix")

        resolved = []
        for model in self.extractors:
            preferred = self._preferred_view_name(model)
            if preferred in available:
                resolved.append(preferred)
            else:
                resolved = []
                break

        if resolved:
            return resolved

        if len(available) != len(self.extractors):
            raise ValueError(
                f"Cannot infer view order from checkpoint views={available} "
                f"for {len(self.extractors)} extractors"
            )
        return available

    def _preferred_view_name(self, model: BaseFeatureExtractor) -> str:
        class_name = model.__class__.__name__
        if "B16" in class_name:
            return "clip_b16"
        if "B32" in class_name:
            return "clip_b32"
        if "Laion" in class_name:
            return "clip_g14_laion2b"
        if "L336" in class_name:
            return "clip_l336"
        return class_name

    def _shared_reps(self, x: Tensor) -> List[Tensor]:
        if self.checkpoint_kind == "linear_gcca":
            return self._linear_gcca_reps(x)

        patch_inputs = []
        for index, model in enumerate(self.extractors):
            local_feature = self._extract_patch_tokens(model, x)
            mean = self.means[index]
            if mean is not None:
                # Eq. (2): Apply the same encoder-specific centering used
                # during shared-space training.
                # H_bar_m(x) = H_m(x) - μ_m.
                local_feature = local_feature - mean.to(local_feature.device, local_feature.dtype)[None, None, :]
            patch_inputs.append(local_feature)
        return self.shared_model(patch_inputs)

    def _linear_gcca_reps(self, x: Tensor) -> List[Tensor]:
        reps = []
        for index, model in enumerate(self.extractors):
            patch_tokens = self._extract_patch_tokens(model, x)
            patch_tokens = self._resample_tokens(
                patch_tokens,
                original_grid=self.original_grids[index],
                shared_grid=self.shared_grid,
            )
            mean = self.means[index]
            if mean is not None:
                patch_tokens = patch_tokens - mean.to(patch_tokens.device, patch_tokens.dtype)[None, None, :]

            projection = self.linear_maps[index].to(patch_tokens.device, patch_tokens.dtype)
            reps.append(patch_tokens @ projection)
        return reps

    def _resample_tokens(
        self,
        z: Tensor,
        original_grid: Sequence[int],
        shared_grid: Sequence[int],
    ) -> Tensor:
        b, p, d = z.shape
        h, w = int(original_grid[0]), int(original_grid[1])
        hs, ws = int(shared_grid[0]), int(shared_grid[1])
        if h * w != p:
            raise ValueError(f"grid={(h, w)} does not match patch count P={p}")

        z_map = z.reshape(b, h, w, d).permute(0, 3, 1, 2).contiguous()
        if (h, w) != (hs, ws):
            z_map = F.interpolate(
                z_map,
                size=(hs, ws),
                mode="bilinear",
                align_corners=False,
            )
        return z_map.permute(0, 2, 3, 1).contiguous().reshape(b, hs * ws, d)

    def _extract_patch_tokens(self, model: BaseFeatureExtractor, x: Tensor) -> Tensor:
        if hasattr(model, "normalizer") and hasattr(model, "model"):
            inputs = dict(pixel_values=model.normalizer(x.to(x.device)))
            outputs = model.model.vision_model(pixel_values=inputs["pixel_values"])
            return outputs.last_hidden_state[:, 1:, :]

        _, local_feature = model.global_local_features(x.to(x.device))
        return local_feature

    @torch.no_grad()
    def set_ground_truth(self, x: Tensor):
        self.ground_truth_shared = [rep.detach() for rep in self._shared_reps(x)]

    def forward(self, x: Tensor) -> Tensor:
        """Compute the shared-space alignment objective in Eq. (12)."""

        if not self.ground_truth_shared:
            raise RuntimeError("set_ground_truth must be called before SharedPatchCosineLoss.forward")

        # Compute Z_m(x_adv) for all M surrogate encoders.
        reps = self._shared_reps(x)
        similarities = []
        for adv_rep, tgt_rep in zip(reps, self.ground_truth_shared):
            adv_tokens = adv_rep.reshape(adv_rep.shape[0], -1, adv_rep.shape[-1])
            tgt_tokens = tgt_rep.reshape(tgt_rep.shape[0], -1, tgt_rep.shape[-1])

            # Eq. (12): Average sim(Z_m(x_adv)_{i,j},
            # Z_m(x_tgt)_{i,j}) over the H × W spatial positions.
            similarities.append(
                (F.normalize(adv_tokens, dim=-1) * F.normalize(tgt_tokens, dim=-1))
                .sum(dim=-1)
                .mean()
            )
        # Eq. (12): Average over all M surrogate encoders.
        return torch.stack(similarities).mean()


class EnsembleFeatureLoss_OT_foa_attack(nn.Module):
    def __init__(self, extractors: List[BaseFeatureExtractor],cluster_number=5):
        super(EnsembleFeatureLoss_OT_foa_attack, self).__init__()
        self.extractors = nn.ModuleList(extractors)
        self.ground_truth = []
        self.ground_truth_local = []
        self.previous_loss_list=[]
        self.previous_loss_local_list = []
        self.cluster_number = cluster_number


    @torch.no_grad()
    def set_ground_truth(self, x: Tensor):
        self.ground_truth.clear()
        self.ground_truth_local.clear()
        for model in self.extractors:
            x_tensor, x_embedding = model.global_local_features(x.to(x.device))
            x_embedding = x_embedding.squeeze(0)
            cluster_center = self.get_cluster_center(x_embedding,x.device).unsqueeze(0)
            self.ground_truth.append(x_tensor)
            self.ground_truth_local.append(cluster_center)

    def __call__(self, feature_dict: Dict[int, Tensor],feature_local_dict: Dict[int, Tensor], y: Any = None) -> Tensor:
        loss_list = []
        loss_local_list = []
        for index, model in enumerate(self.extractors):
            gt_local = self.ground_truth_local[index].squeeze(0)
            gt = self.ground_truth[index]
            feature = feature_dict[index].unsqueeze(0)
            feature_local = feature_local_dict[index].squeeze(0)
            # print("gt_local",gt_local.shape)
            # print("feature_local", feature_local.shape)
            local_loss = self.OT(gt_local, feature_local)
            
            # feat_loss = torch.mean(torch.sum(feature * gt, dim=1))
            feat_loss = self.OT(gt,feature)

            loss_list.append(feat_loss)
            loss_local_list.append(local_loss)

        total_losses = [
            loss_list[i] + 0.2 * loss_local_list[i]
            for i in range(len(self.extractors))
        ]
        # 初始化 previous_loss_list（首次）
        if len(self.previous_loss_list) == 0:
            self.previous_loss_list = [l.detach() for l in total_losses]

        weights = []
        for i in range(len(self.extractors)):
            ratio = total_losses[i].item() / (self.previous_loss_list[i].item() + 1e-8)
            weights.append(ratio)
            # 归一化 softmax 计算动态权重
        
        T = 1.0
        K = len(weights)
        weights_np = np.array(weights)
        weights_softmax = np.exp(weights_np / T)
        weights_softmax /= np.sum(weights_softmax)
        weights_softmax *= K  # 可选：缩放为 K


        # 初始化 previous_loss_list（首次）
        for i in range(len(self.extractors)):
            self.previous_loss_list[i] = total_losses[i].detach()

        # 加权总损失
        total_loss = sum(
            weights_softmax[i] * total_losses[i]
            for i in range(len(self.extractors))
        )
        return total_loss

    def get_cluster_center(self, embedding_img,device):
        # self.setup_seed(20)
        # for i in range(10):
        # np.random.seed(20)
        with suppress_output():
            cluster_ids_x, cluster_center = kmeans(
                X=embedding_img,
                num_clusters=self.cluster_number, # TODO
                distance='euclidean',
                device=device,
                iter_limit=100,  # 最大迭代次数，默认是 10
            )
            cluster_center = cluster_center.to(device)
        # print(cluster_ids_x)
        return cluster_center

    def OT(self, src_dis, tgt_dis):
        # print(src_dis.shape, tgt_dis.shape)
        src_dis_norm = F.normalize(src_dis, dim=1)
        tgt_dis_norm = F.normalize(tgt_dis, dim=1)
        sim = torch.einsum('md,nd->mn', src_dis_norm, tgt_dis_norm).contiguous()
        wdist = 1 - sim
        xx = torch.full((src_dis.shape[0],), 1.0 / src_dis.shape[0], dtype=sim.dtype, device=sim.device)
        yy = torch.full((tgt_dis.shape[0],), 1.0 / tgt_dis.shape[0], dtype=sim.dtype, device=sim.device)
        with torch.no_grad():
            KK = torch.exp(-wdist / 0.1)
            T = self.Sinkhorn(KK, xx, yy)
        if torch.isnan(T).any():
            return None
        sim_op = torch.sum(T * sim, dim=(0, 1))
        loss = torch.sum(sim_op)
        return loss

    def Sinkhorn(self, K, u, v):
        r = torch.ones_like(u)
        c = torch.ones_like(v)
        thresh = 1e-2
        for i in range(100):
            r0 = r
            r = u / (K @ c.unsqueeze(-1)).squeeze(-1)
            c = v / (K.t() @ r.unsqueeze(-1)).squeeze(-1)
            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break
        T = torch.outer(r, c) * K
        return T
