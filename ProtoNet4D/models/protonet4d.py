"""Paper-aligned implementation of the full ProtoNet4D model.

This file keeps the original implementation ideas, but renames the modules
and losses to match the terminology introduced in the paper:

- Category Prototype Segmentation Branch
- Affinity RandLA Backbone
- Semantic Prototype Alignment (SPA)
- Semantic-guided Motion Segmentation Branch
- Motion Memory Bank (MMB)
- Semantic Enhanced Learning (SEL)
- Motion Enhanced Learning (MEL)

The code also fixes several paper/code mismatches found in the original
`ablation_id=0` path:

1. The semantic-motion fusion now follows the paper form
   `MLP(alpha * motion || (1 - alpha) * semantic)`.
2. Non-movable categories permanently disable the dynamic memory slot.
3. The optimizer-facing modules are exposed with paper-aligned names.
4. The legacy support-query alignment regularizer is optional and disabled by
   default because it is not described explicitly in the paper text.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from paper_aligned_proto4d.models import pytorch_utils as pt_utils


def _get_movable_class_ids(dataset_name: str) -> Set[int]:
    dataset_name = dataset_name.lower()
    if dataset_name == "semantickitti":
        return {1, 2, 3, 4, 5, 6}
    if dataset_name == "nuscenes":
        return {2, 3, 4, 5, 6, 7, 9, 10}
    return set()


class CrossAttentionPrototypeAlignment(nn.Module):
    """Cross-attention prototype alignment following the paper formulation."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.prototype_query = nn.Linear(feature_dim, feature_dim, bias=False)
        self.query_key = nn.Conv1d(feature_dim, feature_dim, kernel_size=1, bias=False)
        self.query_value = nn.Conv1d(feature_dim, feature_dim, kernel_size=1, bias=False)
        self.output_projection = nn.Linear(feature_dim, feature_dim, bias=False)
        self.layer_norm = nn.LayerNorm(feature_dim)
        self.alignment_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        query_features: torch.Tensor,
        support_features: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        del support_features

        projected_prototypes = self.prototype_query(prototypes)
        query_keys = self.query_key(query_features).transpose(1, 2)
        query_values = self.query_value(query_features).transpose(1, 2)

        attention_scores = torch.matmul(
            projected_prototypes, query_keys.transpose(1, 2)
        ) / math.sqrt(self.feature_dim)
        attention_scores = F.softmax(attention_scores, dim=-1)

        aligned_delta = torch.matmul(attention_scores, query_values)
        aligned_delta = self.output_projection(aligned_delta)
        return self.layer_norm(prototypes + self.alignment_scale * aligned_delta)


class MotionEncoder(nn.Module):
    """Point-wise motion encoder used by the motion branch."""

    def __init__(self, in_channel: int, out_channel: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channel, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, out_channel, 1)
        self.bn3 = nn.BatchNorm1d(out_channel)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        return x


class AttentiveSalientPooling(nn.Module):
    """Salient feature aggregation in the paper-aligned Affinity RandLA backbone."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.fc = nn.Conv2d(d_in, d_in, (1, 1), bias=False)
        self.mlp = pt_utils.Conv2d(d_in, d_out, kernel_size=(1, 1), bn=True)

    def forward(self, feature_set: torch.Tensor) -> torch.Tensor:
        attention_activation = self.fc(feature_set)
        attention_scores = F.softmax(attention_activation, dim=3)
        aggregated = feature_set * attention_scores
        aggregated = torch.max(aggregated, dim=3, keepdim=True).values
        return self.mlp(aggregated)


class AffinityEncodingBlock(nn.Module):
    def __init__(self, d_out: int) -> None:
        super().__init__()
        self.mlp1 = pt_utils.Conv2d(10, d_out // 2, kernel_size=(1, 1), bn=True)
        self.att_pooling_1 = AttentiveSalientPooling(d_out, d_out // 2)
        self.mlp2 = pt_utils.Conv2d(d_out // 2, d_out // 2, kernel_size=(1, 1), bn=True)
        self.att_pooling_2 = AttentiveSalientPooling(d_out, d_out)

    def forward(
        self,
        xyz: torch.Tensor,
        feature: torch.Tensor,
        neigh_idx: torch.Tensor,
    ) -> torch.Tensor:
        feature_geometric_affinity = self.relative_pos_encoding(xyz, neigh_idx)
        feature_geometric_affinity = feature_geometric_affinity.permute((0, 3, 1, 2))
        feature_geometric_affinity = self.mlp1(feature_geometric_affinity)

        feature_neighbours = self.gather_neighbour(
            feature.squeeze(-1).permute((0, 2, 1)), neigh_idx
        )
        feature_neighbours = feature_neighbours.permute((0, 3, 1, 2))
        fused = torch.cat([feature_neighbours, feature_geometric_affinity], dim=1)
        pointwise_features = self.att_pooling_1(fused)

        feature_geometric_affinity = self.mlp2(feature_geometric_affinity)
        feature_neighbours = self.gather_neighbour(
            pointwise_features.squeeze(-1).permute((0, 2, 1)), neigh_idx
        )
        feature_neighbours = feature_neighbours.permute((0, 3, 1, 2))
        fused = torch.cat([feature_neighbours, feature_geometric_affinity], dim=1)
        return self.att_pooling_2(fused)

    def relative_pos_encoding(self, xyz: torch.Tensor, neigh_idx: torch.Tensor) -> torch.Tensor:
        neighbor_xyz = self.gather_neighbour(xyz, neigh_idx)
        xyz_tile = xyz.unsqueeze(2).repeat(1, 1, neigh_idx.shape[-1], 1)
        relative_xyz = xyz_tile - neighbor_xyz
        relative_dis = torch.sqrt(
            torch.sum(torch.pow(relative_xyz, 2), dim=-1, keepdim=True)
        )
        return torch.cat([relative_dis, relative_xyz, xyz_tile, neighbor_xyz], dim=-1)

    @staticmethod
    def gather_neighbour(pc: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
        batch_size = pc.shape[0]
        num_points = pc.shape[1]
        channels = pc.shape[2]
        index_input = neighbor_idx.reshape(batch_size, -1)
        features = torch.gather(
            pc, 1, index_input.unsqueeze(-1).repeat(1, 1, channels)
        )
        return features.reshape(batch_size, num_points, neighbor_idx.shape[-1], channels)


class AffinityResidualBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.mlp1 = pt_utils.Conv2d(d_in, d_out // 2, kernel_size=(1, 1), bn=True)
        self.affinity_encoding_block = AffinityEncodingBlock(d_out)
        self.mlp2 = pt_utils.Conv2d(
            d_out, d_out * 2, kernel_size=(1, 1), bn=True, activation=None
        )
        self.shortcut = pt_utils.Conv2d(
            d_in, d_out * 2, kernel_size=(1, 1), bn=True, activation=None
        )

    def forward(
        self,
        feature: torch.Tensor,
        xyz: torch.Tensor,
        neigh_idx: torch.Tensor,
    ) -> torch.Tensor:
        point_cloud_features = self.mlp1(feature)
        point_cloud_features = self.affinity_encoding_block(
            xyz, point_cloud_features, neigh_idx
        )
        point_cloud_features = self.mlp2(point_cloud_features)
        shortcut = self.shortcut(feature)
        return F.leaky_relu(point_cloud_features + shortcut, negative_slope=0.2)


class AffinityRandLABackbone(nn.Module):
    """Dynamic-affinity RandLA backbone used by the paper."""

    def __init__(self, d_in_channels: int, feature_dim: int, num_layers: int = 4, k: int = 16):
        super().__init__()
        self.k = k
        self.fc0 = pt_utils.Conv1d(d_in_channels, 8, kernel_size=1, bn=True)
        self.blocks = nn.ModuleList()
        d_in = 8
        for _ in range(num_layers):
            d_out = d_in * 2
            self.blocks.append(AffinityResidualBlock(d_in, d_out))
            d_in = 2 * d_out
        self.final_mapper = pt_utils.Conv1d(d_in, feature_dim, kernel_size=1, bn=True)

    @staticmethod
    def get_knn_idx(feature_tensor: torch.Tensor, k: int) -> torch.Tensor:
        feature_tensor = feature_tensor.permute(0, 2, 1)
        inner = -2 * torch.matmul(feature_tensor, feature_tensor.transpose(2, 1))
        squared_norm = torch.sum(feature_tensor ** 2, dim=2, keepdim=True)
        pairwise_distance = -squared_norm - inner - squared_norm.transpose(2, 1)
        return pairwise_distance.topk(k=k, dim=-1)[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xyz = x[:, :3, :]
        features = self.fc0(x)
        features = features.unsqueeze(3)
        xyz_transposed = xyz.permute(0, 2, 1)

        for layer_index, block in enumerate(self.blocks):
            if layer_index == 0:
                if x.shape[1] >= 7:
                    knn_input = x[:, 4:7, :]
                else:
                    knn_input = x[:, :3, :]
            else:
                knn_input = features.squeeze(3)
            neigh_idx = self.get_knn_idx(knn_input, self.k)
            features = block(features, xyz_transposed, neigh_idx)

        features = features.squeeze(3)
        return self.final_mapper(features)


class ProtoNet4D(nn.Module):
    """Full ProtoNet4D model aligned with the paper terminology."""

    def __init__(self, args) -> None:
        super().__init__()
        if getattr(args, "backbone", "randlanet") != "randlanet":
            raise ValueError(
                "The paper-aligned folder only supports the Affinity RandLA "
                "backbone used in the paper."
            )

        self.n_way = args.n_way
        self.k_shot = args.k_shot
        self.n_past_steps = args.n_past_steps
        self.feature_dim = args.output_dim
        self.n_points = args.pc_npts
        self.motion_alpha = getattr(args, "motion_alpha", 0.6)
        self.bank_momentum = 0.9
        self.dist_method = "cosine"
        self.temperature = 20.0
        self.use_semantic_prototype_alignment = getattr(args, "use_transformer", True)
        self.use_semantic_enhanced_learning = getattr(
            args, "use_supervise_prototype", True
        )
        self.use_motion_enhanced_learning = getattr(
            args, "use_motion_enhanced_learning", True
        )
        self.use_legacy_alignment_regularizer = getattr(
            args, "use_legacy_alignment_regularizer", False
        )
        self.movable_class_ids = _get_movable_class_ids(args.dataset)

        self.affinity_randla_backbone = AffinityRandLABackbone(
            d_in_channels=args.pc_in_dim,
            feature_dim=args.dgcnn_mlp_widths[-1],
            num_layers=4,
            k=args.dgcnn_k,
        )
        self.semantic_projection = nn.Sequential(
            nn.Conv1d(256, self.feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.feature_dim),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.semantic_prototype_alignment = CrossAttentionPrototypeAlignment(
            self.feature_dim
        )

        self.motion_residual_encoder = MotionEncoder(
            self.n_past_steps, self.feature_dim
        )
        self.semantic_motion_fuser = nn.Sequential(
            nn.Conv1d(self.feature_dim * 2, self.feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.feature_dim),
            nn.ReLU(),
        )
        self.motion_state_projection_head = nn.Sequential(
            nn.Conv1d(self.feature_dim, self.feature_dim, 1, bias=False),
            nn.BatchNorm1d(self.feature_dim),
            nn.ReLU(),
            nn.Conv1d(self.feature_dim, self.feature_dim, 1, bias=False),
        )

        self.motion_memory_bank: Dict[int, Dict[str, torch.Tensor]] = {}

    def _extract_branch_features(
        self, point_tensor: torch.Tensor
    ) -> Sequence[torch.Tensor]:
        semantic_input = point_tensor[:, :-self.n_past_steps, :]
        motion_input = point_tensor[:, -self.n_past_steps :, :]
        semantic_features = self.semantic_projection(
            self.affinity_randla_backbone(semantic_input)
        )
        motion_features = self.motion_residual_encoder(motion_input)
        return semantic_features, motion_features

    @staticmethod
    def _masked_average_pool(features: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        masks = masks.unsqueeze(2)
        return torch.sum(features * masks, dim=3) / (masks.sum(dim=3) + 1e-5)

    def _prototype_similarity(
        self,
        point_features: torch.Tensor,
        prototype: torch.Tensor,
        scale: float | None = None,
    ) -> torch.Tensor:
        if scale is None:
            scale = self.temperature
        return F.cosine_similarity(
            point_features, prototype[None, ..., None], dim=1
        ) * scale

    def _batched_prototype_similarity(
        self,
        point_features: torch.Tensor,
        batched_prototype: torch.Tensor,
        scale: float | None = None,
    ) -> torch.Tensor:
        if scale is None:
            scale = self.temperature
        return F.cosine_similarity(
            point_features, batched_prototype[..., None], dim=1
        ) * scale

    def _build_semantic_prototypes(
        self,
        support_semantic_features: torch.Tensor,
        support_semantic_masks: torch.Tensor,
    ) -> List[torch.Tensor]:
        foreground_mask = support_semantic_masks
        background_mask = torch.logical_not(support_semantic_masks)

        support_foreground_features = self._masked_average_pool(
            support_semantic_features, foreground_mask
        )
        support_background_features = self._masked_average_pool(
            support_semantic_features, background_mask
        )

        foreground_prototypes = [
            support_foreground_features[way_index, ...].sum(dim=0) / self.k_shot
            for way_index in range(self.n_way)
        ]
        background_prototype = support_background_features.sum(dim=(0, 1)) / (
            self.n_way * self.k_shot
        )
        return [background_prototype] + foreground_prototypes

    def _align_semantic_prototypes(
        self,
        query_semantic_features: torch.Tensor,
        support_semantic_features: torch.Tensor,
        semantic_prototypes: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        prototype_tensor = torch.stack(list(semantic_prototypes), dim=0)
        if not self.use_semantic_prototype_alignment:
            return prototype_tensor.unsqueeze(0).repeat(
                query_semantic_features.shape[0], 1, 1
            )

        prototype_tensor = prototype_tensor.unsqueeze(0).repeat(
            query_semantic_features.shape[0], 1, 1
        )
        support_context = support_semantic_features.mean(1)
        return self.semantic_prototype_alignment(
            query_semantic_features, support_context, prototype_tensor
        )

    def _semantic_enhanced_learning_loss(
        self,
        aligned_semantic_prototypes: torch.Tensor,
        support_semantic_features: torch.Tensor,
        support_foreground_mask: torch.Tensor,
        support_background_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_semantic_enhanced_learning:
            return torch.zeros((), device=support_semantic_features.device)

        prototype_bank = aligned_semantic_prototypes.mean(dim=0)
        loss = torch.zeros((), device=support_semantic_features.device)
        for way_index in range(self.n_way):
            prototypes = [prototype_bank[0], prototype_bank[way_index + 1]]
            for shot_index in range(self.k_shot):
                support_feature = support_semantic_features[way_index, shot_index].unsqueeze(0)
                logits = torch.stack(
                    [
                        self._prototype_similarity(support_feature, prototype)
                        for prototype in prototypes
                    ],
                    dim=1,
                )
                support_label = torch.full_like(
                    support_foreground_mask[way_index, shot_index],
                    255,
                    device=support_feature.device,
                ).long()
                support_label[support_foreground_mask[way_index, shot_index] == 1] = 1
                support_label[support_background_mask[way_index, shot_index] == 1] = 0
                loss = loss + F.cross_entropy(
                    logits, support_label.unsqueeze(0), ignore_index=255
                ) / self.k_shot / self.n_way
        return loss

    def _support_query_alignment_regularizer(
        self,
        query_semantic_features: torch.Tensor,
        semantic_logits: torch.Tensor,
        support_semantic_features: torch.Tensor,
        support_foreground_mask: torch.Tensor,
        support_background_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_legacy_alignment_regularizer:
            return torch.zeros((), device=query_semantic_features.device)

        prediction_mask = semantic_logits.argmax(dim=1, keepdim=True)
        binary_masks = [prediction_mask == index for index in range(1 + self.n_way)]
        skipped_ways = [
            index for index in range(self.n_way) if binary_masks[index + 1].sum() == 0
        ]
        prediction_mask = torch.stack(binary_masks, dim=1).float()
        query_prototypes = torch.sum(
            query_semantic_features.unsqueeze(1) * prediction_mask, dim=(0, 3)
        ) / (prediction_mask.sum(dim=(0, 3)) + 1e-5)

        loss = torch.zeros((), device=query_semantic_features.device)
        for way_index in range(self.n_way):
            if way_index in skipped_ways:
                continue
            semantic_prototypes = [
                query_prototypes[0],
                query_prototypes[way_index + 1],
            ]
            for shot_index in range(self.k_shot):
                support_feature = support_semantic_features[way_index, shot_index].unsqueeze(0)
                aligned = self.semantic_prototype_alignment(
                    support_feature,
                    query_semantic_features.mean(0).unsqueeze(0),
                    torch.stack(semantic_prototypes, dim=0).unsqueeze(0),
                )
                logits = torch.stack(
                    [
                        self._prototype_similarity(support_feature, aligned[0, 0]),
                        self._prototype_similarity(support_feature, aligned[0, 1]),
                    ],
                    dim=1,
                )
                support_label = torch.full_like(
                    support_foreground_mask[way_index, shot_index],
                    255,
                    device=support_feature.device,
                ).long()
                support_label[support_foreground_mask[way_index, shot_index] == 1] = 1
                support_label[support_background_mask[way_index, shot_index] == 1] = 0
                loss = loss + F.cross_entropy(
                    logits, support_label.unsqueeze(0), ignore_index=255
                ) / self.k_shot / self.n_way
        return loss

    def _fuse_semantic_and_motion_features(
        self,
        semantic_features: torch.Tensor,
        motion_features: torch.Tensor,
    ) -> torch.Tensor:
        fused_input = torch.cat(
            [
                self.motion_alpha * motion_features,
                (1.0 - self.motion_alpha) * semantic_features,
            ],
            dim=1,
        )
        return self.semantic_motion_fuser(fused_input)

    def _empty_memory_slot(self, device: torch.device, movable: bool) -> Dict[str, torch.Tensor]:
        dynamic_seed = (
            torch.randn(self.feature_dim, device=device) * 0.1
            if movable
            else torch.zeros(self.feature_dim, device=device)
        )
        return {
            "background": torch.zeros(self.feature_dim, device=device),
            "static": torch.zeros(self.feature_dim, device=device),
            "dynamic": dynamic_seed,
        }

    def _is_movable_class(self, class_id: int) -> bool:
        return class_id in self.movable_class_ids

    def _update_motion_memory_bank(
        self,
        class_id: int,
        current_state_prototypes: Dict[str, torch.Tensor],
    ) -> None:
        movable = self._is_movable_class(class_id)
        if class_id not in self.motion_memory_bank:
            device = current_state_prototypes["static"].device
            self.motion_memory_bank[class_id] = self._empty_memory_slot(device, movable)

        for state_name in ["background", "static", "dynamic"]:
            if state_name == "dynamic" and not movable:
                self.motion_memory_bank[class_id]["dynamic"] = torch.zeros(
                    self.feature_dim,
                    device=current_state_prototypes["static"].device,
                )
                continue

            if current_state_prototypes[state_name].abs().sum() <= 1e-6:
                continue

            old_value = self.motion_memory_bank[class_id][state_name]
            new_value = current_state_prototypes[state_name].detach()
            self.motion_memory_bank[class_id][state_name] = (
                self.bank_momentum * old_value + (1.0 - self.bank_momentum) * new_value
            )

    def _build_motion_memory_prototypes(
        self,
        projected_support_features: torch.Tensor,
        support_semantic_masks: torch.Tensor,
        support_motion_labels: torch.Tensor,
        sampled_classes: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        motion_memory_entries: List[Dict[str, torch.Tensor]] = []
        for way_index in range(self.n_way):
            class_id = sampled_classes[way_index].item()
            flattened_features = projected_support_features[way_index].permute(0, 2, 1).reshape(
                -1, self.feature_dim
            )
            foreground_mask = (support_semantic_masks[way_index] == 1).view(-1)
            motion_mask = (support_motion_labels[way_index] == 1).view(-1)
            background_mask = (support_semantic_masks[way_index] == 0).view(-1)
            static_mask = foreground_mask & (motion_mask == 0)
            dynamic_mask = foreground_mask & (motion_mask == 1)

            current_state_prototypes = {
                "background": (
                    flattened_features[background_mask].mean(0)
                    if background_mask.sum() > 0
                    else torch.zeros(self.feature_dim, device=projected_support_features.device)
                ),
                "static": (
                    flattened_features[static_mask].mean(0)
                    if static_mask.sum() > 0
                    else torch.zeros(self.feature_dim, device=projected_support_features.device)
                ),
                "dynamic": (
                    flattened_features[dynamic_mask].mean(0)
                    if dynamic_mask.sum() > 0 and self._is_movable_class(class_id)
                    else torch.zeros(self.feature_dim, device=projected_support_features.device)
                ),
            }
            self._update_motion_memory_bank(class_id, current_state_prototypes)
            motion_memory_entries.append(self.motion_memory_bank[class_id])
        return motion_memory_entries

    def _motion_enhanced_learning_loss(
        self,
        fused_support_features: torch.Tensor,
        fused_query_features: torch.Tensor,
        support_semantic_masks: torch.Tensor,
        support_motion_labels: torch.Tensor,
        query_semantic_labels: torch.Tensor,
        query_motion_labels: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_motion_enhanced_learning:
            return torch.zeros((), device=fused_query_features.device)

        state_aware_prototypes: List[torch.Tensor] = []
        flattened_support_features = fused_support_features.permute(0, 1, 3, 2).reshape(
            -1, self.feature_dim
        )
        background_mask = support_semantic_masks.reshape(-1) == 0
        background_prototype = (
            flattened_support_features[background_mask].mean(0)
            if background_mask.sum() > 0
            else torch.zeros(self.feature_dim, device=fused_query_features.device)
        )
        state_aware_prototypes.append(background_prototype)

        for way_index in range(self.n_way):
            features_for_way = fused_support_features[way_index].permute(0, 2, 1).reshape(
                -1, self.feature_dim
            )
            foreground_mask = (support_semantic_masks[way_index] == 1).view(-1)
            motion_mask = (support_motion_labels[way_index] == 1).view(-1)
            static_mask = foreground_mask & (motion_mask == 0)
            dynamic_mask = foreground_mask & (motion_mask == 1)

            static_prototype = (
                features_for_way[static_mask].mean(0)
                if static_mask.sum() > 0
                else torch.zeros(self.feature_dim, device=fused_query_features.device)
            )
            dynamic_prototype = (
                features_for_way[dynamic_mask].mean(0)
                if dynamic_mask.sum() > 0
                else torch.zeros(self.feature_dim, device=fused_query_features.device)
            )
            state_aware_prototypes.extend([static_prototype, dynamic_prototype])

        state_aware_prototypes = torch.stack(state_aware_prototypes)
        logits = F.cosine_similarity(
            fused_query_features.unsqueeze(2),
            state_aware_prototypes.t()[None, :, :, None],
            dim=1,
        ) * 10.0

        state_aware_targets = torch.zeros_like(query_semantic_labels)
        for way_index in range(self.n_way):
            is_current_way = query_semantic_labels == (way_index + 1)
            state_aware_targets[is_current_way & (query_motion_labels == 0)] = 1 + 2 * way_index
            state_aware_targets[is_current_way & (query_motion_labels == 1)] = 1 + 2 * way_index + 1
        return F.cross_entropy(logits, state_aware_targets)

    def forward(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_motion: torch.Tensor,
        support_state_labels: torch.Tensor,
        query_x: torch.Tensor,
        query_y: torch.Tensor,
        query_motion: torch.Tensor,
        query_state_labels: torch.Tensor,
        sampled_classes: torch.Tensor,
    ) -> Sequence[torch.Tensor]:
        del support_state_labels, query_state_labels

        flattened_support_x = support_x.view(-1, support_x.shape[2], support_x.shape[3])
        support_semantic_features, support_motion_features = self._extract_branch_features(
            flattened_support_x
        )
        query_semantic_features, query_motion_features = self._extract_branch_features(query_x)

        support_semantic_features = support_semantic_features.view(
            self.n_way, self.k_shot, -1, self.n_points
        )
        support_foreground_mask = support_y
        support_background_mask = torch.logical_not(support_y)

        semantic_prototypes = self._build_semantic_prototypes(
            support_semantic_features, support_y
        )
        aligned_semantic_prototypes = self._align_semantic_prototypes(
            query_semantic_features, support_semantic_features, semantic_prototypes
        )

        semantic_logits = torch.stack(
            [
                self._batched_prototype_similarity(
                    query_semantic_features,
                    aligned_semantic_prototypes[:, prototype_index, :],
                )
                for prototype_index in range(aligned_semantic_prototypes.shape[1])
            ],
            dim=1,
        )

        semantic_enhancement_loss = self._semantic_enhanced_learning_loss(
            aligned_semantic_prototypes,
            support_semantic_features,
            support_foreground_mask,
            support_background_mask,
        )
        semantic_enhancement_loss = semantic_enhancement_loss + self._support_query_alignment_regularizer(
            query_semantic_features,
            semantic_logits,
            support_semantic_features,
            support_foreground_mask,
            support_background_mask,
        )

        support_motion_features = support_motion_features.view(
            self.n_way, self.k_shot, -1, self.n_points
        )
        support_fused_features = self._fuse_semantic_and_motion_features(
            support_semantic_features.view(-1, self.feature_dim, self.n_points),
            support_motion_features.view(-1, self.feature_dim, self.n_points),
        ).view(self.n_way, self.k_shot, -1, self.n_points)
        query_fused_features = self._fuse_semantic_and_motion_features(
            query_semantic_features, query_motion_features
        )

        motion_enhancement_loss = self._motion_enhanced_learning_loss(
            support_fused_features,
            query_fused_features,
            support_y,
            support_motion,
            query_y,
            query_motion,
        )

        projected_support_features = self.motion_state_projection_head(
            support_fused_features.view(-1, self.feature_dim, self.n_points)
        ).view(self.n_way, self.k_shot, -1, self.n_points)
        projected_query_features = self.motion_state_projection_head(query_fused_features)

        motion_memory_entries = self._build_motion_memory_prototypes(
            projected_support_features, support_y, support_motion, sampled_classes
        )
        motion_logits = []
        for way_index in range(self.n_way):
            class_id = sampled_classes[way_index].item()
            memory_entry = motion_memory_entries[way_index]
            prototype_stack = torch.stack(
                [
                    memory_entry["background"],
                    memory_entry["static"],
                    memory_entry["dynamic"],
                ],
                dim=0,
            )
            logits = F.cosine_similarity(
                projected_query_features.unsqueeze(1),
                prototype_stack.unsqueeze(0).unsqueeze(-1),
                dim=2,
            ) * self.temperature
            if not self._is_movable_class(class_id):
                logits[:, 2, :] = -1e9
            motion_logits.append(logits)

        motion_logits = torch.stack(motion_logits, dim=1)
        auxiliary_loss = semantic_enhancement_loss + motion_enhancement_loss
        return semantic_logits, motion_logits, auxiliary_loss
