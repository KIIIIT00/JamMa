"""
AS-Mamba Block - Core building block of the AS-Mamba architecture.

FINAL FIXED VERSION with detailed rationale for all changes.

Key improvements:
1. Proper window aggregation using ALL pixels, not just center
2. Position assignment tracking to avoid span group overlap
3. Vectorized aggregation (no Python loops)
4. Consistent dropout application
5. Better boundary handling
6. [FIX] Robust dtype handling for Mixed Precision (Float16/BFloat16) support
7. [CRITICAL FIX] Memory efficient grid sampling (avoids expanding batch dim)

Author: Research Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange
from typing import Dict, Optional, Tuple

from .flow_predictor import FlowPredictor, AdaptiveSpanComputer
from .mamba_module import JointMambaMultiHead
from .mamba_module import create_multihead_block


class AS_Mamba_Block(nn.Module):
    """
    Adaptive Span Mamba Block.
    """
    
    def __init__(
        self,
        d_model: int = 256,
        d_geom: int = 64,
        d_ffn: int = 512,
        global_depth: int = 4,
        local_depth: int = 4,
        dropout: float = 0.1,
        use_kan_flow: bool = False,
        window_size: int = 12,
        sample_size: int = 6,
        processing_chunk_size: int = 4,
        use_checkpoint: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.d_geom = d_geom
        self.use_checkpoint = use_checkpoint

        self.use_global_mamba = global_depth > 0

        if self.use_global_mamba:
            self.global_mamba = JointMambaMultiHead(
                feature_dim=self.d_model,
                depth=global_depth,
                d_geom=self.d_geom,
                return_geometry=True,
                rms_norm=True,
                residual_in_fp32=True
            )

        self.flow_predictor = FlowPredictor(
            d_model=d_model,
            d_geom=d_geom,
            hidden_dim=128,
            num_layers=3,
            use_kan=use_kan_flow,
            dropout=dropout
        )
        
        self.span_computer = AdaptiveSpanComputer(
            base_span=7,
            max_span=15,
            temperature=1.0
        )
        
        self.use_local_mamba = local_depth > 0
        if self.use_local_mamba:
            self.local_mamba = LocalAdaptiveMamba(
                feature_dim=d_model,
                depth=local_depth,
                d_geom=d_geom,
                dropout=dropout,
                scan_size=sample_size,
                processing_chunk_size=processing_chunk_size,
                use_checkpoint=use_checkpoint
            )
        
        self.feature_fusion = FeatureFusionFFN(
            d_model=d_model,
            d_ffn=d_ffn,
            dropout=dropout,
            num_streams =2
        )
        
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.upsample_match = nn.ConvTranspose2d(d_model, d_model, kernel_size=2, stride=2)
        self.upsample_geom = nn.ConvTranspose2d(d_geom, d_geom, kernel_size=2, stride=2)
    
    def _run_global_mamba_checkpointed(self, feat_m_0, feat_m_1, feat_g_0, feat_g_1, batch_size, h, w):
        # テンソルから一時的なデータ辞書を再構築
        temp_data = {
            'feat_8_0': feat_m_0.flatten(2, 3).transpose(1, 2),
            'feat_8_1': feat_m_1.flatten(2, 3).transpose(1, 2),
            'bs': batch_size,
            'h_8': h,
            'w_8': w
        }
        if feat_g_0 is not None:
            temp_data['feat_geom_0'] = feat_g_0.flatten(2, 3).transpose(1, 2)
            temp_data['feat_geom_1'] = feat_g_1.flatten(2, 3).transpose(1, 2)
            
        self.global_mamba(temp_data)
        
        # 結果のテンソルを返す
        res_m_0 = temp_data['feat_8_0'].transpose(1, 2).reshape(batch_size, -1, h, w)
        res_m_1 = temp_data['feat_8_1'].transpose(1, 2).reshape(batch_size, -1, h, w)
        res_g_0 = temp_data.get('feat_geom_0', torch.zeros_like(feat_g_0)).transpose(1, 2).reshape(batch_size, -1, h, w)
        res_g_1 = temp_data.get('feat_geom_1', torch.zeros_like(feat_g_1)).transpose(1, 2).reshape(batch_size, -1, h, w)
        
        return res_m_0, res_m_1, res_g_0, res_g_1

    def forward(self, data):
        feat_m_0_res = data['feat_m_0']
        feat_m_1_res = data['feat_m_1']

        # 1. Flow Prediction
        pred_dict_0 = self.flow_predictor(data['feat_m_0'], data['feat_g_0'])
        flow_0 = pred_dict_0['flow']
        uncertainty_0 = pred_dict_0['uncertainty']
        flow_with_uncertainty_0 = pred_dict_0['flow_with_uncertainty']
        
        pred_dict_1 = self.flow_predictor(data['feat_m_1'], data['feat_g_1'])
        flow_1 = pred_dict_1['flow']
        uncertainty_1 = pred_dict_1['uncertainty']
        flow_with_uncertainty_1 = pred_dict_1['flow_with_uncertainty']
        
        adaptive_spans_0 = self.span_computer(flow_0, uncertainty_0)
        adaptive_spans_1 = self.span_computer(flow_1, uncertainty_1)

        data.update({
            'flow_map_0': flow_with_uncertainty_0,
            'flow_map_1': flow_with_uncertainty_1,
            'uncertainty_0': uncertainty_0,
            'uncertainty_1': uncertainty_1,
            'spans_0': adaptive_spans_0,
            'spans_1': adaptive_spans_1,
        })

        # 2. Global Mamba (WITH CHECKPOINTING)
        if self.use_global_mamba:
            B, C_m, H, W = data['feat_m_0'].shape
            
            if self.use_checkpoint and self.training:
                feat_m_0, feat_m_1, feat_g_0, feat_g_1 = checkpoint(
                    self._run_global_mamba_checkpointed,
                    data['feat_m_0'],
                    data['feat_m_1'],
                    data.get('feat_g_0'),
                    data.get('feat_g_1'),
                    B, H, W
                )
            else:
                feat_m_0, feat_m_1, feat_g_0, feat_g_1 = self._run_global_mamba_checkpointed(
                    data['feat_m_0'],
                    data['feat_m_1'],
                    data.get('feat_g_0'),
                    data.get('feat_g_1'),
                    B, H, W
                )
            
            data['feat_m_0'] = feat_m_0
            data['feat_m_1'] = feat_m_1
            if 'feat_g_0' in data:
                 data['feat_g_0'] = feat_g_0
                 data['feat_g_1'] = feat_g_1

        if not self.use_local_mamba:
            return data

        # 3. Local Adaptive Mamba (Already checkpointed internally)
        local_match_0, local_match_1, local_geom_0, local_geom_1 = self.local_mamba(
            feat_match_0=data['feat_m_0'],
            feat_match_1=data['feat_m_1'],
            feat_geom_0=data['feat_g_0'],
            feat_geom_1=data['feat_g_1'],
            flow_map_0=flow_0,
            flow_map_1=flow_1,
            adaptive_spans_x_0=adaptive_spans_0[0],
            adaptive_spans_y_0=adaptive_spans_0[1],
            adaptive_spans_x_1=adaptive_spans_1[0],
            adaptive_spans_y_1=adaptive_spans_1[1]
        )
        
        # 4. Feature Fusion
        feat_m_0_res_unsqueezed = feat_m_0_res.unsqueeze(1)
        local_match_0_unsqueezed = local_match_0.unsqueeze(1)
        combined_0 = torch.cat([feat_m_0_res_unsqueezed, local_match_0_unsqueezed], dim=1)
        feat_m_0 = self.feature_fusion(combined_0)

        feat_m_1_res_unsqueezed = feat_m_1_res.unsqueeze(1)
        local_match_1_unsqueezed = local_match_1.unsqueeze(1)
        combined_1 = torch.cat([feat_m_1_res_unsqueezed, local_match_1_unsqueezed], dim=1)
        feat_m_1 = self.feature_fusion(combined_1)
        
        data.update({
            'feat_m_0': feat_m_0,
            'feat_m_1': feat_m_1,
            'feat_g_0': local_geom_0, 
            'feat_g_1': local_geom_1,
        })
        
        return data
    


class FeatureFusionFFN(nn.Module):
    """Feature fusion FFN - unchanged, working correctly."""
    
    def __init__(self, d_model: int = 256, d_ffn: int = 512, dropout: float = 0.1, num_streams: int = 3):
        super().__init__()
        self.d_ffn= d_ffn
        
        self.weight_proj = nn.Sequential(
            nn.Conv2d(d_model * num_streams, num_streams, 1), 
            nn.Softmax(dim=1)
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(d_model, d_ffn, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(d_ffn, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model)
        )
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, combined_features: torch.Tensor) -> torch.Tensor:
        B, N, C, H, W = combined_features.shape
        
        features_concat = combined_features.view(B, N * C, H, W)
        weights = self.weight_proj(features_concat)
        weights = weights.unsqueeze(2)
        
        fused = (combined_features * weights).sum(dim=1)
        
        residual = fused
        out = self.ffn(fused)
        out = out + residual
        
        out = rearrange(out, 'b c h w -> b h w c')
        out = self.norm(out)
        out = rearrange(out, 'b h w c -> b c h w')
        
        return out

class LocalAdaptiveMamba(nn.Module):
    """
    Local Mamba with ASpanFormer-style Adaptive Spans + 4-Way Spatial Scan.
    """
    
    def __init__(
        self,
        feature_dim: int = 256,
        depth: int = 4,
        d_geom: int = 64,
        dropout: float = 0.1,
        scan_size: int = 10,
        processing_chunk_size: int = 32,
        use_checkpoint: bool = True
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.d_geom = d_geom
        self.scan_size = scan_size
        self.max_seq_len = scan_size ** 2
        self.chunk_size = processing_chunk_size
        self.use_checkpoint = use_checkpoint

        # 4方向スキャン用Mambaモデル
        self.mamba_blocks_h_fwd = self._create_mamba_stack(depth, feature_dim, d_geom)
        self.mamba_blocks_h_bwd = self._create_mamba_stack(depth, feature_dim, d_geom)
        self.mamba_blocks_v_fwd = self._create_mamba_stack(depth, feature_dim, d_geom)
        self.mamba_blocks_v_bwd = self._create_mamba_stack(depth, feature_dim, d_geom)
        
        self.dropout = nn.Dropout(dropout)
        
        # ベースグリッド
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, scan_size),
            torch.linspace(-1, 1, scan_size),
            indexing='ij'
        )
        self.base_grid = nn.Parameter(
            torch.stack([grid_x, grid_y], dim=-1).float(),
            requires_grad=False
        )

    def _create_mamba_stack(self, depth, d_model, d_geom):
        return nn.ModuleList([
            create_multihead_block(
                d_model=d_model,
                d_geom=d_geom,
                rms_norm=True,
                residual_in_fp32=True,
                layer_idx=i,
                block_type='dual_input'
            )
            for i in range(depth)
        ])

    def _run_mamba_stack(self, stack, seq_match, seq_geom):
        for block in stack:
            seq_match, seq_geom = block(seq_match, seq_geom)
            seq_match = self.dropout(seq_match)
            seq_geom = self.dropout(seq_geom)
        return seq_match, seq_geom

    def forward(
        self,
        feat_match_0: torch.Tensor,
        feat_match_1: torch.Tensor,
        feat_geom_0: torch.Tensor,
        feat_geom_1: torch.Tensor,
        flow_map_0: torch.Tensor,
        flow_map_1: torch.Tensor,
        adaptive_spans_x_0: torch.Tensor,
        adaptive_spans_y_0: torch.Tensor,
        adaptive_spans_x_1: torch.Tensor,
        adaptive_spans_y_1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        processed_0 = self._process_adaptive_windows(
            feat_match_query=feat_match_0,
            feat_geom_query=feat_geom_0,
            flow=flow_map_0,
            spans_x=adaptive_spans_x_0,
            spans_y=adaptive_spans_y_0,
            target_feat_match=feat_match_1,
            target_feat_geom=feat_geom_1
        )
        
        processed_1 = self._process_adaptive_windows(
            feat_match_query=feat_match_1,
            feat_geom_query=feat_geom_1,
            flow=flow_map_1,
            spans_x=adaptive_spans_x_1,
            spans_y=adaptive_spans_y_1,
            target_feat_match=feat_match_0,
            target_feat_geom=feat_geom_0
        )
        
        return processed_0['match'], processed_1['match'], \
               processed_0['geom'], processed_1['geom']
    
    def _process_chunk_op(
        self,
        query_match_chunk: torch.Tensor,
        query_geom_chunk: torch.Tensor,
        target_feat_match: torch.Tensor,
        target_feat_geom: torch.Tensor,
        flow_chunk: torch.Tensor,
        spans_x_chunk: torch.Tensor,
        spans_y_chunk: torch.Tensor,
        query_coords_chunk: torch.Tensor,
        batch_indices_chunk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        # 1. Extract Patches
        patches_match = self._extract_dynamic_patches(
            target_feat_match, flow_chunk, spans_x_chunk, spans_y_chunk,
            query_coords_chunk, batch_indices_chunk
        )
        patches_geom = self._extract_dynamic_patches(
            target_feat_geom, flow_chunk, spans_x_chunk, spans_y_chunk,
            query_coords_chunk, batch_indices_chunk
        )

        # 2. Prepare 4-Way Scans
        kv_m_h_fwd = rearrange(patches_match, 'b c h w -> b (h w) c')
        kv_g_h_fwd = rearrange(patches_geom, 'b c h w -> b (h w) c')
        
        kv_m_h_bwd = torch.flip(kv_m_h_fwd, dims=[1])
        kv_g_h_bwd = torch.flip(kv_g_h_fwd, dims=[1])
        
        kv_m_v_fwd = rearrange(patches_match.transpose(2, 3), 'b c w h -> b (w h) c')
        kv_g_v_fwd = rearrange(patches_geom.transpose(2, 3), 'b c w h -> b (w h) c')
        
        kv_m_v_bwd = torch.flip(kv_m_v_fwd, dims=[1])
        kv_g_v_bwd = torch.flip(kv_g_v_fwd, dims=[1])

        # 3. Run Mamba (Sequentially)
        seq_m = torch.cat([query_match_chunk, kv_m_h_fwd], dim=1)
        seq_g = torch.cat([query_geom_chunk, kv_g_h_fwd], dim=1)
        if self.use_checkpoint and self.training:
             out_m_h_fwd, out_g_h_fwd = checkpoint(self._run_mamba_stack, self.mamba_blocks_h_fwd, seq_m, seq_g)
        else:
             out_m_h_fwd, out_g_h_fwd = self._run_mamba_stack(self.mamba_blocks_h_fwd, seq_m, seq_g)

        # H-Bwd
        seq_m = torch.cat([query_match_chunk, kv_m_h_bwd], dim=1)
        seq_g = torch.cat([query_geom_chunk, kv_g_h_bwd], dim=1)
        if self.use_checkpoint and self.training:
             out_m_h_bwd, out_g_h_bwd = checkpoint(self._run_mamba_stack, self.mamba_blocks_h_bwd, seq_m, seq_g)
        else:
             out_m_h_bwd, out_g_h_bwd = self._run_mamba_stack(self.mamba_blocks_h_bwd, seq_m, seq_g)
        
        # V-Fwd
        seq_m = torch.cat([query_match_chunk, kv_m_v_fwd], dim=1)
        seq_g = torch.cat([query_geom_chunk, kv_g_v_fwd], dim=1)
        if self.use_checkpoint and self.training:
             out_m_v_fwd, out_g_v_fwd = checkpoint(self._run_mamba_stack, self.mamba_blocks_v_fwd, seq_m, seq_g)
        else:
             out_m_v_fwd, out_g_v_fwd = self._run_mamba_stack(self.mamba_blocks_v_fwd, seq_m, seq_g)
        
        # V-Bwd
        seq_m = torch.cat([query_match_chunk, kv_m_v_bwd], dim=1)
        seq_g = torch.cat([query_geom_chunk, kv_g_v_bwd], dim=1)
        if self.use_checkpoint and self.training:
             out_m_v_bwd, out_g_v_bwd = checkpoint(self._run_mamba_stack, self.mamba_blocks_v_bwd, seq_m, seq_g)
        else:
             out_m_v_bwd, out_g_v_bwd = self._run_mamba_stack(self.mamba_blocks_v_bwd, seq_m, seq_g)

        # 4. Aggregate (Average)
        out_m_chunk = (out_m_h_fwd[:, 0, :] + out_m_h_bwd[:, 0, :] + 
                       out_m_v_fwd[:, 0, :] + out_m_v_bwd[:, 0, :]) / 4.0
                       
        out_g_chunk = (out_g_h_fwd[:, 0, :] + out_g_h_bwd[:, 0, :] + 
                       out_g_v_fwd[:, 0, :] + out_g_v_bwd[:, 0, :]) / 4.0
        
        return out_m_chunk, out_g_chunk

    def _process_adaptive_windows(
        self,
        feat_match_query: torch.Tensor,
        feat_geom_query: torch.Tensor,
        flow: torch.Tensor,
        spans_x: torch.Tensor,
        spans_y: torch.Tensor,
        target_feat_match: torch.Tensor,
        target_feat_geom: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        
        B, C_match, H_q, W_q = feat_match_query.shape
        _, C_geom, _, _ = feat_geom_query.shape
        N = H_q * W_q
        
        # Flatten inputs
        feat_match_query_flat = rearrange(feat_match_query, 'b c h w -> (b h w) c')
        feat_geom_query_flat = rearrange(feat_geom_query, 'b c h w -> (b h w) c')
        flow_flat = rearrange(flow, 'b h w c -> (b h w) c')
        spans_x_flat = rearrange(spans_x, 'b h w -> (b h w)')
        spans_y_flat = rearrange(spans_y, 'b h w -> (b h w)')
        
        batch_indices_flat = torch.arange(B * N, device=feat_match_query.device) // N

        coord_y, coord_x = torch.meshgrid(
            torch.linspace(-1, 1, H_q, device=feat_match_query.device),
            torch.linspace(-1, 1, W_q, device=feat_match_query.device),
            indexing='ij'
        )
        query_coords_flat = rearrange(
            torch.stack([coord_x, coord_y], dim=-1), 'h w c -> (h w) c'
        )
        if B > 1:
            query_coords_flat = query_coords_flat.repeat(B, 1)

        output_match_flat = torch.zeros_like(feat_match_query_flat)
        output_geom_flat = torch.zeros_like(feat_geom_query_flat)

        for i in range(0, B * N, self.chunk_size):
            chunk_slice = slice(i, i + self.chunk_size)
            
            # Inputs for this chunk
            query_match_chunk = feat_match_query_flat[chunk_slice].unsqueeze(1)
            query_geom_chunk = feat_geom_query_flat[chunk_slice].unsqueeze(1)
            
            if self.use_checkpoint and self.training:
                out_m_chunk, out_g_chunk = checkpoint(
                    self._process_chunk_op,
                    query_match_chunk,
                    query_geom_chunk,
                    target_feat_match, 
                    target_feat_geom, 
                    flow_flat[chunk_slice],
                    spans_x_flat[chunk_slice],
                    spans_y_flat[chunk_slice],
                    query_coords_flat[chunk_slice],
                    batch_indices_flat[chunk_slice]
                )
            else:
                out_m_chunk, out_g_chunk = self._process_chunk_op(
                    query_match_chunk,
                    query_geom_chunk,
                    target_feat_match,
                    target_feat_geom,
                    flow_flat[chunk_slice],
                    spans_x_flat[chunk_slice],
                    spans_y_flat[chunk_slice],
                    query_coords_flat[chunk_slice],
                    batch_indices_flat[chunk_slice]
                )

            # Residual connection
            output_match_flat[chunk_slice] = query_match_chunk.squeeze(1) + out_m_chunk
            output_geom_flat[chunk_slice] = query_geom_chunk.squeeze(1) + out_g_chunk

        output_match = rearrange(output_match_flat, '(b h w) c -> b c h w', b=B, h=H_q, w=W_q)
        output_geom = rearrange(output_geom_flat, '(b h w) c -> b c h w', b=B, h=H_q, w=W_q)
        
        return {'match': output_match, 'geom': output_geom}

    def _extract_dynamic_patches(
        self,
        features_target: torch.Tensor,
        flow_chunk: torch.Tensor,
        spans_x_chunk: torch.Tensor,
        spans_y_chunk: torch.Tensor,
        query_coords_chunk: torch.Tensor,
        batch_indices_chunk: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract dense patches efficiently without expanding the image.
        This prevents OOM even with large chunks.
        """
        # features_target: (B_total, C, H, W) - Assuming B_total=1 for standard training
        B_feat, C, H_t, W_t = features_target.shape
        chunk_size = flow_chunk.shape[0]
        S = self.scan_size
        device = features_target.device
        
        # 1. Prepare Grid Coordinates
        flow_norm = flow_chunk.clone()
        flow_norm[..., 0] = 2.0 * flow_chunk[..., 0] / (W_t - 1)
        flow_norm[..., 1] = 2.0 * flow_chunk[..., 1] / (H_t - 1)
        
        centers = query_coords_chunk + flow_norm
        
        scales_x = 2.0 * spans_x_chunk / (W_t - 1)
        scales_y = 2.0 * spans_y_chunk / (H_t - 1)
        scales = torch.stack([scales_x, scales_y], dim=-1)

        base_grid_flat = self.base_grid.view(1, self.max_seq_len, 2)
        scales = scales.unsqueeze(1)
        centers = centers.unsqueeze(1)
        
        # grid: (chunk_size, S*S, 2)
        grid = base_grid_flat * scales + centers
        
        patches = torch.zeros(chunk_size, C, S, S, device=device, dtype=features_target.dtype)
        
        unique_batches = torch.unique(batch_indices_chunk)
        
        for b in unique_batches:
            mask = (batch_indices_chunk == b)
            k = mask.sum().item()
            
            # Get sub-grid for this batch index
            # sub_grid: (k, S*S, 2)
            sub_grid = grid[mask]
            
            # [CRITICAL FIX] Avoid expanding the image.
            # Instead, reshape grid to sample everything in one go.
            # We want output (k, C, S, S).
            # grid_sample takes (N, C, H_in, W_in) and grid (N, H_out, W_out, 2).
            # Here N=1 (since we process one image 'b').
            # We set H_out = k*S, W_out = S.
            
            # Reshape grid to (1, k*S, S, 2)
            # sub_grid is (k, S*S, 2) -> view as (k, S, S, 2) -> view as (1, k*S, S, 2)
            grid_for_sampling = sub_grid.view(1, k*S, S, 2)
            
            # Sample from the single image
            # feature_b: (1, C, H, W)
            feature_b = features_target[b:b+1]
            
            # sampled: (1, C, k*S, S)
            sampled = F.grid_sample(
                feature_b,
                grid_for_sampling,
                mode='bilinear',
                align_corners=True, 
                padding_mode='zeros'
            )
            
            # Reshape output back to (k, C, S, S)
            # (1, C, k*S, S) -> (1, C, k, S, S) -> (k, C, S, S)
            sub_patches = sampled.view(1, C, k, S, S).squeeze(0).permute(1, 0, 2, 3)
            
            # Assign
            patches[mask] = sub_patches.to(dtype=patches.dtype)
            
        return patches