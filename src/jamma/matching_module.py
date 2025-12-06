import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from loguru import logger
from kornia.geometry.subpix import dsnt
from kornia.utils.grid import create_meshgrid
INF = 1e9

def mask_border(m, b: int, v):
    if b <= 0: return
    m[:, :b] = v; m[:, :, :b] = v; m[:, :, :, :b] = v; m[:, :, :, :, :b] = v
    m[:, -b:] = v; m[:, :, -b:] = v; m[:, :, :, -b:] = v; m[:, :, :, :, -b:] = v

def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0: return
    m[:, :bd] = v; m[:, :, :bd] = v; m[:, :, :, :bd] = v; m[:, :, :, :, :bd] = v
    h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
    h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v; m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v; m[b_idx, :, :, :, w1 - bd:] = v

def compute_max_candidates(p_m0, p_m1):
    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    return torch.sum(torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])

def generate_random_mask(n, num_true):
    mask = torch.zeros(n, dtype=torch.bool)
    indices = torch.randperm(n)[:num_true]
    mask[indices] = True
    return mask

class CoarseMatching(nn.Module):
    def __init__(self, config, profiler=None, d_model=256):
        super().__init__()
        self.config = config
        self.d_model = d_model
        self.thr = config['thr']
        self.use_sm = config['use_sm']
        self.inference = config['inference']
        self.border_rm = config['border_rm']
        self.final_proj = nn.Linear(d_model, d_model, bias=True)
        self.temperature = config['dsmax_temperature']
        self.profiler = profiler

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        feat_c0 = self.final_proj(feat_c0)
        feat_c1 = self.final_proj(feat_c1)
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])
        sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
        if mask_c0 is not None:
            sim_matrix.masked_fill_(~(mask_c0[..., None] * mask_c1[:, None]).bool(), torch.finfo(sim_matrix.dtype).min)
        if self.inference:
            data.update(**self.get_coarse_match_inference(sim_matrix, data))
        else:
            conf_matrix_0_to_1 = F.softmax(sim_matrix, 2)
            conf_matrix_1_to_0 = F.softmax(sim_matrix, 1)
            data.update({'conf_matrix_0_to_1': conf_matrix_0_to_1, 'conf_matrix_1_to_0': conf_matrix_1_to_0, 'conf_matrix': sim_matrix})
            data.update(**self.get_coarse_match_training(conf_matrix_0_to_1, conf_matrix_1_to_0, data))

    @torch.no_grad()
    def get_coarse_match_training(self, conf_matrix_0_to_1, conf_matrix_1_to_0, data):
        axes_lengths = {'h0c': data['hw0_c'][0], 'w0c': data['hw0_c'][1], 'h1c': data['hw1_c'][0], 'w1c': data['hw1_c'][1]}
        _device = conf_matrix_0_to_1.device
        mask = torch.logical_or(
            (conf_matrix_0_to_1 > self.thr) * (conf_matrix_0_to_1 == conf_matrix_0_to_1.max(dim=2, keepdim=True)[0]),
            (conf_matrix_1_to_0 > self.thr) * (conf_matrix_1_to_0 == conf_matrix_1_to_0.max(dim=1, keepdim=True)[0]))
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c', **axes_lengths)
        if 'mask0' not in data: mask_border(mask, self.border_rm, False)
        else: mask_border_with_padding(mask, self.border_rm, False, data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)', **axes_lengths)
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)
        mconf = torch.maximum(conf_matrix_0_to_1[b_ids, i_ids, j_ids], conf_matrix_1_to_0[b_ids, i_ids, j_ids])

        if self.training:
            if 'mask0' not in data: num_candidates_max = mask.size(0) * max(mask.size(1), mask.size(2))
            else: num_candidates_max = compute_max_candidates(data['mask0'], data['mask1'])
            num_matches_train = int(num_candidates_max * self.config['train_coarse_percent'])
            num_matches_pred = len(b_ids)
            train_pad_num_gt_min = self.config['train_pad_num_gt_min']
            if num_matches_pred <= num_matches_train - train_pad_num_gt_min:
                pred_indices = torch.arange(num_matches_pred, device=_device)
            else:
                pred_indices = torch.randint(num_matches_pred, (num_matches_train - train_pad_num_gt_min,), device=_device)
            gt_pad_indices = torch.randint(len(data['spv_b_ids']), (max(num_matches_train - num_matches_pred, train_pad_num_gt_min),), device=_device)
            mconf_gt = torch.zeros(len(data['spv_b_ids']), device=_device)
            b_ids, i_ids, j_ids, mconf = map(lambda x, y: torch.cat([x[pred_indices], y[gt_pad_indices]], dim=0), *zip([b_ids, data['spv_b_ids']], [i_ids, data['spv_i_ids']], [j_ids, data['spv_j_ids']], [mconf, mconf_gt]))

        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids}
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack([i_ids % data['hw0_c'][1], torch.div(i_ids, data['hw0_c'][1], rounding_mode='trunc')], dim=1) * scale0
        mkpts1_c = torch.stack([j_ids % data['hw1_c'][1], torch.div(j_ids, data['hw1_c'][1], rounding_mode='trunc')], dim=1) * scale1

        coarse_matches.update({
            'gt_mask': mconf == 0,
            'm_bids': b_ids[mconf != 0],
            'mi_ids': i_ids[mconf != 0],
            'mj_ids': j_ids[mconf != 0],
            'mkpts0_c': mkpts0_c[mconf != 0],
            'mkpts1_c': mkpts1_c[mconf != 0],
            'mkpts0_c_train': mkpts0_c,
            'mkpts1_c_train': mkpts1_c,
            'mconf': mconf[mconf != 0]
        })
        return coarse_matches

    @torch.no_grad()
    def get_coarse_match_inference(self, sim_matrix, data):
        axes_lengths = {'h0c': data['hw0_c'][0], 'w0c': data['hw0_c'][1], 'h1c': data['hw1_c'][0], 'w1c': data['hw1_c'][1]}
        conf_matrix_ = F.softmax(sim_matrix, 2) if self.use_sm else sim_matrix
        mask = (conf_matrix_ > self.thr) * (conf_matrix_ == conf_matrix_.max(dim=2, keepdim=True)[0])
        conf_matrix_ = F.softmax(sim_matrix, 1) if self.use_sm else sim_matrix
        mask = torch.logical_or(mask, (conf_matrix_ > self.thr) * (conf_matrix_ == conf_matrix_.max(dim=1, keepdim=True)[0]))
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c', **axes_lengths)
        if 'mask0' not in data: mask_border(mask, self.border_rm, False)
        else: mask_border_with_padding(mask, self.border_rm, False, data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)', **axes_lengths)
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)
        mconf = sim_matrix[b_ids, i_ids, j_ids]
        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids}
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack([i_ids % data['hw0_c'][1], torch.div(i_ids, data['hw0_c'][1], rounding_mode='trunc')], dim=1) * scale0
        mkpts1_c = torch.stack([j_ids % data['hw1_c'][1], torch.div(j_ids, data['hw1_c'][1], rounding_mode='trunc')], dim=1) * scale1
        coarse_matches.update({'mconf': mconf, 'm_bids': b_ids, 'mi_ids': i_ids, 'mj_ids': j_ids, 'mkpts0_c': mkpts0_c, 'mkpts1_c': mkpts1_c})
        return coarse_matches


class FineSubMatching(nn.Module):
    def __init__(self, config, profiler):
        super().__init__()
        self.temperature = config['fine']['dsmax_temperature']
        self.W_f = config['fine_window_size']
        self.inference = config['fine']['inference']
        dim_f = 64
        self.fine_thr = config['fine']['thr']
        self.fine_proj = nn.Linear(dim_f, dim_f, bias=False)
        self.subpixel_mlp = nn.Sequential(nn.Linear(2 * dim_f, 2 * dim_f, bias=False), nn.ReLU(), nn.Linear(2 * dim_f, 4, bias=False))
        self.fine_spv_max = 500
        self.profiler = profiler

    def forward(self, feat_f0_unfold, feat_f1_unfold, data):
        if not torch.isfinite(feat_f0_unfold).all() or not torch.isfinite(feat_f1_unfold).all():
            raise RuntimeError("NaN/Inf detected in fine-level features.")
        
        M, WW, C = feat_f0_unfold.shape
        W_f = self.W_f
        
        if M == 0:
            if self.inference:
                data.update({'expec_f': torch.zeros(0, 3, device=feat_f0_unfold.device), 'mkpts0_f': data['mkpts0_c'], 'mkpts1_f': data['mkpts1_c'], 'mconf_f': torch.zeros(0, device=feat_f0_unfold.device)})
            else:
                data.update({'expec_f': torch.zeros(0, 3, device=feat_f0_unfold.device), 'mkpts0_f': data['mkpts0_c'], 'mkpts1_f': data['mkpts1_c'], 'mconf_f': torch.zeros(0, device=feat_f0_unfold.device), 'mkpts0_f_train': data['mkpts0_c_train'], 'mkpts1_f_train': data['mkpts1_c_train'], 'mconf_f_train': torch.zeros(0, device=feat_f0_unfold.device), 'b_ids_fine': torch.zeros(0, device=feat_f0_unfold.device), 'i_ids_fine': torch.zeros(0, device=feat_f0_unfold.device), 'j_ids_fine': torch.zeros(0, device=feat_f0_unfold.device)})
            return

        feat_f0_center = feat_f0_unfold[:, WW // 2, :]
        feat_f0_center = F.normalize(feat_f0_center, p=2, dim=-1)
        feat_f1 = F.normalize(feat_f1_unfold, p=2, dim=-1)
        sim_matrix = torch.einsum("mc,mwc->mw", feat_f0_center, feat_f1)
        heatmap = torch.softmax(self.temperature * sim_matrix, dim=1).view(-1, W_f, W_f)
        coords_normalized = dsnt.spatial_expectation2d(heatmap.unsqueeze(1), True).squeeze(1)
        grid_normalized = create_meshgrid(W_f, W_f, True, heatmap.device).reshape(1, WW, 2)
        var = torch.sum(grid_normalized**2 * heatmap.view(-1, WW, 1), dim=1) - coords_normalized**2
        std = torch.sum(torch.sqrt(torch.clamp(var, min=1e-10)), -1)
        expec_f = torch.cat([coords_normalized, std.unsqueeze(1)], -1)
        data.update({'expec_f': expec_f})
        self.get_fine_match_compatible(coords_normalized, data, heatmap)
    
    @torch.no_grad()
    def get_fine_match_compatible(self, coords_normalized, data, heatmap):
        M = coords_normalized.shape[0]
        W_f = self.W_f
        scale = data['hw0_i'][0] / data['hw0_f'][0]
        h0c, w0c = data['hw0_c']
        h1c, w1c = data['hw1_c']
        mkpts0_c_coords = torch.stack([data['i_ids'] % w0c, data['i_ids'] // w0c], dim=1).float()
        mkpts1_c_coords = torch.stack([data['j_ids'] % w1c, data['j_ids'] // w1c], dim=1).float()

        scale_c_i_0 = data['hw0_i'][0] / data['hw0_c'][0]
        if 'scale0' in data and 'b_ids' in data:
            scale0_m = data['scale0'][data['b_ids']]
            mkpts0_c_image_scale = (mkpts0_c_coords * scale_c_i_0) * scale0_m
            offset = coords_normalized * (W_f / 2.0) * scale * scale0_m
        else:
            mkpts0_c_image_scale = mkpts0_c_coords * scale_c_i_0
            offset = coords_normalized * (W_f / 2.0) * scale
        mkpts0_f = mkpts0_c_image_scale + offset

        scale_c_i_1 = data['hw1_i'][0] / data['hw1_c'][0]
        if 'scale1' in data and 'b_ids' in data:
            scale1_m = data['scale1'][data['b_ids']]
            mkpts1_c_image_scale = (mkpts1_c_coords * scale_c_i_1) * scale1_m
            offset = coords_normalized * (W_f / 2.0) * scale * scale1_m
        else:
            mkpts1_c_image_scale = mkpts1_c_coords * scale_c_i_1
            offset = coords_normalized * (W_f / 2.0) * scale
        mkpts1_f = mkpts1_c_image_scale + offset

        mconf, _ = heatmap.view(M, -1).max(dim=1)
        data.update({"mkpts0_f": mkpts0_f, "mkpts1_f": mkpts1_f, "mconf_f": mconf})

        # [FIX] Use inference mode check to correctly save data during validation
        if not self.inference:
            mkpts0_f_train = mkpts0_f.detach().clone()
            mkpts1_f_train = mkpts1_f.detach().clone()
            mconf_f_train = mconf.detach().clone() # [FIX] Save confidence for training/val
            update_dict = {}
            
            M_current = data['b_ids'].shape[0] 
            train_mask = None
            if hasattr(self, 'fine_spv_max') and self.fine_spv_max is not None and self.fine_spv_max < M_current:
                try:
                    train_mask = generate_random_mask(M_current, self.fine_spv_max)
                    update_dict.update({
                        'mkpts0_f_train': mkpts0_f_train[train_mask],
                        'mkpts1_f_train': mkpts1_f_train[train_mask],
                        'mconf_f_train': mconf_f_train[train_mask], # [FIX]
                        'b_ids_fine': data['b_ids'][train_mask],
                        'i_ids_fine': data['i_ids'][train_mask],
                        'j_ids_fine': data['j_ids'][train_mask],
                    })
                except NameError:
                    train_mask = None
            
            if train_mask is None:
                update_dict.update({
                    'mkpts0_f_train': mkpts0_f_train,
                    'mkpts1_f_train': mkpts1_f_train,
                    'mconf_f_train': mconf_f_train, # [FIX]
                    'b_ids_fine': data['b_ids'],
                    'i_ids_fine': data['i_ids'],
                    'j_ids_fine': data['j_ids'],
                })
            data.update(update_dict)