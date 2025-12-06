import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from einops import rearrange
from kornia.geometry.conversions import convert_points_to_homogeneous
from kornia.geometry.epipolar import numeric


class ASMambaLoss(nn.Module):
    """
    Comprehensive loss function for AS-Mamba architecture.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.loss_config = config['as_mamba']['loss']
        self.match_type = self.config['as_mamba']['match_coarse'].get('match_type', 'dual_softmax')
        self.sparse_spvs = self.config['as_mamba']['match_coarse'].get('sparse_spvs', False)
        self.flow_weight = self.loss_config['flow_weight']
        self.coarse_weight = self.loss_config['coarse_weight']
        self.fine_weight = self.loss_config['fine_weight']
        self.epipolar_weight = self.loss_config.get('epipolar_weight', 0.1)
        self.multiscale_weight = self.loss_config.get('multiscale_weight', 0.05)
        self.c_pos_w = self.loss_config['pos_weight']
        self.c_neg_w = self.loss_config['neg_weight']
        self.fine_type = self.loss_config.get('fine_type', 'l2')
        self.correct_thr = self.loss_config.get('fine_correct_thr', 0.3)
        self.focal_alpha = self.loss_config.get('focal_alpha', 0.25)
        self.focal_gamma = self.loss_config.get('focal_gamma', 2.0)
        
    def compute_flow_loss(self, flow_predictions, coarse_corr_gt, hw0, hw1):
        batch_ids, self_ids_0, cross_ids_1 = coarse_corr_gt
        h0, w0 = hw0
        h1, w1 = hw1
        total_loss = 0.0
        loss_breakdown = []
        for block_idx, (flow_0to1, flow_1to0) in enumerate(flow_predictions):
            loss_forward = self._flow_loss_worker(flow_0to1, batch_ids, self_ids_0, cross_ids_1, w1)
            loss_backward = self._flow_loss_worker(flow_1to0, batch_ids, cross_ids_1, self_ids_0, w0)
            block_loss = (loss_forward + loss_backward) / 2.0
            total_loss += block_loss
            loss_breakdown.append(block_loss)
        return total_loss, loss_breakdown
    
    def _flow_loss_worker(self, flow, batch_ids, self_ids, cross_ids, target_w):
        num_blocks, bs = flow.shape[0], flow.shape[1]
        flow = flow.view(num_blocks, bs, -1, 4)
        gt_flow = torch.stack([cross_ids % target_w, cross_ids // target_w], dim=1).float()
        block_losses = []
        for block_idx in range(num_blocks):
            pred_flow = flow[block_idx][batch_ids, self_ids, :2]
            pred_uncertainty = flow[block_idx][batch_ids, self_ids, 2:]
            flow_error = (gt_flow - pred_flow) ** 2
            loss = pred_uncertainty + torch.exp(-pred_uncertainty) * flow_error
            block_losses.append(loss.mean())
        return torch.stack(block_losses).mean() * self.flow_weight
    
    def compute_coarse_loss(self, conf_matrix, conf_matrix_gt, weight=None):
        pos_mask = conf_matrix_gt == 1
        neg_mask = conf_matrix_gt == 0
        c_pos_w, c_neg_w = self.c_pos_w, self.c_neg_w
        if not pos_mask.any():
            pos_mask[0, 0, 0] = True
            if weight is not None: weight[0, 0, 0] = 0.
            c_pos_w = 0.
        if not neg_mask.any():
            neg_mask[0, 0, 0] = True
            if weight is not None: weight[0, 0, 0] = 0.
            c_neg_w = 0.
        conf_matrix = torch.clamp(conf_matrix, 1e-6, 1 - 1e-6)
        if self.sparse_spvs and self.match_type == 'sinkhorn':
            pos_conf = conf_matrix[:, :-1, :-1][pos_mask]
            loss_pos = -self.focal_alpha * torch.pow(1 - pos_conf, self.focal_gamma) * pos_conf.log()
            neg0 = conf_matrix_gt.sum(-1) == 0
            neg1 = conf_matrix_gt.sum(1) == 0
            neg_conf = torch.cat([conf_matrix[:, :-1, -1][neg0], conf_matrix[:, -1, :-1][neg1]], dim=0)
            loss_neg = -self.focal_alpha * torch.pow(1 - neg_conf, self.focal_gamma) * neg_conf.log()
            if weight is not None:
                loss_pos = loss_pos * weight[pos_mask]
                neg_w0 = (weight.sum(-1) != 0)[neg0]
                neg_w1 = (weight.sum(1) != 0)[neg1]
                neg_mask_w = torch.cat([neg_w0, neg_w1], dim=0)
                loss_neg = loss_neg[neg_mask_w]
            loss = c_pos_w * loss_pos.mean() + c_neg_w * loss_neg.mean()
        else:
            loss_pos = -self.focal_alpha * torch.pow(1 - conf_matrix[pos_mask], self.focal_gamma) * conf_matrix[pos_mask].log()
            loss_neg = -self.focal_alpha * torch.pow(conf_matrix[neg_mask], self.focal_gamma) * (1 - conf_matrix[neg_mask]).log()
            if weight is not None:
                loss_pos = loss_pos * weight[pos_mask]
                loss_neg = loss_neg * weight[neg_mask]
            loss = c_pos_w * loss_pos.mean() + c_neg_w * loss_neg.mean()
        return loss
    
    def compute_fine_loss(self, expec_f, expec_f_gt, expec_f_gt_mask):
        if expec_f_gt_mask.sum() == 0:
            return expec_f.sum() * 0.0
        expec_f_filtered_by_mask = expec_f[expec_f_gt_mask]
        expec_f_gt_filtered_by_mask = expec_f_gt[expec_f_gt_mask]
        nan_mask = ~torch.isnan(expec_f_gt_filtered_by_mask).any(dim=-1)
        if nan_mask.sum() == 0:
            return expec_f.sum() * 0.0
        expec_f_final = expec_f_filtered_by_mask[nan_mask]
        expec_f_gt_final = expec_f_gt_filtered_by_mask[nan_mask]
        if self.fine_type == 'l2_with_std':
            return self._compute_fine_loss_l2_std(expec_f, expec_f_gt)
        elif self.fine_type == 'l2':
            return self._compute_fine_loss_l2(expec_f, expec_f_gt)
        else:
            raise NotImplementedError(f"Fine loss type {self.fine_type} not implemented")
    
    def _compute_fine_loss_l2(self, expec_f, expec_f_gt):
        correct_mask = torch.linalg.norm(expec_f_gt, ord=float('inf'), dim=1) < self.correct_thr
        if correct_mask.sum() == 0:
            if self.training: return expec_f.sum() * 0.0
            else: return None
        flow_l2 = ((expec_f_gt[correct_mask] - expec_f[correct_mask][:, :2]) ** 2).sum(-1)
        return flow_l2.mean()
    
    def _compute_fine_loss_l2_std(self, expec_f, expec_f_gt):
        correct_mask = torch.linalg.norm(expec_f_gt, ord=float('inf'), dim=1) < self.correct_thr
        std = expec_f[:, 2]
        inverse_std = 1.0 / torch.clamp(std, min=1e-10)
        weight = (inverse_std / torch.mean(inverse_std)).detach()
        if not correct_mask.any():
            if self.training: return expec_f.sum() * 0.0
            else: return None
        flow_l2 = ((expec_f_gt[correct_mask] - expec_f[correct_mask, :2]) ** 2).sum(-1)
        loss = (flow_l2 * weight[correct_mask]).mean()
        return loss
    
    def compute_geometric_loss(self, geom_outputs_0, geom_outputs_1, conf_gt, weight):
        total_geom_loss = 0.0
        if not geom_outputs_0: return torch.tensor(0.0, device=conf_gt.device)
        for feat_g_0, feat_g_1 in zip(geom_outputs_0, geom_outputs_1):
            if feat_g_0.dim() == 4:
                feat_g_0_flat = rearrange(feat_g_0, 'b c h w -> b (h w) c')
                feat_g_1_flat = rearrange(feat_g_1, 'b c h w -> b (h w) c')
            else:
                feat_g_0_flat = feat_g_0
                feat_g_1_flat = feat_g_1
            feat_g_0_flat = F.normalize(feat_g_0_flat, p=2, dim=-1)
            feat_g_1_flat = F.normalize(feat_g_1_flat, p=2, dim=-1)
            sim_matrix = torch.einsum('bic,bjc->bij', feat_g_0_flat, feat_g_1_flat) / 0.1
            total_geom_loss += self.compute_coarse_loss(sim_matrix, conf_gt, weight)
        return total_geom_loss / len(geom_outputs_0)
    
    def compute_epipolar_loss(self, data):
        """Symmetric epipolar distance loss."""
        if 'mkpts0_f' not in data or 'T_0to1' not in data: return None
        
        if 'mconf_f_train' in data: mconf = data['mconf_f_train']
        else: mconf = data['mconf_f']

        m_bids = data['b_ids_fine']
        
        # [CRITICAL FIX] Robust mask generation
        if mconf.shape[0] != m_bids.shape[0]:
            # Size mismatch detected, use fallback mask to prevent crash
            logger.warning(f"Epipolar Loss Size Mismatch: mconf {mconf.shape} vs m_bids {m_bids.shape}. Fallback to all.")
            valid_mask = torch.ones(m_bids.shape[0], dtype=torch.bool, device=m_bids.device)
        else:
            valid_mask = mconf > 0.0

        num_valid_matches = valid_mask.sum()
        if num_valid_matches == 0:
            return torch.tensor(0.0, device=m_bids.device)
        
        pts0 = data['mkpts0_f_train'][valid_mask]
        pts1 = data['mkpts1_f_train'][valid_mask]

        # Safe Indexing
        K0_expanded = data['K0'][m_bids.long()]
        K1_expanded = data['K1'][m_bids.long()]
        T_0to1_expanded = data['T_0to1'][m_bids.long()]

        K0 = K0_expanded[valid_mask]
        K1 = K1_expanded[valid_mask]
        T_0to1 = T_0to1_expanded[valid_mask]

        Tx = numeric.cross_product_matrix(T_0to1[:, :3, 3])
        E_mat = Tx @ T_0to1[:, :3, :3]

        sym_dist = self._symmetric_epipolar_distance(pts0, pts1, E_mat, K0, K1)
        
        if len(sym_dist) == 0: return None
        
        inlier_mask = sym_dist < 1e-4
        if inlier_mask.sum() == 0: return sym_dist.mean() * 1e-9
        
        return sym_dist[inlier_mask].mean()
    
    def _symmetric_epipolar_distance(self, pts0, pts1, E, K0, K1):
        pts0 = (pts0 - K0[:, [0, 1], [2, 2]]) / K0[:, [0, 1], [0, 1]]
        pts1 = (pts1 - K1[:, [0, 1], [2, 2]]) / K1[:, [0, 1], [0, 1]]
        pts0 = convert_points_to_homogeneous(pts0)
        pts1 = convert_points_to_homogeneous(pts1)
        Ep0 = (pts0[:, None, :] @ E.transpose(-2, -1)).squeeze(1)
        p1Ep0 = torch.sum(pts1 * Ep0, -1)
        Etp1 = (pts1[:, None, :] @ E).squeeze(1)
        d = p1Ep0 ** 2 * (1.0 / (Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2 + 1e-9) + 1.0 / (Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2 + 1e-9))
        return d
    
    def compute_multiscale_consistency_loss(self, data):
        if 'global_matches' not in data or 'local_matches' not in data: return None
        global_conf = data['global_matches']
        local_conf = data['local_matches']
        kl_loss = nn.functional.kl_div(torch.log(local_conf + 1e-9), global_conf, reduction='batchmean')
        return kl_loss
    
    @torch.no_grad()
    def compute_c_weight(self, data):
        if 'mask0' in data:
            c_weight = (data['mask0'].flatten(-2)[..., None] * data['mask1'].flatten(-2)[:, None]).float()
        else:
            c_weight = None
        return c_weight
    
    def forward(self, data):
        loss_scalars = {}
        total_loss = 0.0
        c_weight = self.compute_c_weight(data)
        
        if 'predict_flow' in data:
            loss_flow, flow_breakdown = self.compute_flow_loss(
                data['predict_flow'], [data['spv_b_ids'], data['spv_i_ids'], data['spv_j_ids']],
                data['hw0_c'], data['hw1_c']
            )
            total_loss += loss_flow
            loss_scalars['loss_flow'] = loss_flow.clone().detach().cpu()
            for idx, block_loss in enumerate(flow_breakdown):
                loss_scalars[f'loss_flow_block_{idx}'] = block_loss.clone().detach().cpu()
        
        conf_key = 'conf_matrix_with_bin' if self.sparse_spvs and self.match_type == 'sinkhorn' else 'conf_matrix'
        if conf_key in data:
            loss_c = self.compute_coarse_loss(data[conf_key], data['conf_matrix_gt'], weight=c_weight)
            total_loss += loss_c * self.coarse_weight
            loss_scalars['loss_c'] = loss_c.clone().detach().cpu()
        
        if ('expec_f' in data and 'expec_f_gt' in data and 'expec_f_gt_mask' in data and
            data['expec_f'].numel() > 0 and data['expec_f_gt'].numel() > 0):
            loss_f = self.compute_fine_loss(data['expec_f'], data['expec_f_gt'], data['expec_f_gt_mask'])
            if loss_f is not None:
                total_loss += loss_f * self.fine_weight
                loss_scalars['loss_f'] = loss_f.clone().detach().cpu()
            else:
                loss_scalars['loss_f'] = torch.tensor(1.0)
        
        if self.epipolar_weight > 0:
            loss_epi = self.compute_epipolar_loss(data)
            if loss_epi is not None:
                total_loss += loss_epi * self.epipolar_weight
                loss_scalars['loss_epi'] = loss_epi.clone().detach().cpu()
            else:
                loss_scalars['loss_epi'] = torch.tensor(0.0)
        
        if 'predict_geom_0' in data and self.loss_config['geom_weight'] > 0:
            loss_g = self.compute_geometric_loss(
                data['predict_geom_0'], data['predict_geom_1'], data['conf_matrix_gt'], c_weight
            )
            if not torch.isnan(loss_g) and not torch.isinf(loss_g):
                total_loss += loss_g * self.loss_config['geom_weight']
                loss_scalars['loss_geom'] = loss_g.clone().detach().cpu()
            else:
                loss_scalars['loss_geom'] = torch.tensor(0.0)
        else:
            loss_scalars['loss_geom'] = torch.tensor(0.0)
        
        if self.multiscale_weight > 0:
            loss_ms = self.compute_multiscale_consistency_loss(data)
            if loss_ms is not None:
                total_loss += loss_ms * self.multiscale_weight
                loss_scalars['loss_ms'] = loss_ms.clone().detach().cpu()
            else:
                loss_scalars['loss_ms'] = torch.tensor(0.0)
        
        loss_scalars['loss'] = total_loss.clone().detach().cpu()
        data.update({'loss': total_loss, 'loss_scalars': loss_scalars})
        return data