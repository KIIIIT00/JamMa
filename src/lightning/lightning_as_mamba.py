"""
PyTorch Lightning Module for AS-Mamba Training and Evaluation

Key differences from JamMa:
1. AS-Mamba architecture with multiple blocks and flow prediction
2. ASMambaLoss with flow supervision
3. Flow and adaptive span supervision/visualization
4. Multi-scale feature processing

Author: Research Team
Date: 2025
"""
from collections import defaultdict
import pprint
from loguru import logger
from pathlib import Path

import torch
import numpy as np
import pytorch_lightning as pl
from matplotlib import pyplot as plt
import warnings

from src.jamma.backbone import CovNextV2_nano

# AS-Mamba specific imports
from src.jamma.as_mamba import AS_Mamba
from src.jamma.utils.supervision import (
    compute_supervision_coarse,
    compute_supervision_fine, 
    compute_supervision_flow
)
from src.losses.as_mamba_loss import ASMambaLoss

# Shared utilities
from src.optimizers import build_optimizer, build_scheduler
from src.utils.metrics import (
    compute_f1,
    compute_symmetrical_epipolar_errors,
    compute_pose_errors,
    aggregate_metrics_train_val,
    aggregate_metrics_test,
    compute_homography_error,
    aggregate_metrics_hpatches
)
from src.utils.comm import gather, all_gather
from src.utils.misc import lower_config, flattenList
from src.utils.profiler import PassThroughProfiler
from src.utils.plotting import make_matching_figures
# [FIX] Import Loggers for type checking
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger

try:
    from src.utils.plotting import (
        make_flow_visualization,
        make_adaptive_span_visualization
    )
    HAS_ASMAMBA_VIZ = True
except ImportError:
    HAS_ASMAMBA_VIZ = False
    print("Warning: AS-Mamba visualization functions not available. "
          "Flow and span visualizations will be skipped.")


def get_memory_gb(stage=""):
    device = torch.device("cuda")
    allocated = torch.cuda.memory_allocated(device=device) / 1e6
    reserved = torch.cuda.memory_reserved(device=device) / 1e6
    return allocated, reserved

def forward_pre_hook(module, input):
    global hook_memory_before
    hook_memory_before, _ = get_memory_gb()

    input_shapes = []
    if isinstance(input, tuple):
        for inp in input:
            if isinstance(inp, torch.Tensor):
                input_shapes.append(tuple(inp.shape))
            elif isinstance(inp, dict):
                 input_shapes.append(
                     {k: tuple(v.shape) for k, v in inp.items() if isinstance(v, torch.Tensor)}
                 )
            else:
                input_shapes.append(type(inp))
    
    logger.debug(f"[HOOK-PRE]  Executing: {module.__class__.__name__}")
    logger.debug(f"    Input Shapes: {input_shapes}")
    logger.debug(f"    Memory (Before): {hook_memory_before:.3f} MB")

def forward_post_hook(module, input, output):
    memory_after, _ = get_memory_gb()
    memory_consumed = memory_after - hook_memory_before 
    
    output_shapes = []
    if isinstance(output, tuple) or isinstance(output, list):
         for out in output:
            if isinstance(out, torch.Tensor):
                output_shapes.append(tuple(out.shape))
            elif isinstance(out, dict):
                 output_shapes.append(
                     {k: tuple(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)}
                 )
            else:
                output_shapes.append(type(out))
    elif isinstance(output, torch.Tensor):
        output_shapes.append(tuple(output.shape))
    elif isinstance(output, dict):
        output_shapes.append(
            {k: tuple(v.shape) for k, v in output.items() if isinstance(v, torch.Tensor)}
        )

    logger.debug(f"[HOOK-POST] Executed: {module.__class__.__name__}")
    logger.debug(f"    Output Shapes: {output_shapes}")
    logger.debug(f"    Memory (After): {memory_after:.3f} MB")
    logger.warning(f"    --- Memory Consumed by this Layer: {memory_consumed:.2f} MB ---")

class PL_ASMamba(pl.LightningModule):
    """
    PyTorch Lightning Module for AS-Mamba.
    
    This module handles:
    - Training with flow supervision
    - Validation with multi-scale metrics
    - Testing with runtime profiling
    - Visualization of matches, flow, and adaptive spans
    """
    
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        super().__init__()

        global hook_memory_before
        hook_memory_before = 0
        
        # Configuration
        self.config = config
        _config = lower_config(self.config)
        self.asmamba_cfg = lower_config(_config['as_mamba'])
        
        # Profiler for performance analysis
        self.profiler = profiler or PassThroughProfiler()
        
        # Visualization settings
        self.n_vals_plot = max(
            config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1
        )
        self.viz_path = Path('visualization/as_mamba')
        self.viz_path.mkdir(parents=True, exist_ok=True)
        
        # Model components
        self._build_model(_config)
        
        # Load pretrained weights if specified
        if pretrained_ckpt:
            self._load_pretrained(pretrained_ckpt)
        
        # Testing setup
        self.dump_dir = dump_dir
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.total_ms = 0
        
        # Log model size
        n_parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f'AS-Mamba trainable parameters: {n_parameters / 1e6:.2f}M')
        
        # Debug gradient hooks
        self.gradient_hooks = []
        self._setup_gradient_hooks()

        # [FIX] Initialize output storage for PL 2.0
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []

        logger.warning("="*80)
        logger.warning("WARNING: Attaching detailed memory profiling hooks.")
        logger.warning("This will generate a large amount of logs and slow down training.")

        # 1. Backbone
        self.backbone.register_forward_pre_hook(forward_pre_hook)
        self.backbone.register_forward_hook(forward_post_hook)

        # 2. Coarse Adapter
        self.matcher.coarse_adapter.register_forward_pre_hook(forward_pre_hook)
        self.matcher.coarse_adapter.register_forward_hook(forward_post_hook)

        # 3. Mamba Initializer
        self.matcher.mamba_initializer.register_forward_pre_hook(forward_pre_hook)
        self.matcher.mamba_initializer.register_forward_hook(forward_post_hook)

        # 5. AS_Mamba_Block
        for i, block in enumerate(self.matcher.as_mamba_blocks):
            logger.warning(f"Attaching hooks to AS_Mamba_Block {i}")
            
            # All Block
            block.register_forward_pre_hook(forward_pre_hook)
            block.register_forward_hook(forward_post_hook)
            
            block.global_mamba.register_forward_pre_hook(forward_pre_hook)
            block.global_mamba.register_forward_hook(forward_post_hook)
            block.local_mamba.register_forward_pre_hook(forward_pre_hook)
            block.local_mamba.register_forward_hook(forward_post_hook)

        # 5. FPN 
        self.matcher.up2.register_forward_pre_hook(forward_pre_hook)
        self.matcher.up2.register_forward_hook(forward_post_hook)
        
        logger.warning("="*80)
        
    def _build_model(self, config):
        """
        Build AS-Mamba model components.
        """
        self.backbone = CovNextV2_nano()
        self.matcher = AS_Mamba(
            config=config['as_mamba'],
            profiler=self.profiler
        )
        logger.info(f"AS-Mamba blocks: {config['as_mamba']['n_blocks']}")
        self.loss = ASMambaLoss(config)
        logger.info("Loss components: flow, coarse, fine, epipolar, multiscale")
        
    def _load_pretrained(self, pretrained_ckpt):
        """Load pretrained checkpoint with flexible loading."""
        if pretrained_ckpt == 'official':
            logger.warning("Official AS-Mamba weights not yet available")
            return
        
        try:
            state_dict = torch.load(pretrained_ckpt, map_location='cpu')['state_dict']
            try:
                self.load_state_dict(state_dict, strict=True)
                logger.info(f"Loaded pretrained checkpoint: {pretrained_ckpt} (strict)")
            except RuntimeError as e:
                logger.warning(f"Strict loading failed: {e}")
                missing, unexpected = self.load_state_dict(state_dict, strict=False)
                logger.info(f"Loaded with missing keys: {len(missing)}, "
                          f"unexpected keys: {len(unexpected)}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint {pretrained_ckpt}: {e}")
    
    def _setup_gradient_hooks(self):
        """Setup hooks to monitor gradients"""
        try:
            logger.info("[Gradient Check] Setting up gradient hooks for debugging...")
            check_list = {}
            
            if not hasattr(self.matcher, 'as_mamba_blocks') or len(self.matcher.as_mamba_blocks) == 0:
                logger.error("[Gradient Check] self.matcher.as_mamba_blocks not found or is empty. Skipping gradient checks.")
                return

            first_block = self.matcher.as_mamba_blocks[0]
            global_mamba_mixer = first_block.global_mamba.layers[0].mixer
            check_list["Block[0]_GlobalMamba_mixer.in_proj.weight"] = global_mamba_mixer.in_proj.weight
            
            init_geom_mixer = self.matcher.mamba_initializer.layers[0].mixer
            check_list["Initializer_GeomMixer.in_proj.weight"] = init_geom_mixer.in_proj.weight
            
            fine_enc_layer = self.matcher.fine_enc[0].mlp1[0] 
            check_list["FineEnc_MLP[0].weight"] = fine_enc_layer.weight
            
            flow_pred_layer = first_block.flow_predictor.flow_head
            check_list["Block[0]_FlowHead.weight"] = flow_pred_layer.weight
            
            try:
                local_mamba_block_0 = self.matcher.as_mamba_blocks[0].local_mamba.mamba_blocks_h_fwd[0].mixer_match
                check_list["Block[0]_LocalMamba_mixer_match.in_proj.weight"] = local_mamba_block_0.in_proj.weight
                
                coarse_proj = self.matcher.coarse_matching.final_proj
                check_list["CoarseMatching_final_proj.weight"] = coarse_proj.weight
            
            except AttributeError as e:
                logger.error(f"[Gradient Check] Attribute error during hook setup (new checks): {e}")
                logger.error("Hint: Check if LocalMamba or CoarseMatching architecture has changed.")

            for name, param in check_list.items():
                if param.requires_grad:
                    self.gradient_hooks.append((name, param))
                else:
                    logger.warning(f"[Gradient Check] Parameter {name} does not require grad(requires_grad = False).")
            logger.warning(f"[Gradient Check] Total {len(self.gradient_hooks)} parameters are hooked for gradient monitoring.")

        except AttributeError as e:
            logger.error(f"[Gradient Check] Attribute error during hook setup: {e}")
            logger.error("Hint: Check if the model architecture has changed and the specified layers exist.")
        except Exception as e:
            logger.error(f"[Gradient Check] Failed to setup gradient hooks: {e}")
            
    def on_after_backward(self):
        """backward() check gradients for hooked parameters"""
        if self.trainer.global_rank == 0 and (self.global_step == 0 or self.global_step % 100 == 0):
            try:
                grad_memory_bytes = sum(p.grad.element_size() * p.grad.nelement() 
                                    for p in self.parameters() if p.grad is not None)
                grad_memory_gb = grad_memory_bytes / 1024**3
                logger.info(f"  - Gradient Memory: {grad_memory_gb:.3f} GB")
                self.log("memory/grad_mem_gb", grad_memory_gb, on_step=True, on_epoch=False, prog_bar=True)
            except Exception as e:
                logger.warning(f"Failed to calculate gradient memory: {e}")

            if not self.gradient_hooks:
                return
            
            logger.info(f"[Gradient Check] Gradients at step {self.global_step}:")
            all_ok = True
            for name, param in self.gradient_hooks:
                if param.grad is None:
                    logger.error(f"  - {name}: grad is None")
                    all_ok = False
                elif torch.all(param.grad == 0):
                    logger.error(f"  - {name}: grad is all zeros")
                    all_ok = False
                else:
                    grad_norm = param.grad.norm().item()
                    logger.info(f"  - {name}: grad norm = {grad_norm:.6f}")
            
            if all_ok:
                logger.info("  All monitored gradients are valid.")
            else:
                logger.error("  Some monitored gradients are invalid (None or all zeros).")
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = build_optimizer(self, self.config)
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]
    
    def on_before_optimizer_step(self, optimizer, optimizer_idx=None):
        """
        Called before optimizer.step() to manually handle LR warmup.
        """
        warmup_step = self.config.TRAINER.WARMUP_STEP

        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + \
                    (self.trainer.global_step / warmup_step) * \
                    abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
            elif self.config.TRAINER.WARMUP_TYPE == 'constant':
                for pg in optimizer.param_groups:
                    pg['lr'] = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
            else:
                raise ValueError(f'Unknown warmup type: {self.config.TRAINER.WARMUP_TYPE}')
    
    def _trainval_inference(self, batch, mode='train'):
        """
        Shared inference logic for training and validation.
        """
        # 1. Compute coarse-level supervision
        with self.profiler.profile("Compute coarse supervision"):
            compute_supervision_coarse(batch, self.config)
        
        # 2. CRITICAL: Compute flow supervision for AS-Mamba
        with self.profiler.profile("Compute flow supervision"):
            compute_supervision_flow(batch, self.config)
        
        # 3. Feature extraction with backbone
        with self.profiler.profile("Backbone"):
            with torch.autocast(
                enabled=self.config.AS_MAMBA.MP,
                device_type='cuda'
            ):
                self.backbone(batch)
        
        # 4. AS-Mamba processing
        if mode == 'train':
            batch['global_step'] = self.global_step
        with self.profiler.profile("AS-Mamba Matcher"):
            with torch.autocast(
                enabled=self.config.AS_MAMBA.MP,
                device_type='cuda'
            ):
                self.matcher(batch, mode=mode)
                if 'conf_matrix' not in batch:
                    logger.error("[DEBUG] 'conf_matrix' が data に存在しません！ CoarseMatching が失敗しています。")
                if batch['b_ids'].shape[0] == 0:
                    logger.error("[DEBUG] Coarse matching が 0件です (b_ids is empty)。Fine loss はスキップされます。")
        
        # 5. Compute fine-level supervision
        with self.profiler.profile("Compute fine supervision"):
            with torch.autocast(
                enabled=self.config.AS_MAMBA.MP,
                device_type='cuda'
            ):
                compute_supervision_fine(batch, self.config)
        
        # 6. Compute all losses (flow + matching + geometric)
        with self.profiler.profile("Compute losses"):
            with torch.autocast(
                enabled=self.config.AS_MAMBA.MP,
                device_type='cuda'
            ):
                self.loss(batch)
                logger.debug(f"Loss 0 total loss: {batch['loss'].item()}")
    
    def _compute_metrics(self, batch, compute_f1_score=False):
        """
        Compute evaluation metrics.
        """
        with self.profiler.profile("Compute metrics"):
            # F1 score
            if compute_f1_score:
                compute_f1(batch)
            
            # Epipolar errors
            compute_symmetrical_epipolar_errors(batch)
            
            # Pose estimation errors
            compute_pose_errors(batch, self.config)
            
            # Prepare metrics dictionary
            rel_pair_names = list(zip(*batch['pair_names']))
            bs = batch['imagec_0'].size(0)
            
            metrics = {
                'identifiers': [
                    '#'.join(rel_pair_names[b]) for b in range(bs)
                ],
                # [FIX] Explicit float cast before numpy conversion
                'epi_errs': [
                    batch['epi_errs'][batch['m_bids'] == b].float().cpu().numpy()
                    for b in range(bs)
                ],
                'R_errs': batch['R_errs'],
                't_errs': batch['t_errs'],
                'inliers': batch['inliers']
            }
            
            # Add F1 metrics
            if compute_f1_score:
                metrics.update({
                    'precision': batch['precision'],
                    'recall': batch['recall'],
                    'f1_score': batch['f1_score']
                })
            
            # AS-Mamba specific metrics
            if 'flow_errors' in batch:
                metrics['flow_errors'] = batch['flow_errors']
            
            if 'adaptive_span_stats' in batch:
                metrics['span_stats'] = batch['adaptive_span_stats']
            
            ret_dict = {'metrics': metrics}
        
        return ret_dict, rel_pair_names
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        ## Memory logging
        if batch_idx % 10 == 0:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            max_allocated = torch.cuda.max_memory_allocated() / 1024**3
            
            logger.info(f"[Step {batch_idx}] GPU Memory:")
            logger.info(f"  - Allocated: {allocated:.2f} GB")
            logger.info(f"  - Reserved: {reserved:.2f} GB")
            logger.info(f"  - Max Allocated: {max_allocated:.2f} GB")
            efficiency = (allocated / reserved * 100) if reserved > 0 else 0
            logger.info(f"  - Memory Efficiency: {efficiency:.1f}%")
            
        self._trainval_inference(batch, mode='train')
        
        # Logging
        # [FIX] 'train/loss' is already in loss_scalars['loss'], so we skip explicit logging here
        # self.log('train/loss', batch['loss'], on_step=True, on_epoch=False, prog_bar=True, logger=True)
        
        for loss_name, loss_value in batch['loss_scalars'].items():
            # Log all scalars including 'loss' (total loss)
            self.log(f'train/{loss_name}', loss_value, on_step=True, on_epoch=False, logger=True)
        
        if 'predict_flow' in batch:
            flow_list = batch['predict_flow']
            for block_idx, (flow_0to1, flow_1to0) in enumerate(flow_list):
                avg_flow_mag = torch.sqrt(flow_0to1[..., :2].pow(2).sum(-1)).mean()
                self.log(f'train/flow_magnitude_block{block_idx}', avg_flow_mag, on_step=True, on_epoch=False, logger=True)
                
                avg_uncertainty = flow_0to1[..., 2:].mean()
                self.log(f'train/flow_uncertainty_block{block_idx}', avg_uncertainty, on_step=True, on_epoch=False, logger=True)
        
        if 'adaptive_spans' in batch:
            spans_x, spans_y = batch['adaptive_spans']
            self.log('train/avg_span_x', spans_x.float().mean(), on_step=True, on_epoch=False, logger=True)
            self.log('train/avg_span_y', spans_y.float().mean(), on_step=True, on_epoch=False, logger=True)
        
        output = {'loss': batch['loss']}
        # [FIX] Accumulate outputs for PL 2.0
        # DETACH to prevent memory leak!
        self.training_step_outputs.append({'loss': batch['loss'].detach()}) 
        return output
    
    def on_train_epoch_end(self):
        """Aggregate training metrics at epoch end."""
        outputs = self.training_step_outputs
        if not outputs:
            return
            
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        self.log('train/avg_loss_on_epoch', avg_loss, on_step=False, on_epoch=True, logger=True)
        
        # [FIX] Clear memory
        self.training_step_outputs.clear()
    
    def validation_step(self, batch, batch_idx):
        """Validation step with visualization."""
        self._trainval_inference(batch, mode='val')
        
        # Compute metrics including F1
        ret_dict, rel_pair_names = self._compute_metrics(batch, compute_f1_score=True)
        
        # Add max matches for tracking
        ret_dict['metrics'] = {
            **ret_dict['metrics'],
            'max_matches': [batch.get('num_candidates_max', 0)]
        }
        
        # Visualization
        val_plot_interval = max(
            self.trainer.num_val_batches[0] // self.n_vals_plot, 1
        )
        figures = {self.config.TRAINER.PLOT_MODE: []}
        if HAS_ASMAMBA_VIZ:
            figures['flow'] = []
            figures['adaptive_spans'] = []
        
        # Create visualizations for selected batches
        if batch_idx % val_plot_interval == 0 and self.trainer.global_rank == 0:
            mode = self.config.TRAINER.PLOT_MODE
            matching_figs_dict = make_matching_figures(
                batch,
                mode
            )
            if matching_figs_dict and mode in matching_figs_dict and matching_figs_dict[mode]:
                fig_object = matching_figs_dict[mode][0] 
                if fig_object is not None: 
                    figures[mode] = [fig_object]
                    # print(f"DEBUG: Type from make_matching_figures: {type(fig_object)}")
            
            if HAS_ASMAMBA_VIZ and 'predict_flow' in batch and len(batch['predict_flow']) > 0:
                flow_fig = make_flow_visualization(
                    batch,
                    block_idx=-1  # Last block
                )
                figures['flow'] = [flow_fig]
            
            if HAS_ASMAMBA_VIZ and 'adaptive_spans' in batch:
                span_fig = make_adaptive_span_visualization(
                    batch
                )
                figures['adaptive_spans'] = [span_fig]
        
        # [FIX] Detach scalars to prevent VRAM leak
        loss_scalars_detached = {k: v.detach() for k, v in batch['loss_scalars'].items()}

        output = {
            **ret_dict,
            'loss_scalars': loss_scalars_detached,
            'figures': figures
        }
        # [FIX] Accumulate outputs for PL 2.0
        self.validation_step_outputs.append(output)
        return output
    
    def on_validation_epoch_end(self):
        """Aggregate validation metrics and log to tensorboard."""
        # [FIX] Use accumulated outputs
        outputs = self.validation_step_outputs
        if not outputs:
            return

        # Handle multiple validation sets logic if needed, but here we treat as one list
        # Assuming single validation set for now based on previous code structure
        multi_outputs = [outputs]
        multi_val_metrics = defaultdict(list)
        
        for valset_idx, outputs_set in enumerate(multi_outputs):
            # Current epoch (handle sanity check)
            cur_epoch = self.trainer.current_epoch
            # [FIX] Updated properties for PL 2.0
            if not self.trainer.ckpt_path and \
               self.trainer.sanity_checking:
                cur_epoch = -1
            
            # 1. Aggregate loss scalars
            _loss_scalars = [o['loss_scalars'] for o in outputs_set]
            loss_scalars = {
                k: flattenList(all_gather([_ls[k] for _ls in _loss_scalars]))
                for k in _loss_scalars[0]
            }
            
            # 2. Aggregate metrics
            _metrics = [o['metrics'] for o in outputs_set]
            metrics = {
                k: flattenList(all_gather(flattenList([_me[k] for _me in _metrics])))
                for k in _metrics[0]
            }
            
            # Compute aggregated metrics
            val_metrics_4tb = aggregate_metrics_train_val(
                metrics,
                self.config.TRAINER.EPI_ERR_THR,
                config=self.config
            )
            
            # Track AUC for model checkpointing
            for thr in [5, 10, 20]:
                multi_val_metrics[f'auc@{thr}'].append(
                    val_metrics_4tb[f'auc@{thr}']
                )
            
            # [FIX] Log scalars using self.log
            for k, v in loss_scalars.items():
                mean_v = torch.stack(v).mean()
                self.log(f'val_{valset_idx}/avg_{k}', mean_v, on_epoch=True, logger=True)
            
            for k, v in val_metrics_4tb.items():
                self.log(f'metrics_{valset_idx}/{k}', v, on_epoch=True, logger=True)

            # 3. Aggregate figures
            aggregated_figures = defaultdict(list)
            for output_dict in outputs_set:
                step_figures = output_dict.get('figures', {})
                for key, fig_list in step_figures.items():
                    if fig_list:
                        aggregated_figures[key].extend(fig_list)

            figures = dict(aggregated_figures)
            
            # [FIX] Handle figure logging for both TensorBoard and Wandb
            # [CRITICAL FIX] Rename variable 'logger' to 'pl_logger' to avoid shadowing loguru.logger
            if self.trainer.global_rank == 0:
                for k, v in figures.items():
                    for plot_idx, fig in enumerate(v):
                        if fig is not None:
                            tag = f'val_match_{valset_idx}/{k}/pair-{plot_idx}'
                            
                            # Iterate over loggers
                            for pl_logger in self.trainer.loggers:
                                if isinstance(pl_logger, TensorBoardLogger):
                                    pl_logger.experiment.add_figure(tag, fig, cur_epoch, close=True)
                                elif isinstance(pl_logger, WandbLogger):
                                    import wandb
                                    pl_logger.experiment.log({tag: wandb.Image(fig)}, step=self.global_step)
                
                # Pretty print metrics
                # Now 'logger' correctly refers to loguru's logger because it wasn't shadowed
                logger.info(f'\nValidation set {valset_idx} metrics:')
                logger.info('\n' + pprint.pformat(val_metrics_4tb))
            
            plt.close('all')
        
        # Log aggregated AUC for checkpoint callback
        for thr in [5, 10, 20]:
            self.log(
                f'auc@{thr}',
                torch.tensor(np.mean(multi_val_metrics[f'auc@{thr}']))
            )
        
        # [FIX] Clear memory
        self.validation_step_outputs.clear()
    
    def test_step(self, batch, batch_idx):
        """Test step with runtime profiling."""
        with torch.autocast(
            enabled=self.config.AS_MAMBA.MP,
            device_type='cuda'
        ):
            # Time the inference
            self.start_event.record()
            
            # Feature extraction
            with self.profiler.profile("Backbone"):
                self.backbone(batch)
            
            # AS-Mamba matching
            with self.profiler.profile("AS-Mamba Matcher"):
                self.matcher(batch, mode='test')
            
            self.end_event.record()
            torch.cuda.synchronize()
            
            # Record runtime
            elapsed = self.start_event.elapsed_time(self.end_event)
            self.total_ms += elapsed
            batch['runtime'] = elapsed
        
        # Compute metrics
        ret_dict, rel_pair_names = self._compute_metrics(batch, compute_f1_score=False)

        # HPatches specific metrics
        if batch['dataset_name'][0] == 'HPatches':
            compute_homography_error(batch)
            ret_dict['metrics']['H_errs'] = batch['H_errs']
            ret_dict['metrics']['H_est_success'] = batch['H_est_success']
        
        # Optional: Save visualizations
        if self.config.TRAINER.get('SAVE_TEST_VIZ', False):
            path = str(self.viz_path / f'test_{batch_idx}')
            make_matching_figures(batch, 'confidence', path=f'{path}_confidence.png')
            
            if 'predict_flow' in batch:
                make_flow_visualization(batch, block_idx=-1, path=f'{path}_flow.png')
            if 'adaptive_spans' in batch:
                make_adaptive_span_visualization(batch, path=f'{path}_spans.png')
        
        # Dump results
        with self.profiler.profile("dump_results"):
            if self.dump_dir is not None:
                bs = batch['imagec_0'].shape[0]
                dumps = []
                
                for b_id in range(bs):
                    item = {}
                    mask = batch['m_bids'] == b_id
                    # [FIX] Explicit float cast before numpy conversion
                    epi_errs = batch['epi_errs'][mask].float().cpu().numpy()
                    correct_mask = epi_errs < 1e-4
                    
                    item['precision'] = np.mean(correct_mask) if len(correct_mask) > 0 else 0
                    item['n_correct'] = np.sum(correct_mask)
                    item['runtime'] = batch['runtime']
                    
                    for key in ['R_errs', 't_errs']:
                        item[key] = batch[key][b_id][0]
                    
                    if 'flow_errors' in batch and b_id < len(batch['flow_errors']):
                        item['flow_error'] = batch['flow_errors'][b_id]
                    
                    if 'adaptive_span_stats' in batch and b_id < len(batch['adaptive_span_stats']):
                        item['span_stats'] = batch['adaptive_span_stats'][b_id]
                    
                    dumps.append(item)
                
                ret_dict['dumps'] = dumps
        
        # [FIX] Accumulate outputs
        self.test_step_outputs.append(ret_dict)
        return ret_dict
    
    def on_test_epoch_end(self):
        """Aggregate test results and save."""
        outputs = self.test_step_outputs
        if not outputs:
            return

        # Aggregate metrics
        _metrics = [o['metrics'] for o in outputs]
        metrics = {
            k: flattenList(gather(flattenList([_me[k] for _me in _metrics])))
            for k in _metrics[0]
        }
        
        # Save dumps if specified
        if self.dump_dir is not None:
            Path(self.dump_dir).mkdir(parents=True, exist_ok=True)
            _dumps = flattenList([o['dumps'] for o in outputs])
            dumps = flattenList(gather(_dumps))
            logger.info(f'Results will be saved to: {self.dump_dir}')
        
        # Rank 0: compute and log final metrics
        if self.trainer.global_rank == 0:
            dataset_name = outputs[0].get('dataset_name', 'Unknown') # Note: dataset_name might not be in all outputs, simplistic access
            
            # Fallback if dataset_name is not directly in output (it's in batch, but stripped here unless added to ret_dict)
            # Assuming test sets are homogeneous
            
            if 'HPatches' in str(dataset_name):
                val_metrics_4tb = aggregate_metrics_hpatches(
                    metrics,
                    config=self.config
                )
            else:
                val_metrics_4tb = aggregate_metrics_test(
                    metrics,
                    self.config.TRAINER.EPI_ERR_THR,
                    config=self.config
                )
            
            logger.info('\n' + pprint.pformat(val_metrics_4tb))
            print(self.profiler.summary())
            
            logger.info('\n' + '=' * 80)
            logger.info('AS-Mamba Test Results:')
            logger.info('=' * 80)
            logger.info('\n' + pprint.pformat(val_metrics_4tb))
            
            print('Averaged Matching time over 1500 pairs: {:.2f} ms'.format(self.total_ms / 1500))
            
            if self.dump_dir is not None:
                save_path = Path(self.dump_dir) / 'AS_Mamba_pred_eval.npy'
                np.save(save_path, dumps)
                logger.info(f'Saved predictions to: {save_path}')
        
        # [FIX] Clear memory
        self.test_step_outputs.clear()