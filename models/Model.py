import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import pandas as pd
import time
from functools import partial
import math
from tqdm import tqdm

from torch_geometric.nn import LGConv

from torch_geometric.utils import dropout_edge, add_self_loops
# 新添加
from .loss_func import _L2_loss_mean, BPRLoss, InfoNCELoss, sce_loss
# 
from .legacy_diffusion_adapter import (
    LegacyDiffusionRLAdapter,
    build_denoise_pasted_style,
    build_gaussian,
)
# 新添加
from .rl_agent import (
    RLStateEncoder,
    RLPolicy,
    PPOMemory,
    bin_index_to_timestep,
    bin_index_to_noise_scale,
)
# 

from Params import args
device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
class SEDIRec(torch.nn.Module):
    def __init__(self, config, edge_index):
        super(SEDIRec, self).__init__()
        self.config = config
        self.users = config['users']
        self.items = config['items']
        self.entities = config['entities']
        self.relations = config['relations']
        self.interests = config['interests']
        self.layer = config['layer']
        self.emb_dim = config['dim']
        self.weight_decay = config['l2_reg']
        self.l2_reg_kge = config['l2_reg_kge']
        self.cf_weight = config['cf_weight']
        self.edge_drop = config['edge_dropout']
        self.message_drop_rate = config['message_dropout']
        self.message_drop = nn.Dropout(p=self.message_drop_rate)

        self.gcl_weight = config['gcl_weight']
        self.user_gcl_weight = config.get('user_gcl_weight', self.gcl_weight)
        self.item_gcl_weight = config.get('item_gcl_weight', self.gcl_weight)
        self.gcl_temp = config['gcl_temp']
        self.eps = config['eps']

        self.user_entity_emb = nn.Embedding(self.users+self.entities, self.emb_dim)
        nn.init.xavier_uniform_(self.user_entity_emb.weight)
        self.rel_emb = nn.Embedding(self.relations, self.emb_dim)
        nn.init.xavier_uniform_(self.rel_emb.weight)

        self.encoder_layer_emb_mask = config['encoder_layer_emb_mask']
        self.decoder_layer_emb_mask = config['decoder_layer_emb_mask']
        self._replace_rate = config['replace_rate']
        self._mask_token_rate = 1.0 - self._replace_rate
        self._drop_edge_rate = config['edge_mask_drop_edge_rate']
        self.interest_recon_weight = config['interest_recon_weight']
        self.criterion_emb_mask = self.setup_loss_fn(config['emb_mask_loss'], config['emb_mask_loss_alpha'])
        self.enc_mask_token = nn.Parameter(torch.zeros(1, self.emb_dim))
        self.encoder_to_decoder = nn.Linear(self.emb_dim, self.emb_dim)
        nn.init.xavier_uniform_(self.encoder_to_decoder.weight)

        self.total_epoch = config['total_epoch']
        self.increase_type = config['increase_type']
        self.min_mask_rate = config['min_mask_rate']
        self.max_mask_rate = config['max_mask_rate']

        self.noise_scale = config['noise_scale']
        self.noise_min = config['noise_min']
        self.noise_max = config['noise_max']
        self.steps = config['steps']
        default_diff_residual_weight = config.get('diff_residual_weight', 1.0)
        self.interest_diff_residual_weight = config.get(
            'interest_diff_residual_weight',
            default_diff_residual_weight,
        )
        self.kg_diff_residual_weight = config.get(
            'kg_diff_residual_weight',
            default_diff_residual_weight,
        )
        self.use_user_interest_branch = config.get('use_user_interest_branch', True)
        self.use_rl_hard_neg = config.get('use_rl_hard_neg', True)
        self.rl_t_bins = config.get('rl_t_bins', 20)
        self.rl_noise_scale_min = config.get('rl_noise_scale_min', 0.3)
        self.rl_noise_scale_max = config.get('rl_noise_scale_max', 1.5)
        self.rl_reward_clip = config.get('rl_reward_clip', None)
        self.rl_struct_reward_weight = config.get('rl_struct_reward_weight', 0.05)
        self.rl_store_memory = True
        self.diffusion_rl_active = True

        self.propagate = LGConv(normalize=True)

        if config['add_self_loops']:
            edge_index, _ = add_self_loops(edge_index)
        self.edge_index = edge_index
        self.bpr = BPRLoss()

        # Always use legacy diffusion RL adapter (no non-legacy diffusion path).
        self.d_emb_size = config.get('d_emb_size', self.emb_dim)
        gauss_cfg = {
            'noise_scale': self.noise_scale,
            'noise_min': self.noise_min,
            'noise_max': self.noise_max,
            'steps': self.steps,
            'beta_fixed': config.get('beta_fixed', True),
        }
        denoise_dropout = config.get('denoise_dropout', 0.5)
        self.diffusion_process = build_gaussian(gauss_cfg).to(device)
        interests_denoise = build_denoise_pasted_style(
            self.emb_dim, self.d_emb_size, args.norm, denoise_dropout
        ).to(device)
        ckg_denoise = build_denoise_pasted_style(
            self.emb_dim, self.d_emb_size, args.norm, denoise_dropout
        ).to(device)
        self.cikg_denoise = build_denoise_pasted_style(
            self.emb_dim, self.d_emb_size, args.norm, denoise_dropout
        ).to(device)
        self.interests_diffusion = LegacyDiffusionRLAdapter(
            interests_denoise, self.emb_dim, self.diffusion_process
        ).to(device)
        self.ckg_diffusion = LegacyDiffusionRLAdapter(
            ckg_denoise, self.emb_dim, self.diffusion_process
        ).to(device)
        # 新添加
        rl_state_dim = config.get('rl_state_dim', 256)
        self.active_quantile = config.get('active_quantile', 0.7)
        self.rl_struct_dim = config.get('rl_struct_dim', 3)
        self.rl_struct_scale = config.get('rl_struct_scale', 5.0)
        if self.use_rl_hard_neg and self.diffusion_rl_active:
            self.state_encoder_i = RLStateEncoder(
                self.emb_dim, struct_dim=self.rl_struct_dim, state_dim=rl_state_dim
            ).to(device)
            self.state_encoder_k = RLStateEncoder(
                self.emb_dim, struct_dim=self.rl_struct_dim, state_dim=rl_state_dim
            ).to(device)
            self.rl_policy_i = RLPolicy(state_dim=rl_state_dim, num_bins=self.rl_t_bins).to(device)
            self.rl_policy_k = RLPolicy(state_dim=rl_state_dim, num_bins=self.rl_t_bins).to(device)
            self.ppo_memory_i = PPOMemory()
            self.ppo_memory_k = PPOMemory()
        else:
            self.state_encoder_i = None
            self.state_encoder_k = None
            self.rl_policy_i = None
            self.rl_policy_k = None
            self.ppo_memory_i = None
            self.ppo_memory_k = None

        # Keep hard_neg_weight as a fallback for older configs.
        self.diffusion_hard_neg_weight = config.get(
            'diffusion_hard_neg_weight',
            config.get('hard_neg_weight', 1.0),
        )

        # RL state buffers computed once in `set_graph_stats()`.
        self.user_struct_feat = None  # (num_users, rl_struct_dim) on device
        self.active_user_ids = None
# 
    def setup_loss_fn(self, loss_fn, alpha_l=2):
        if loss_fn == "mse":
            criterion = nn.MSELoss()
        elif loss_fn == "sce":
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion

    def set_graph_stats(self, edge_index_cf, num_users, edge_index_interest=None):
        # 新添加
        num_nodes = self.users + self.entities
        degree = torch.zeros(num_nodes, dtype=torch.long)
        src = edge_index_cf[0]
        degree.scatter_add_(0, src.cpu(), torch.ones_like(src.cpu(), dtype=torch.long))
        user_degree = degree[:num_users].float()
        threshold = user_degree.quantile(self.active_quantile)
        active_mask = user_degree > threshold
        self.active_user_ids = active_mask.nonzero(as_tuple=False).squeeze(-1)

        max_deg = user_degree.max().clamp(min=1.0)

        # Per-user structural features (rl_struct_dim), for RL state
        degree_centrality = (user_degree / max_deg).clamp(0.0, 1.0)
        active_flag = torch.zeros(num_users, dtype=torch.float32)
        if self.active_user_ids is not None and self.active_user_ids.numel() > 0:
            active_flag[self.active_user_ids.cpu()] = 1.0

        # 当前版本 RL state 只需要 degree/active_flag/log_deg_norm
        log_deg_norm = (torch.log1p(user_degree) / torch.log1p(max_deg)).clamp(0.0, 1.0)

        # RL state 只保留三个“用户活跃度/连接强度”标量：
        # degree_centrality + active_flag + log_deg_norm
        self.user_struct_feat = torch.stack(
            [degree_centrality, active_flag, log_deg_norm],
            dim=-1,
        ).to(device)

        # 当前 RL state 不再使用这些统计量（保留 active_user_ids 供 active_flag 使用）
# 
    def compute(self, x=None, edge_index=None, perturbed=False, mess_drop=False, layer_num=None):
        if x == None:
            emb = self.user_entity_emb.weight
        else:
            emb = x

        if self.message_drop_rate > 0.0 and mess_drop:
            emb = self.message_drop(emb)
        all_layer = [emb]
        if layer_num != None:
            layers = layer_num
        else:
            layers = self.layer

        for layer in range(layers):
            if edge_index == None:
                emb = self.propagate(emb, self.edge_index)
            else:
                emb = self.propagate(emb, edge_index)
            if perturbed:
                random_noise = torch.rand_like(emb).to(self.config['device'])
                emb += torch.sign(emb) * F.normalize(random_noise, dim=-1) * self.eps
            all_layer.append(emb)
        all_layer = torch.stack(all_layer, dim=1)
        all_layer = torch.mean(all_layer, dim=1)
        return all_layer                                 
        
    def forward(self, user_idx, pos_item, neg_item, graph_ig, graph_kg, graph_cf):
        if self.edge_drop > 0.0:
            use_edge, _ = dropout_edge(edge_index=self.edge_index, force_undirected=True, p=self.edge_drop, training=self.training)
            all_layer = self.compute(edge_index=use_edge, mess_drop=True)
        else:
            all_layer = self.compute(mess_drop=True)

        # batch 节点（用于非 RL 对齐/调试）
        self.current_batch_nodes = torch.cat([user_idx, pos_item, neg_item]).unique()
        # RL：当前 batch 中出现的所有用户都参与（结构特征里的 active_flag / 度等区分活跃度）
        self.current_rl_nodes = user_idx.unique()

        loss_cross_domain_contrastive = self.cross_domain_contrastive_loss(
            graph_ig.edge_index,
            graph_kg.edge_index,
            graph_cf.edge_index,
            all_layer,
            user_idx=user_idx,
            pos_item=pos_item,
            neg_item=neg_item,
        )

        user_emb = all_layer[user_idx]
        pos_emb = all_layer[pos_item]
        neg_emb = all_layer[neg_item]

        users_emb_ego = self.user_entity_emb(user_idx)
        pos_emb_ego = self.user_entity_emb(pos_item)
        neg_emb_ego = self.user_entity_emb(neg_item)

        pos_score = (user_emb * pos_emb).squeeze()
        neg_score = (user_emb * neg_emb).squeeze()
        cf_loss = self.bpr(torch.sum(pos_score, dim=-1), torch.sum(neg_score, dim=-1))

        reg_loss = (1/2)*(users_emb_ego.norm(p=2).pow(2)+pos_emb_ego.norm(p=2).pow(2)+neg_emb_ego.norm(p=2).pow(2))/float(len(user_idx))

        loss = self.cf_weight*cf_loss + reg_loss*self.weight_decay+loss_cross_domain_contrastive

        return loss

    def _legacy_cross_domain_contrastive_loss(self, edge_index_interest, edge_index_kg, edge_index_cf, edge_index):
        all_layer_1 = self.compute(edge_index=edge_index_cf, perturbed=False, mess_drop=False)
        if self.use_user_interest_branch:
            all_layer_2 = self.compute(edge_index=edge_index_interest, perturbed=False, mess_drop=False)
            pre_fuse_layer_2 = all_layer_2
            pre_diff_layer_2 = F.normalize(all_layer_2, dim=1)
        else:
            all_layer_2 = None
            pre_fuse_layer_2 = None
            pre_diff_layer_2 = None
        all_layer_3 = self.compute(edge_index=edge_index_kg, perturbed=False, mess_drop=False)
        pre_fuse_layer_3 = all_layer_3
        pre_diff_layer_3 = F.normalize(all_layer_3, dim=1)

        all_layer_4 = edge_index
        all_layer_1 = F.normalize(all_layer_1, dim=1)
        all_layer_4 = F.normalize(all_layer_4, dim=1)

        if not self.use_user_interest_branch:
            diff_loss_c, out_c = self.ckg_diffusion.gaussian.training_losses2(
                self.ckg_diffusion.denoise, all_layer_1, all_layer_3
            )
            all_layer_3 = F.normalize(
                pre_fuse_layer_3 + self.kg_diff_residual_weight * out_c,
                dim=1,
            )
            item_gcl_loss = InfoNCELoss(all_layer_4, all_layer_3, self.gcl_temp)
            return diff_loss_c.mean() + self.item_gcl_weight * item_gcl_loss

        diff_loss_i, out_i = self.interests_diffusion.gaussian.training_losses2(
            self.interests_diffusion.denoise, all_layer_1, all_layer_2
        )
        diff_loss_c, out_c = self.ckg_diffusion.gaussian.training_losses2(
            self.ckg_diffusion.denoise, all_layer_1, all_layer_3
        )
        diff_loss = diff_loss_i.mean() + diff_loss_c.mean()
        # 新添加
        if self.use_rl_hard_neg and self.diffusion_rl_active:
            rl_nodes = self.current_rl_nodes
            if rl_nodes.numel() > 0:
                main_rl = all_layer_4[rl_nodes]
                state_aux_i_rl = pre_diff_layer_2[rl_nodes]
                state_aux_k_rl = pre_diff_layer_3[rl_nodes]
                pre_fuse_aux_i_rl = pre_fuse_layer_2[rl_nodes]
                pre_fuse_aux_k_rl = pre_fuse_layer_3[rl_nodes]
                base_out_i_rl = out_i[rl_nodes]
                base_out_k_rl = out_c[rl_nodes]

                struct_feat = (
                    self.user_struct_feat[rl_nodes].to(main_rl.device)
                    if self.user_struct_feat is not None
                    else torch.zeros(
                        (rl_nodes.numel(), self.rl_struct_dim), device=main_rl.device
                    )
                )
                struct_feat = struct_feat * self.rl_struct_scale
                raw_state_i = torch.cat([state_aux_i_rl, struct_feat], dim=-1)
                raw_state_k = torch.cat([state_aux_k_rl, struct_feat], dim=-1)
                state_i = self.state_encoder_i.encode_concat(raw_state_i)
                state_k = self.state_encoder_k.encode_concat(raw_state_k)

                raw_action_i, log_prob_i, value_i, _entropy_i = self.rl_policy_i.act(state_i)
                raw_action_k, log_prob_k, value_k, _entropy_k = self.rl_policy_k.act(state_k)
                t_idx_i = raw_action_i.detach()
                t_idx_k = raw_action_k.detach()
                T_i = int(self.interests_diffusion.timesteps)
                T_k = int(self.ckg_diffusion.timesteps)
                t_i = bin_index_to_timestep(t_idx_i, T_i, self.rl_t_bins).to(main_rl.device)
                t_k = bin_index_to_timestep(t_idx_k, T_k, self.rl_t_bins).to(main_rl.device)

                diff_i_rl = self.interests_diffusion.reconstruct_x0(pre_fuse_aux_i_rl, t=t_i)
                diff_k_rl = self.ckg_diffusion.reconstruct_x0(pre_fuse_aux_k_rl, t=t_k)
                base_aux_i_rl = F.normalize(
                    pre_fuse_aux_i_rl + self.interest_diff_residual_weight * base_out_i_rl,
                    dim=1,
                    eps=1e-8,
                )
                base_aux_k_rl = F.normalize(
                    pre_fuse_aux_k_rl + self.kg_diff_residual_weight * base_out_k_rl,
                    dim=1,
                    eps=1e-8,
                )
                updated_aux_i_rl = F.normalize(
                    pre_fuse_aux_i_rl + self.interest_diff_residual_weight * diff_i_rl,
                    dim=1,
                    eps=1e-8,
                )
                updated_aux_k_rl = F.normalize(
                    pre_fuse_aux_k_rl + self.kg_diff_residual_weight * diff_k_rl,
                    dim=1,
                    eps=1e-8,
                )

                base_loss_i, updated_loss_i = self._info_nce_losses(
                    base_aux_i_rl.detach(),
                    updated_aux_i_rl.detach(),
                    main_rl.detach(),
                    self.gcl_temp,
                )
                base_loss_k, updated_loss_k = self._info_nce_losses(
                    base_aux_k_rl.detach(),
                    updated_aux_k_rl.detach(),
                    main_rl.detach(),
                    self.gcl_temp,
                )
                reward_i = base_loss_i - updated_loss_i
                reward_k = base_loss_k - updated_loss_k
                if self.rl_reward_clip is not None:
                    reward_i = reward_i.clamp(-float(self.rl_reward_clip), float(self.rl_reward_clip))
                    reward_k = reward_k.clamp(-float(self.rl_reward_clip), float(self.rl_reward_clip))
                done_i = torch.ones_like(reward_i)
                done_k = torch.ones_like(reward_k)
                self.ppo_memory_i.store(
                    raw_state_i.detach(),
                    raw_action_i.detach(),
                    log_prob_i.detach(),
                    value_i.detach(),
                    reward_i.detach(),
                    done_i.detach(),
                )
                self.ppo_memory_k.store(
                    raw_state_k.detach(),
                    raw_action_k.detach(),
                    log_prob_k.detach(),
                    value_k.detach(),
                    reward_k.detach(),
                    done_k.detach(),
                )

                debug_epoch = getattr(self.rl_policy_i, "_debug_epoch", None)
                debug_printed_epoch = getattr(self.rl_policy_i, "_debug_printed_epoch_diffusion", None)
                if self.rl_policy_i.training and debug_epoch is not None and debug_printed_epoch != debug_epoch:
                    try:
                        rm_i = reward_i.mean().item()
                        rm_k = reward_k.mean().item()
                        bi = base_loss_i.mean().item()
                        ui = updated_loss_i.mean().item()
                        bk = base_loss_k.mean().item()
                        uk = updated_loss_k.mean().item()
                        do_i = (diff_i_rl - base_out_i_rl).abs().mean().item()
                        da_i = (updated_aux_i_rl - base_aux_i_rl).abs().mean().item()
                        do_k = (diff_k_rl - base_out_k_rl).abs().mean().item()
                        da_k = (updated_aux_k_rl - base_aux_k_rl).abs().mean().item()
                        print(
                            f"[RLDEBUG] epoch={debug_epoch} rl_nodes={rl_nodes.numel()} "
                            f"t_i mean={t_i.float().mean():.2f} min={t_i.min().item()} max={t_i.max().item()} "
                            f"t_k mean={t_k.float().mean():.2f} min={t_k.min().item()} max={t_k.max().item()} "
                            f"reward_i_mean={rm_i:.8e} reward_k_mean={rm_k:.8e} "
                            f"base_i={bi:.8e} updated_i={ui:.8e} "
                            f"base_k={bk:.8e} updated_k={uk:.8e} "
                            f"out_delta_i={do_i:.8e} aux_delta_i={da_i:.8e} "
                            f"out_delta_k={do_k:.8e} aux_delta_k={da_k:.8e}"
                        )
                    except Exception:
                        pass
                    self.rl_policy_i._debug_printed_epoch_diffusion = debug_epoch
                    self.rl_policy_k._debug_printed_epoch_diffusion = debug_epoch

                out_i = out_i.clone()
                out_c = out_c.clone()
                out_i[rl_nodes] = diff_i_rl
                out_c[rl_nodes] = diff_k_rl

        all_layer_2 = pre_fuse_layer_2 + self.interest_diff_residual_weight * out_i
        all_layer_3 = pre_fuse_layer_3 + self.kg_diff_residual_weight * out_c
        all_layer_2 = F.normalize(all_layer_2, dim=1)
        all_layer_3 = F.normalize(all_layer_3, dim=1)
        user_gcl_loss = InfoNCELoss(all_layer_4, all_layer_2, self.gcl_temp)
        item_gcl_loss = InfoNCELoss(all_layer_4, all_layer_3, self.gcl_temp)

#   return diff_loss+self.gcl_weight*gcl_loss
        return (
            diff_loss
            + self.user_gcl_weight * user_gcl_loss
            + self.item_gcl_weight * item_gcl_loss
        )

    def cross_domain_contrastive_loss(
        self,
        edge_index_interest,
        edge_index_kg,
        edge_index_cf,
        edge_index,
        user_idx=None,
        pos_item=None,
        neg_item=None,
    ):
        all_layer_1 = self.compute(edge_index=edge_index_cf, perturbed=False, mess_drop=False)
        if self.use_user_interest_branch:
            all_layer_2 = self.compute(edge_index=edge_index_interest, perturbed=False, mess_drop=False)
            pre_fuse_layer_2 = all_layer_2
            pre_diff_layer_2 = F.normalize(all_layer_2, dim=1)
        else:
            all_layer_2 = None
            pre_fuse_layer_2 = None
            pre_diff_layer_2 = None
        all_layer_3 = self.compute(edge_index=edge_index_kg, perturbed=False, mess_drop=False)
        pre_fuse_layer_3 = all_layer_3
        pre_diff_layer_3 = F.normalize(all_layer_3, dim=1)

        all_layer_1 = F.normalize(all_layer_1, dim=1)
        all_layer_4 = F.normalize(edge_index, dim=1)

        rl_nodes = None
        raw_state_i = raw_state_k = None
        raw_action_i = raw_action_k = None
        log_prob_i = log_prob_k = None
        value_i = value_k = None
        rl_t_i = rl_t_k = None
        hard_neg_weight_i_rl = hard_neg_weight_k_rl = None

        if self.use_user_interest_branch and self.use_rl_hard_neg and self.diffusion_rl_active:
            if user_idx is not None:
                rl_nodes = user_idx.detach().unique().to(all_layer_2.device)
            else:
                rl_nodes = torch.arange(self.users, device=all_layer_2.device)
            if rl_nodes.numel() > 0:
                state_aux_i_rl = pre_diff_layer_2[rl_nodes]
                state_aux_k_rl = pre_diff_layer_3[rl_nodes]
                struct_feat = (
                    self.user_struct_feat[rl_nodes].to(state_aux_i_rl.device)
                    if self.user_struct_feat is not None
                    else torch.zeros(
                        (rl_nodes.numel(), self.rl_struct_dim), device=state_aux_i_rl.device
                    )
                )
                struct_feat = struct_feat * self.rl_struct_scale
                raw_state_i = torch.cat([state_aux_i_rl, struct_feat], dim=-1)
                raw_state_k = torch.cat([state_aux_k_rl, struct_feat], dim=-1)
                state_i = self.state_encoder_i.encode_concat(raw_state_i)
                state_k = self.state_encoder_k.encode_concat(raw_state_k)

                raw_action_i, log_prob_i, value_i, _entropy_i = self.rl_policy_i.act(state_i)
                raw_action_k, log_prob_k, value_k, _entropy_k = self.rl_policy_k.act(state_k)
                rl_t_i = bin_index_to_timestep(
                    raw_action_i.detach(),
                    int(self.interests_diffusion.timesteps),
                    self.rl_t_bins,
                ).to(all_layer_2.device)
                rl_t_k = bin_index_to_timestep(
                    raw_action_k.detach(),
                    int(self.ckg_diffusion.timesteps),
                    self.rl_t_bins,
                ).to(all_layer_3.device)
                hard_neg_weight_i_rl = torch.full(
                    (rl_nodes.numel(),),
                    float(self.diffusion_hard_neg_weight),
                    device=all_layer_2.device,
                    dtype=all_layer_2.dtype,
                )
                hard_neg_weight_k_rl = torch.full(
                    (rl_nodes.numel(),),
                    float(self.diffusion_hard_neg_weight),
                    device=all_layer_3.device,
                    dtype=all_layer_3.dtype,
                )

        if self.use_user_interest_branch:
            ts_i = torch.randint(
                0,
                int(self.interests_diffusion.timesteps),
                (all_layer_2.size(0),),
                device=all_layer_2.device,
                dtype=torch.long,
            )
            diff_loss_i, out_i, x_t_i = self.interests_diffusion.gaussian.training_losses2(
                self.interests_diffusion.denoise,
                all_layer_1,
                all_layer_2,
                ts=ts_i,
                return_xt=True,
            )
        else:
            diff_loss_i = None
            out_i = None
            x_t_i = None
        ts_k = torch.randint(
            0,
            int(self.ckg_diffusion.timesteps),
            (all_layer_3.size(0),),
            device=all_layer_3.device,
            dtype=torch.long,
        )
        diff_loss_c, out_c, x_t_k = self.ckg_diffusion.gaussian.training_losses2(
            self.ckg_diffusion.denoise,
            all_layer_1,
            all_layer_3,
            ts=ts_k,
            return_xt=True,
        )
        diff_loss = diff_loss_c.mean()
        if diff_loss_i is not None:
            diff_loss = diff_loss + diff_loss_i.mean()

        if self.use_user_interest_branch:
            all_layer_2 = F.normalize(
                pre_fuse_layer_2 + self.interest_diff_residual_weight * out_i,
                dim=1,
                eps=1e-8,
            )
        all_layer_3 = F.normalize(
            pre_fuse_layer_3 + self.kg_diff_residual_weight * out_c,
            dim=1,
            eps=1e-8,
        )
        hard_neg_i = hard_neg_k = None
        hard_weight_i = hard_weight_k = None
        if rl_nodes is not None and rl_nodes.numel() > 0:
            hard_neg_i = all_layer_2.detach().clone()
            hard_neg_k = all_layer_3.detach().clone()
            hard_neg_i[rl_nodes] = F.normalize(
                self._one_step_denoised_hard_negative(
                    self.interests_diffusion.gaussian,
                    self.interests_diffusion.denoise,
                    pre_fuse_layer_2[rl_nodes],
                    rl_t_i,
                ),
                dim=1,
                eps=1e-8,
            )
            hard_neg_k[rl_nodes] = F.normalize(
                self._one_step_denoised_hard_negative(
                    self.ckg_diffusion.gaussian,
                    self.ckg_diffusion.denoise,
                    pre_fuse_layer_3[rl_nodes],
                    rl_t_k,
                ),
                dim=1,
                eps=1e-8,
            )
            hard_weight_i = torch.zeros(
                all_layer_2.size(0), device=all_layer_2.device, dtype=all_layer_2.dtype
            )
            hard_weight_k = torch.zeros(
                all_layer_3.size(0), device=all_layer_3.device, dtype=all_layer_3.dtype
            )
            hard_weight_i[rl_nodes] = hard_neg_weight_i_rl
            hard_weight_k[rl_nodes] = hard_neg_weight_k_rl

        gcl_loss = 0.0
        if self.use_user_interest_branch:
            user_gcl_loss = self._info_nce_loss_with_optional_hard_neg(
                all_layer_4,
                all_layer_2,
                hard_neg_i,
                self.gcl_temp,
                hard_weight=hard_weight_i,
            )
            gcl_loss = gcl_loss + self.user_gcl_weight * user_gcl_loss
        item_gcl_loss = self._info_nce_loss_with_optional_hard_neg(
            all_layer_4,
            all_layer_3,
            hard_neg_k,
            self.gcl_temp,
            hard_weight=hard_weight_k,
        )
        gcl_loss = gcl_loss + self.item_gcl_weight * item_gcl_loss

        if (
            self.use_rl_hard_neg
            and self.diffusion_rl_active
            and self.rl_store_memory
            and rl_nodes is not None
            and rl_nodes.numel() > 0
        ):
            cf_rl = all_layer_1[rl_nodes].detach()
            main_rl = all_layer_4[rl_nodes].detach()
            aux_i_rl = all_layer_2[rl_nodes].detach()
            aux_k_rl = all_layer_3[rl_nodes].detach()
            loss_i_rl = self._info_nce_single_loss(aux_i_rl, main_rl, self.gcl_temp)
            loss_k_rl = self._info_nce_single_loss(aux_k_rl, main_rl, self.gcl_temp)
            cf_align_i = F.cosine_similarity(aux_i_rl, cf_rl, dim=-1)
            cf_align_k = F.cosine_similarity(aux_k_rl, cf_rl, dim=-1)
            if user_idx is not None and pos_item is not None and neg_item is not None:
                batch_user_emb = all_layer_4[user_idx].detach()
                batch_pos_emb = all_layer_4[pos_item].detach()
                batch_neg_emb = all_layer_4[neg_item].detach()
                pos_score = torch.sum(batch_user_emb * batch_pos_emb, dim=-1)
                neg_score = torch.sum(batch_user_emb * batch_neg_emb, dim=-1)
                bpr_per_interaction = -F.logsigmoid(pos_score - neg_score)

                reward_sum = torch.zeros(rl_nodes.numel(), device=main_rl.device)
                reward_count = torch.zeros(rl_nodes.numel(), device=main_rl.device)
                node_pos = torch.full(
                    (self.users,),
                    -1,
                    dtype=torch.long,
                    device=main_rl.device,
                )
                node_pos[rl_nodes] = torch.arange(rl_nodes.numel(), device=main_rl.device)
                mapped_pos = node_pos[user_idx]
                valid_pos = mapped_pos >= 0
                centered_bpr_reward = bpr_per_interaction.mean().detach() - bpr_per_interaction
                reward_sum.index_add_(0, mapped_pos[valid_pos], centered_bpr_reward[valid_pos])
                reward_count.index_add_(
                    0,
                    mapped_pos[valid_pos],
                    torch.ones_like(centered_bpr_reward[valid_pos]),
                )
                bpr_reward = reward_sum / reward_count.clamp(min=1.0)
                reward_i = bpr_reward
                reward_k = bpr_reward
            else:
                reward_i = -loss_i_rl
                reward_k = -loss_k_rl
            if self.rl_reward_clip is not None:
                reward_i = reward_i.clamp(-float(self.rl_reward_clip), float(self.rl_reward_clip))
                reward_k = reward_k.clamp(-float(self.rl_reward_clip), float(self.rl_reward_clip))
            done_i = torch.ones_like(reward_i)
            done_k = torch.ones_like(reward_k)
            self.ppo_memory_i.store(
                raw_state_i.detach(),
                raw_action_i.detach(),
                log_prob_i.detach(),
                value_i.detach(),
                reward_i.detach(),
                done_i.detach(),
            )
            self.ppo_memory_k.store(
                raw_state_k.detach(),
                raw_action_k.detach(),
                log_prob_k.detach(),
                value_k.detach(),
                reward_k.detach(),
                done_k.detach(),
            )

            debug_epoch = getattr(self.rl_policy_i, "_debug_epoch", None)
            debug_printed_epoch = getattr(self.rl_policy_i, "_debug_printed_epoch_diffusion", None)
            if self.rl_policy_i.training and debug_epoch is not None and debug_printed_epoch != debug_epoch:
                try:
                    logits_i, _ = self.rl_policy_i(state_i)
                    logits_k, _ = self.rl_policy_k(state_k)
                    dist_i = torch.distributions.Categorical(logits=logits_i)
                    dist_k = torch.distributions.Categorical(logits=logits_k)
                    entropy_i = dist_i.entropy().mean()
                    entropy_k = dist_k.entropy().mean()
                    max_entropy = math.log(max(int(self.rl_t_bins), 1))
                    action_hist_i = torch.bincount(
                        raw_action_i.detach().cpu(),
                        minlength=int(self.rl_t_bins),
                    ).float()
                    action_hist_k = torch.bincount(
                        raw_action_k.detach().cpu(),
                        minlength=int(self.rl_t_bins),
                    ).float()
                    action_hist_i = action_hist_i / action_hist_i.sum().clamp(min=1.0)
                    action_hist_k = action_hist_k / action_hist_k.sum().clamp(min=1.0)
                    top_i = torch.topk(action_hist_i, k=min(3, action_hist_i.numel()))
                    top_k = torch.topk(action_hist_k, k=min(3, action_hist_k.numel()))
                    hist_i_msg = ",".join(
                        f"{idx.item()}:{val.item():.3f}"
                        for val, idx in zip(top_i.values, top_i.indices)
                    )
                    hist_k_msg = ",".join(
                        f"{idx.item()}:{val.item():.3f}"
                        for val, idx in zip(top_k.values, top_k.indices)
                    )
                    struct_debug = (
                        self.user_struct_feat[rl_nodes].to(hard_neg_weight_i_rl.device)
                        if self.user_struct_feat is not None
                        else None
                    )
                    activity_msg = ""
                    if struct_debug is not None and struct_debug.numel() > 0:
                        active_mask = struct_debug[:, 1] > 0.5
                        inactive_mask = ~active_mask
                        if inactive_mask.any() and active_mask.any():
                            activity_msg = (
                                f"inactive_hnw_i={hard_neg_weight_i_rl[inactive_mask].float().mean():.4f} "
                                f"active_hnw_i={hard_neg_weight_i_rl[active_mask].float().mean():.4f} "
                                f"inactive_hnw_k={hard_neg_weight_k_rl[inactive_mask].float().mean():.4f} "
                                f"active_hnw_k={hard_neg_weight_k_rl[active_mask].float().mean():.4f} "
                            )
                    print(
                        f"[RLDEBUG] epoch={debug_epoch} rl_nodes={rl_nodes.numel()} "
                        f"t_i mean={rl_t_i.float().mean():.2f} min={rl_t_i.min().item()} max={rl_t_i.max().item()} "
                        f"t_k mean={rl_t_k.float().mean():.2f} min={rl_t_k.min().item()} max={rl_t_k.max().item()} "
                        f"hnw_i mean={hard_neg_weight_i_rl.float().mean():.4f} "
                        f"min={hard_neg_weight_i_rl.min().item():.4f} max={hard_neg_weight_i_rl.max().item():.4f} "
                        f"hnw_k mean={hard_neg_weight_k_rl.float().mean():.4f} "
                        f"min={hard_neg_weight_k_rl.min().item():.4f} max={hard_neg_weight_k_rl.max().item():.4f} "
                        f"{activity_msg}"
                        f"reward_i_mean={reward_i.mean().item():.8e} "
                        f"reward_k_mean={reward_k.mean().item():.8e} "
                        f"reward_i_std={reward_i.float().std(unbiased=False).item():.8e} "
                        f"reward_k_std={reward_k.float().std(unbiased=False).item():.8e} "
                        f"bpr_reward_mean={reward_i.mean().item():.8e} "
                        f"bpr_reward_std={reward_i.float().std(unbiased=False).item():.8e} "
                        f"entropy_i={entropy_i.item():.4f}/{max_entropy:.4f} "
                        f"entropy_k={entropy_k.item():.4f}/{max_entropy:.4f} "
                        f"hist_i={hist_i_msg} "
                        f"hist_k={hist_k_msg} "
                        f"cf_align_i={cf_align_i.mean().item():.8e} "
                        f"cf_align_k={cf_align_k.mean().item():.8e} "
                        f"nce_i={loss_i_rl.mean().item():.8e} "
                        f"nce_k={loss_k_rl.mean().item():.8e}"
                    )
                except Exception:
                    pass
                self.rl_policy_i._debug_printed_epoch_diffusion = debug_epoch
                self.rl_policy_k._debug_printed_epoch_diffusion = debug_epoch

        return diff_loss + gcl_loss

    def _info_nce_improvement_reward(self, base_aux_emb, updated_aux_emb, main_emb, temperature):
        base_sim = (main_emb @ base_aux_emb.T) / temperature
        updated_sim = (main_emb @ updated_aux_emb.T) / temperature

        base_loss = -torch.diag(F.log_softmax(base_sim, dim=1))
        updated_loss = -torch.diag(F.log_softmax(updated_sim, dim=1))
        return base_loss - updated_loss

    def _info_nce_losses(self, base_aux_emb, updated_aux_emb, main_emb, temperature):
        base_sim = (main_emb @ base_aux_emb.T) / temperature
        updated_sim = (main_emb @ updated_aux_emb.T) / temperature

        base_loss = -torch.diag(F.log_softmax(base_sim, dim=1))
        updated_loss = -torch.diag(F.log_softmax(updated_sim, dim=1))
        return base_loss, updated_loss

    def _info_nce_single_loss(self, aux_emb, main_emb, temperature):
        sim = (main_emb @ aux_emb.T) / temperature
        return -torch.diag(F.log_softmax(sim, dim=1))

    def _one_step_denoised_hard_negative(self, gaussian, denoise_model, x_start, t):
        t = t.to(device=x_start.device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_t = gaussian.q_sample(x_start, t, noise)
        return denoise_model(x_t, t)

    def _info_nce_loss_with_optional_hard_neg(
        self,
        view1,
        view2,
        hard_neg,
        temperature,
        hard_weight=None,
    ):
        if hard_neg is None:
            return InfoNCELoss(view1, view2, temperature)
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        hard_neg = F.normalize(hard_neg, dim=1)

        sim_matrix = (view1 @ view2.T) / temperature
        hard_sim = (view1 * hard_neg).sum(dim=-1, keepdim=True) / temperature
        if hard_weight is not None:
            hard_weight = hard_weight.to(device=hard_sim.device, dtype=hard_sim.dtype)
            hard_sim = hard_sim * hard_weight.unsqueeze(-1)
        full_sim = torch.cat([sim_matrix, hard_sim], dim=1)
        labels = torch.arange(view1.size(0), device=view1.device)
        return F.cross_entropy(full_sim, labels)

    def _weighted_info_nce_loss(self, view1, view2, temperature, row_weight=None):
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        sim = (view1 @ view2.T) / temperature
        per_node_loss = -torch.diag(F.log_softmax(sim, dim=1))
        if row_weight is None:
            return per_node_loss.mean()
        row_weight = row_weight.to(device=per_node_loss.device, dtype=per_node_loss.dtype)
        row_weight = row_weight / row_weight.mean().clamp(min=1e-8)
        return (per_node_loss * row_weight).mean()
# 
    def encoding_mask_noise(self, x, mask_rate=0.3):
        num_nodes = x.shape[0]
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(mask_rate * num_nodes)

        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes: ]

        if self._replace_rate > 0:
            num_noise_nodes = int(self._replace_rate * num_mask_nodes)
            perm_mask = torch.randperm(num_mask_nodes, device=x.device)
            token_nodes = mask_nodes[perm_mask[: int(self._mask_token_rate * num_mask_nodes)]]
            noise_nodes = mask_nodes[perm_mask[-int(self._replace_rate * num_mask_nodes):]]
            noise_to_be_chosen = torch.randperm(num_nodes, device=x.device)[:num_noise_nodes]

            out_x = x.clone()
            out_x[noise_nodes] = x[noise_to_be_chosen]
        else:
            out_x = x.clone()
            token_nodes = mask_nodes

        out_x[token_nodes] = 0.0
        out_x[token_nodes] += self.enc_mask_token

        return out_x, (mask_nodes, keep_nodes)

    def get_score_matrix(self):
        all_layer = self.compute()
        U_e = all_layer[:self.users].detach().cpu()
        V_e = all_layer[self.users:self.users+self.items].detach().cpu()
        score_matrix = torch.matmul(U_e, V_e.t())
        return score_matrix

    def get_kg_loss(self, batch_h, batch_t_pos, batch_t_neg, batch_r):
        h = self.user_entity_emb(batch_h)
        t_pos = self.user_entity_emb(batch_t_pos)
        t_neg = self.user_entity_emb(batch_t_neg)
        r = self.rel_emb(batch_r)
        pos_score = torch.sum(torch.pow(h + r - t_pos, 2), dim=1)
        neg_score = torch.sum(torch.pow(h + r - t_neg, 2), dim=1)
        kg_loss = (-1.0) * F.logsigmoid(neg_score - pos_score)
        kg_loss = torch.mean(kg_loss)
        l2_loss = _L2_loss_mean(h) + _L2_loss_mean(r) + _L2_loss_mean(t_pos) + _L2_loss_mean(t_neg)
        loss = kg_loss + self.l2_reg_kge * l2_loss
        return loss
