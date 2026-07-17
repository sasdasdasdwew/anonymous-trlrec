import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from prettytable import PrettyTable
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, coalesce

from Params import args
from evaluate import eval_model
from interest_graph_pipeline import (
    build_interest_graph_from_embeddings,
    encode_interest_texts,
    load_interest_triples,
)
from models.Model import SEDIRec
from models.interest_graph_rl import (
    InterestGraphPolicy,
    PPOMemory as InterestGraphPPOMemory,
    apply_action_to_embeddings,
    build_interest_state,
    sanitize_tensor,
    ppo_update as interest_graph_ppo_update,
)
from models.rl_agent import ppo_update as diffusion_ppo_update
from utils import MyLoader, generate_kg_batch, init_seed


def build_training_graphs(loader, device):
    num_nodes = loader.config['users'] + loader.config['entities']
    use_user_interest_branch = loader.config.get('use_user_interest_branch', True)
    src_cf = loader.train.loc[:, 'userid'].to_list() + loader.train.loc[:, 'itemid'].to_list()
    tgt_cf = loader.train.loc[:, 'itemid'].to_list() + loader.train.loc[:, 'userid'].to_list()

    src_k = loader.kg_org['head'].to_list() + loader.kg_org['tail'].to_list()
    tgt_k = loader.kg_org['tail'].to_list() + loader.kg_org['head'].to_list()

    if use_user_interest_branch:
        src_in = loader.kg_interest['uid'].to_list() + loader.kg_interest['interest'].to_list()
        tgt_in = loader.kg_interest['interest'].to_list() + loader.kg_interest['uid'].to_list()
    else:
        src_in = []
        tgt_in = []

    edge_index_ig = torch.LongTensor([src_in + src_cf, tgt_in + tgt_cf])
    edge_index_ig = coalesce(edge_index_ig)
    graph_ig = Data(edge_index=edge_index_ig.contiguous(), num_nodes=num_nodes).to(device)

    edge_index_kg = torch.LongTensor([src_k + src_cf, tgt_k + tgt_cf])
    edge_index_kg = coalesce(edge_index_kg)
    graph_kg = Data(edge_index=edge_index_kg.contiguous(), num_nodes=num_nodes).to(device)

    edge_index = torch.LongTensor([src_cf + src_k + src_in, tgt_cf + tgt_k + tgt_in])
    edge_index = coalesce(edge_index)
    graph = Data(edge_index=edge_index.contiguous(), num_nodes=num_nodes).to(device)

    edge_index_cf = torch.LongTensor([src_cf, tgt_cf])
    edge_index_cf = coalesce(edge_index_cf)
    graph_cf = Data(edge_index=edge_index_cf.contiguous(), num_nodes=num_nodes).to(device)

    print(f'Is ig no duplicate edge: {graph_ig.is_coalesced()}')
    print(f'Is kg no duplicate edge: {graph_kg.is_coalesced()}')
    print(f'Is cikg no duplicate edge: {graph.is_coalesced()}')
    print(f'Is cg no duplicate edge: {graph_cf.is_coalesced()}')
    return graph, graph_ig, graph_kg, graph_cf, edge_index_cf


def sync_model_graph(model, graph, graph_ig, edge_index_cf, config):
    edge_index = graph.edge_index
    if config.get('add_self_loops', False):
        edge_index, _ = add_self_loops(edge_index, num_nodes=graph.num_nodes)
    model.edge_index = edge_index
    if model.use_rl_hard_neg:
        model.set_graph_stats(edge_index_cf, config['users'], graph_ig.edge_index)


def init_interest_graph_rl(config):
    intent_triples_df = load_interest_triples(
        dataset=config['dataset'],
        max_his_num=config.get('igrl_max_his_num', 30),
        output_dir=config.get('igrl_output_dir', 'batch_output'),
        lower=config.get('igrl_interest_lower', 1),
        upper=config.get('igrl_interest_upper', 50),
        length_mode=config.get('igrl_length_mode', '_r'),
    )
    interest_texts = intent_triples_df['interest_text'].tolist()
    base_embeddings = encode_interest_texts(
        config.get('igrl_encoder_type', 'fasttext'),
        interest_texts,
    )
    base_embeddings = torch.tensor(base_embeddings, dtype=torch.float32, device=config['device'])
    base_embeddings = sanitize_tensor(base_embeddings)
    state_dim = base_embeddings.shape[-1]
    policy = InterestGraphPolicy(
        state_dim=state_dim,
        action_dim=base_embeddings.shape[-1],
        hidden_dim=config.get('igrl_hidden_dim', 256),
        init_log_std=config.get('igrl_init_log_std', -0.5),
    ).to(config['device'])
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.get('igrl_lr', 3e-4))
    memory = InterestGraphPPOMemory()
    return {
        'intent_triples_df': intent_triples_df,
        'initial_embeddings': base_embeddings.detach().clone(),
        'current_embeddings': base_embeddings,
        'policy': policy,
        'optimizer': optimizer,
        'memory': memory,
    }


def compute_interest_graph_reward(model, graph, graph_ig):
    model.eval()
    with torch.no_grad():
        full_repr = F.normalize(model.compute(edge_index=graph.edge_index, mess_drop=False), dim=1)
        ig_repr = F.normalize(model.compute(edge_index=graph_ig.edge_index, mess_drop=False), dim=1)
        full_users = full_repr[:model.users]
        ig_users = ig_repr[:model.users]

        mu_f = full_users.mean(dim=0)
        mu_v = ig_users.mean(dim=0)
        sigma_f = full_users.std(dim=0, unbiased=False)
        sigma_v = ig_users.std(dim=0, unbiased=False)

        distribution_gap = torch.abs(mu_f - mu_v).mean() + torch.abs(sigma_f - sigma_v).mean()
        reward = -distribution_gap
    return sanitize_tensor(reward.unsqueeze(0))


def build_best_tables(best_result, Ks):
    tables = []
    if best_result is None:
        return tables
    for i, k in enumerate(Ks):
        table = PrettyTable([f'recall@{k}', f'ndcg@{k}', f'precision@{k}', f'hit_ratio@{k}'])
        table.add_row([
            round(best_result['recall'][i], 4),
            round(best_result['ndcg'][i], 4),
            round(best_result['precision'][i], 4),
            round(best_result['hit_ratio'][i], 4),
        ])
        tables.append(table)
    return tables


def interest_graph_rl_state_dict(interest_graph_rl):
    if interest_graph_rl is None:
        return None
    state = {
        'initial_embeddings': interest_graph_rl['initial_embeddings'].detach().cpu(),
        'current_embeddings': interest_graph_rl['current_embeddings'].detach().cpu(),
        'policy': interest_graph_rl['policy'].state_dict(),
        'optimizer': interest_graph_rl['optimizer'].state_dict(),
    }
    return state


def load_interest_graph_rl_state(interest_graph_rl, state, device):
    if interest_graph_rl is None or state is None:
        return
    interest_graph_rl['current_embeddings'] = state['current_embeddings'].to(device)
    if state.get('initial_embeddings') is not None:
        interest_graph_rl['initial_embeddings'] = state['initial_embeddings'].to(device)
    interest_graph_rl['policy'].load_state_dict(state['policy'])
    interest_graph_rl['optimizer'].load_state_dict(state['optimizer'])


def save_checkpoint(
    path,
    model,
    optimizer,
    kg_optimizer,
    rl_optimizer_i,
    rl_optimizer_k,
    interest_graph_rl,
    config,
    epoch,
    global_epoch,
    best_score,
    best_result,
    best_epoch,
    patience,
    total_train_time,
    epoch_times,
    interest_graph_raw=None,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'epoch': epoch,
        'global_epoch': global_epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'kg_optimizer': kg_optimizer.state_dict() if kg_optimizer is not None else None,
        'rl_optimizer_i': rl_optimizer_i.state_dict() if rl_optimizer_i is not None else None,
        'rl_optimizer_k': rl_optimizer_k.state_dict() if rl_optimizer_k is not None else None,
        'interest_graph_rl': interest_graph_rl_state_dict(interest_graph_rl),
        'interest_graph_raw': (
            interest_graph_raw.loc[:, ['uid', 'interest']].to_numpy(dtype=np.int64)
            if interest_graph_raw is not None
            else None
        ),
        'best_score': float(best_score),
        'best_result': best_result,
        'best_epoch': int(best_epoch),
        'patience': int(patience),
        'total_train_time': float(total_train_time),
        'epoch_times': list(epoch_times),
        'config': config,
        'rng_state': {
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(),
        },
    }
    torch.save(payload, path)
    print(f'[CHECKPOINT] saved to {path}')


def load_checkpoint(
    path,
    model,
    optimizer,
    kg_optimizer,
    rl_optimizer_i,
    rl_optimizer_k,
    interest_graph_rl,
    device,
):
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if kg_optimizer is not None and checkpoint.get('kg_optimizer') is not None:
        kg_optimizer.load_state_dict(checkpoint['kg_optimizer'])
    if rl_optimizer_i is not None and checkpoint.get('rl_optimizer_i') is not None:
        rl_optimizer_i.load_state_dict(checkpoint['rl_optimizer_i'])
    if rl_optimizer_k is not None and checkpoint.get('rl_optimizer_k') is not None:
        rl_optimizer_k.load_state_dict(checkpoint['rl_optimizer_k'])
    load_interest_graph_rl_state(
        interest_graph_rl,
        checkpoint.get('interest_graph_rl'),
        device,
    )
    rng_state = checkpoint.get('rng_state')
    if rng_state is not None:
        torch.set_rng_state(rng_state['torch'].cpu())
        if torch.cuda.is_available() and rng_state.get('cuda') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in rng_state['cuda']])
        np.random.set_state(rng_state['numpy'])
    print(f"[CHECKPOINT] resumed from {path} at epoch {checkpoint.get('epoch', 0)}")
    return checkpoint


dataset = args.dataset
if args.config_path:
    with open(args.config_path, 'r', encoding='utf-8') as config_file:
        config = json.load(config_file)
else:
    with open(f'./config/{dataset}.json', 'r', encoding='utf-8') as config_file:
        config = json.load(config_file)
config['dataset'] = dataset
config['device'] = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'
if args.diffusion_hard_neg_weight is not None:
    config['diffusion_hard_neg_weight'] = args.diffusion_hard_neg_weight
if args.igrl_num_clusters is not None:
    config['igrl_num_clusters'] = args.igrl_num_clusters
config['use_user_interest_branch'] = config.get('use_user_interest_branch', True)
config['use_interest_graph_rl'] = config.get('use_interest_graph_rl', True)
if not config['use_user_interest_branch'] and config['use_interest_graph_rl']:
    config['use_interest_graph_rl'] = False
    print('[ABLATION] use_user_interest_branch=false, so use_interest_graph_rl is disabled.')
config['igrl_inner_epochs'] = max(int(config.get('igrl_inner_epochs', 1)), 1)
seed = args.seed
Ks = config['Ks']
init_seed(seed, True)
print('-' * 100)
for k, v in config.items():
    print(f'{k}: {v}')
print('-' * 100)

loader = MyLoader(config)
graph, graph_ig, graph_kg, graph_cf, edge_index_cf = build_training_graphs(loader, config['device'])

model = SEDIRec(config, graph.edge_index)
model = model.to(config['device'])
optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
kg_optimizer = None
if config['use_kge']:
    kg_optimizer = torch.optim.Adam(model.parameters(), lr=config['lr_kg'])

print(f'use_rl_hard_neg: {model.use_rl_hard_neg}')
rl_warmup_epochs = max(int(config.get('rl_warmup_epochs', 0)), 0)
if model.use_rl_hard_neg:
    print(f'rl_warmup_epochs: {rl_warmup_epochs}')
if model.use_rl_hard_neg:
    model.set_graph_stats(edge_index_cf, config['users'], graph_ig.edge_index)
    rl_optimizer_i = torch.optim.Adam(
        list(model.state_encoder_i.parameters()) + list(model.rl_policy_i.parameters()),
        lr=config.get('rl_lr', 3e-4),
    )
    rl_optimizer_k = torch.optim.Adam(
        list(model.state_encoder_k.parameters()) + list(model.rl_policy_k.parameters()),
        lr=config.get('rl_lr', 3e-4),
    )
else:
    rl_optimizer_i = None
    rl_optimizer_k = None

interest_graph_rl = None
if config['use_interest_graph_rl']:
    try:
        interest_graph_rl = init_interest_graph_rl(config)
        print(
            '[IGRL] initialized with '
            f"{len(interest_graph_rl['intent_triples_df'])} intent instances and "
            f"{interest_graph_rl['current_embeddings'].shape[-1]}-dim embeddings."
        )
    except Exception as exc:
        config['use_interest_graph_rl'] = False
        print(f'[IGRL] disabled because initialization failed: {exc}')

train_loader, _ = loader.get_cf_loader(bs=config['batch_size'])

best_score = 0
patience = config['patience']
best_performance = []
best_result = None
best_epoch = 0
total_train_time = 0.0
epoch_times = []
total_pure_train_time = 0.0
pure_epoch_times = []
total_eval_time = 0.0
total_checkpoint_time = 0.0
global_epoch = 0

checkpoint_enabled = not args.disable_checkpoint
checkpoint_interval = max(int(args.checkpoint_interval), 0)
checkpoint_dir = args.checkpoint_dir
latest_checkpoint_path = os.path.join(checkpoint_dir, f'{dataset}_latest.pt')
best_checkpoint_path = os.path.join(checkpoint_dir, f'{dataset}_best.pt')

if args.resume_checkpoint:
    checkpoint = load_checkpoint(
        args.resume_checkpoint,
        model,
        optimizer,
        kg_optimizer,
        rl_optimizer_i,
        rl_optimizer_k,
        interest_graph_rl,
        config['device'],
    )
    global_epoch = int(checkpoint.get('global_epoch', checkpoint.get('epoch', 0)))
    best_score = float(checkpoint.get('best_score', 0.0))
    best_result = checkpoint.get('best_result')
    best_epoch = int(checkpoint.get('best_epoch', 0))
    patience = int(checkpoint.get('patience', patience))
    total_train_time = float(checkpoint.get('total_train_time', 0.0))
    epoch_times = list(checkpoint.get('epoch_times', []))
    best_performance = build_best_tables(best_result, Ks)
    if config['use_interest_graph_rl'] and interest_graph_rl is not None:
        try:
            kg_interest_raw = build_interest_graph_from_embeddings(
                interest_graph_rl['intent_triples_df'],
                interest_graph_rl['current_embeddings'].detach().cpu().numpy(),
                loader.interest_id_base,
                loader.interest_slots,
                classify_method=config.get('igrl_classify_method', 'kmeans'),
                num_clusters=config.get('igrl_num_clusters', loader.interest_slots),
                min_cluster_size=config.get('igrl_min_cluster_size', 5),
                min_samples=config.get('igrl_min_samples', 2),
            )
            loader.update_interest_graph(kg_interest_raw)
            graph, graph_ig, graph_kg, graph_cf, edge_index_cf = build_training_graphs(loader, config['device'])
            sync_model_graph(model, graph, graph_ig, edge_index_cf, config)
        except Exception as exc:
            print(f'[CHECKPOINT] could not rebuild resumed interest graph: {exc}')
    print(f'[CHECKPOINT] continuing from epoch {global_epoch + 1}')

outer_rounds = (
    math.ceil(config['num_epoch'] / config['igrl_inner_epochs'])
    if config['use_interest_graph_rl']
    else config['num_epoch']
)

start_outer_round = (
    global_epoch // config['igrl_inner_epochs']
    if config['use_interest_graph_rl']
    else global_epoch
)

for outer_round in range(start_outer_round, outer_rounds):
    outer_round_start = time.time()
    graph_rebuild_time = 0.0
    main_train_time = 0.0
    pure_train_time = 0.0
    eval_time = 0.0
    checkpoint_time = 0.0
    igrl_update_time = 0.0

    if config['use_interest_graph_rl']:
        rebuild_start = time.time()
        policy = interest_graph_rl['policy']
        state = build_interest_state(interest_graph_rl['current_embeddings']).unsqueeze(0)
        state = sanitize_tensor(state)
        action, log_prob, value, _entropy = policy.act(state)
        reward_override = None

        try:
            next_embeddings = apply_action_to_embeddings(
                interest_graph_rl['current_embeddings'],
                action.squeeze(0),
                action_scale=config.get('igrl_action_scale', 0.25),
            )
            kg_interest_raw = build_interest_graph_from_embeddings(
                interest_graph_rl['intent_triples_df'],
                next_embeddings.detach().cpu().numpy(),
                loader.interest_id_base,
                loader.interest_slots,
                classify_method=config.get('igrl_classify_method', 'kmeans'),
                num_clusters=config.get('igrl_num_clusters', loader.interest_slots),
                min_cluster_size=config.get('igrl_min_cluster_size', 5),
                min_samples=config.get('igrl_min_samples', 2),
            )
            loader.update_interest_graph(kg_interest_raw)
            interest_graph_rl['current_embeddings'] = next_embeddings.detach()
            print(f'[IGRL] outer_round={outer_round + 1} rebuilt graph with {len(kg_interest_raw)} edges.')
        except Exception as exc:
            reward_override = torch.tensor([-1.0], device=config['device'])
            print(f'[IGRL] outer_round={outer_round + 1} rebuild failed: {exc}')

        graph, graph_ig, graph_kg, graph_cf, edge_index_cf = build_training_graphs(loader, config['device'])
        sync_model_graph(model, graph, graph_ig, edge_index_cf, config)
        graph_rebuild_time = time.time() - rebuild_start

    inner_epochs = config['igrl_inner_epochs'] if config['use_interest_graph_rl'] else 1
    for _ in range(inner_epochs):
        if global_epoch >= config['num_epoch']:
            break

        epoch = global_epoch
        loss_list = []
        print(f'epoch {epoch + 1} start!')
        model.train()
        diffusion_rl_active = (
            model.use_rl_hard_neg and epoch >= rl_warmup_epochs
        )
        if model.use_rl_hard_neg:
            model.diffusion_rl_active = diffusion_rl_active
            model.rl_policy_i._debug_epoch = epoch
            model.rl_policy_k._debug_epoch = epoch

        start = time.time()
        pure_start = time.time()
        eval_epoch_time = 0.0
        checkpoint_epoch_time = 0.0
        rl_store_interval = max(int(config.get('rl_store_interval', 1)), 1)
        for batch_idx, data in enumerate(train_loader):
            if model.use_rl_hard_neg:
                model.diffusion_rl_active = diffusion_rl_active
                model.rl_store_memory = (
                    diffusion_rl_active and batch_idx % rl_store_interval == 0
                )
            user, pos, neg = data
            user = user.to(config['device'])
            pos = pos.to(config['device'])
            neg = neg.to(config['device'])
            optimizer.zero_grad()

            loss_rec = model(
                user.squeeze(),
                pos.squeeze(),
                neg.squeeze(),
                graph_ig,
                graph_kg,
                graph_cf,
            )
            loss = loss_rec
            loss.backward()
            optimizer.step()

            loss_list.append(loss.detach().cpu().numpy())

        if model.use_rl_hard_neg:
            model.rl_store_memory = diffusion_rl_active

        sum_loss = np.sum(loss_list) / len(loss_list)

        if (
            model.use_rl_hard_neg
            and diffusion_rl_active
            and len(model.ppo_memory_i.rewards) > 0
        ):
            diffusion_ppo_update(
                model.rl_policy_i,
                model.ppo_memory_i,
                rl_optimizer_i,
                state_encoder=model.state_encoder_i,
                clip_eps=config.get('ppo_clip', 0.2),
                ppo_epochs=config.get('ppo_epochs', 4),
                gamma=config.get('gamma', 0.99),
                gae_lambda=config.get('gae_lambda', 0.95),
            )
        if (
            model.use_rl_hard_neg
            and diffusion_rl_active
            and len(model.ppo_memory_k.rewards) > 0
        ):
            diffusion_ppo_update(
                model.rl_policy_k,
                model.ppo_memory_k,
                rl_optimizer_k,
                state_encoder=model.state_encoder_k,
                clip_eps=config.get('ppo_clip', 0.2),
                ppo_epochs=config.get('ppo_epochs', 4),
                gamma=config.get('gamma', 0.99),
                gae_lambda=config.get('gae_lambda', 0.95),
            )

        if config['use_kge']:
            kg_total_loss = 0.0
            n_kg_batch = max(config['n_triplets'] // 4096, 1)
            for _ in range(1, n_kg_batch + 1):
                kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail = generate_kg_batch(
                    loader.kg_dict,
                    4096,
                    config['entities'] - config['interests'],
                    0,
                )
                kg_batch_head = kg_batch_head.to(config['device'])
                kg_batch_relation = kg_batch_relation.to(config['device'])
                kg_batch_pos_tail = kg_batch_pos_tail.to(config['device'])
                kg_batch_neg_tail = kg_batch_neg_tail.to(config['device'])

                kg_batch_loss = model.get_kg_loss(
                    kg_batch_head,
                    kg_batch_pos_tail,
                    kg_batch_neg_tail,
                    kg_batch_relation,
                )
                kg_optimizer.zero_grad()
                kg_batch_loss.backward()
                kg_optimizer.step()
                kg_total_loss += kg_batch_loss.item()
        pure_epoch_time = time.time() - pure_start

        if (epoch + 1) % config['eval_interval'] == 0:
            eval_start = time.time()
            result = eval_model(model, loader, 'test')
            eval_epoch_time = time.time() - eval_start
            eval_time += eval_epoch_time
            score = result['recall'][1] + result['ndcg'][1]
            if score > best_score:
                best_performance = []
                best_score = score
                best_epoch = epoch + 1
                best_result = {
                    'recall': [float(result['recall'][i]) for i in range(len(Ks))],
                    'ndcg': [float(result['ndcg'][i]) for i in range(len(Ks))],
                    'precision': [float(result['precision'][i]) for i in range(len(Ks))],
                    'hit_ratio': [float(result['hit_ratio'][i]) for i in range(len(Ks))],
                }
                patience = config['patience']
                for i, k in enumerate(Ks):
                    table = PrettyTable([f'recall@{k}', f'ndcg@{k}', f'precision@{k}', f'hit_ratio@{k}'])
                    table.add_row([
                        round(result['recall'][i], 4),
                        round(result['ndcg'][i], 4),
                        round(result['precision'][i], 4),
                        round(result['hit_ratio'][i], 4),
                    ])
                    print(table)
                    best_performance.append(table)
                if checkpoint_enabled:
                    checkpoint_start = time.time()
                    save_checkpoint(
                        best_checkpoint_path,
                        model,
                        optimizer,
                        kg_optimizer,
                        rl_optimizer_i,
                        rl_optimizer_k,
                        interest_graph_rl,
                        config,
                        epoch + 1,
                        global_epoch + 1,
                        best_score,
                        best_result,
                        best_epoch,
                        patience,
                        total_train_time,
                        epoch_times,
                        loader.kg_interest_raw if config.get('use_interest_graph_rl') else None,
                    )
                    checkpoint_epoch_time += time.time() - checkpoint_start
                    checkpoint_time += checkpoint_epoch_time
            else:
                patience -= 1
                print(f'patience: {patience}')

        if config['use_kge']:
            print(f'kg loss:{round(kg_total_loss / (n_kg_batch + 1), 4)}')
        print('epoch loss: ', round(sum_loss, 4))

        end = time.time()
        epoch_time = end - start
        main_train_time += epoch_time
        pure_train_time += pure_epoch_time
        epoch_times.append(epoch_time)
        pure_epoch_times.append(pure_epoch_time)
        total_train_time += epoch_time
        total_pure_train_time += pure_epoch_time
        total_eval_time += eval_epoch_time
        total_checkpoint_time += checkpoint_epoch_time
        print(f'main_train_time {round(epoch_time)}s')
        print(f'pure_train_time {pure_epoch_time:.4f}s eval_time {eval_epoch_time:.4f}s')
        print('-' * 90)

        global_epoch += 1
        if (
            checkpoint_enabled
            and checkpoint_interval > 0
            and global_epoch % checkpoint_interval == 0
        ):
            checkpoint_start = time.time()
            save_checkpoint(
                latest_checkpoint_path,
                model,
                optimizer,
                kg_optimizer,
                rl_optimizer_i,
                rl_optimizer_k,
                interest_graph_rl,
                config,
                epoch + 1,
                global_epoch,
                best_score,
                best_result,
                best_epoch,
                patience,
                total_train_time,
                epoch_times,
                loader.kg_interest_raw if config.get('use_interest_graph_rl') else None,
            )
            checkpoint_duration = time.time() - checkpoint_start
            checkpoint_time += checkpoint_duration
            total_checkpoint_time += checkpoint_duration
        if patience <= 0:
            break

    if config['use_interest_graph_rl']:
        igrl_update_start = time.time()
        reward = reward_override if reward_override is not None else compute_interest_graph_reward(model, graph, graph_ig)
        interest_graph_rl['memory'].store(
            sanitize_tensor(state.detach()),
            sanitize_tensor(action.detach()),
            sanitize_tensor(log_prob.detach()),
            sanitize_tensor(value.detach()),
            sanitize_tensor(reward.detach()),
            torch.ones_like(reward),
        )
        interest_graph_ppo_update(
            interest_graph_rl['policy'],
            interest_graph_rl['memory'],
            interest_graph_rl['optimizer'],
            clip_eps=config.get('igrl_ppo_clip', 0.2),
            ppo_epochs=config.get('igrl_ppo_epochs', 4),
            gamma=config.get('igrl_gamma', 0.99),
            gae_lambda=config.get('igrl_gae_lambda', 0.95),
        )
        igrl_update_time = time.time() - igrl_update_start
        print(f'[IGRL] outer_round={outer_round + 1} reward={reward.item():.6f}')

    outer_round_total_time = time.time() - outer_round_start
    print(
        '[TIME] '
        f'outer_round_total_time={outer_round_total_time:.2f}s '
        f'graph_rebuild_time={graph_rebuild_time:.2f}s '
        f'main_train_time={main_train_time:.2f}s '
        f'pure_train_time={pure_train_time:.2f}s '
        f'eval_time={eval_time:.2f}s '
        f'checkpoint_time={checkpoint_time:.2f}s '
        f'igrl_update_time={igrl_update_time:.2f}s'
    )

    if patience <= 0 or global_epoch >= config['num_epoch']:
        break

print('Best testset performance:')
for table in best_performance:
    print(table)

if args.metrics_out and best_result is not None:
    def _metric_dict(values):
        return {str(k): round(values[i], 6) for i, k in enumerate(Ks)}

    metrics_payload = {
        'dataset': dataset,
        'score': round(float(best_score), 6),
        'recall': _metric_dict(best_result['recall']),
        'ndcg': _metric_dict(best_result['ndcg']),
        'precision': _metric_dict(best_result['precision']),
        'hit_ratio': _metric_dict(best_result['hit_ratio']),
        'best_epoch': best_epoch,
        'train_time_sec': round(total_train_time, 3),
        'pure_train_time_sec': round(total_pure_train_time, 3),
        'eval_time_sec': round(total_eval_time, 3),
        'checkpoint_time_sec': round(total_checkpoint_time, 3),
        'seed': seed,
    }
    with open(args.metrics_out, 'w', encoding='utf-8') as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2, ensure_ascii=False)
    print(f'[METRICS] saved to {args.metrics_out}')

if epoch_times:
    avg_epoch_time = total_train_time / len(epoch_times)
    hours = int(total_train_time // 3600)
    minutes = int((total_train_time % 3600) // 60)
    seconds = int(total_train_time % 60)
    milliseconds = int((total_train_time - int(total_train_time)) * 1000)

    print('-' * 90)
    print(f'Total training time: {hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}')
    print(f'Average time per round: {avg_epoch_time:.4f} seconds')
