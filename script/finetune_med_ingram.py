import argparse
import copy
import math
import os
import pprint
import sys
from itertools import islice

import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils import data as torch_data
from torch_geometric.data import Data

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from script.run import line, separator, test
from ultra import tasks, util
from ultra.models import Ultra


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inductive-safe finetuning for MedIngram without evaluating inf_test."
    )
    parser.add_argument("-c", "--config", default="config/inductive/inference.yaml")
    parser.add_argument("--root", default=os.getcwd(), help="Project/data root containing ingram/med/100.")
    parser.add_argument("--dataset", default="MedIngram")
    parser.add_argument("--version", default="100")
    parser.add_argument("--gpus", default="[0]", help="GPU list in config syntax, e.g. [6].")
    parser.add_argument("--ckpt", default="ckpts/ultra_3g.pth", help="Initial ULTRA checkpoint.")
    parser.add_argument("--epochs", default=3, type=int, help="Small finetuning epochs.")
    parser.add_argument(
        "--bpe",
        default="null",
        help="Batches per epoch. Use 'null' for a full pass over train triples.",
    )
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument(
        "--num_negative",
        default=64,
        type=int,
        help="Training negatives per positive. Smaller values reduce memory and time.",
    )
    parser.add_argument(
        "--train_scope",
        default="entity_mlp",
        choices=["entity_mlp", "all"],
        help="Use entity_mlp for low-memory adapter-style finetuning; use all for full backprop.",
    )
    parser.add_argument(
        "--valid_limit",
        default=1000,
        type=int,
        help="Use the first N inf_valid triples for checkpoint selection. Use 0 for full inf_valid.",
    )
    parser.add_argument("--seed", default=1024, type=int)
    parser.add_argument(
        "--save_ckpt",
        default="ckpts/med_ingram100_finetuned.pth",
        help="Path to save the best-valid model after finetuning.",
    )
    return parser.parse_args()


def set_train_scope(model, scope):
    if scope == "all":
        for param in model.parameters():
            param.requires_grad = True
    elif scope == "entity_mlp":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.entity_model.mlp.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown train scope: {scope}")


def train_and_validate_limited(
    cfg,
    model,
    train_data,
    valid_data,
    device,
    logger,
    filtered_data=None,
    batch_per_epoch=None,
):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    train_triplets = torch.cat([train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
    train_loader = torch_data.DataLoader(train_triplets, cfg.train.batch_size, sampler=sampler)
    batch_per_epoch = batch_per_epoch or len(train_loader)

    optimizer_cfg = dict(cfg.optimizer)
    cls = optimizer_cfg.pop("class")
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters. Check --train_scope.")
    optimizer = getattr(optim, cls)(trainable_params, **optimizer_cfg)
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in trainable_params)
    logger.warning(line)
    logger.warning("Number of parameters: %d", num_params)
    logger.warning("Trainable parameters: %d", num_trainable)

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
    else:
        parallel_model = model

    step = math.ceil(cfg.train.num_epoch / 10)
    best_result = float("-inf")
    best_epoch = -1

    batch_id = 0
    for i in range(0, cfg.train.num_epoch, step):
        parallel_model.train()
        for epoch in range(i, min(cfg.train.num_epoch, i + step)):
            if rank == 0:
                logger.warning(separator)
                logger.warning("Epoch %d begin", epoch)

            losses = []
            sampler.set_epoch(epoch)
            for batch in islice(train_loader, int(batch_per_epoch)):
                batch = tasks.negative_sampling(
                    train_data,
                    batch,
                    cfg.task.num_negative,
                    strict=cfg.task.strict_negative,
                )
                pred = parallel_model(train_data, batch)
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                neg_weight = torch.ones_like(pred)
                if cfg.task.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(
                            pred[:, 1:] / cfg.task.adversarial_temperature,
                            dim=-1,
                        )
                else:
                    neg_weight[:, 1:] = 1 / cfg.task.num_negative
                loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                loss = loss.mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if rank == 0 and batch_id % cfg.train.log_interval == 0:
                    logger.warning(separator)
                    logger.warning("binary cross entropy: %g", loss)
                losses.append(loss.item())
                batch_id += 1

            if rank == 0:
                avg_loss = sum(losses) / len(losses)
                logger.warning(separator)
                logger.warning("Epoch %d end", epoch)
                logger.warning(line)
                logger.warning("average binary cross entropy: %g", avg_loss)

        epoch = min(cfg.train.num_epoch, i + step)
        if rank == 0:
            logger.warning("Save checkpoint to model_epoch_%d.pth", epoch)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            torch.save(state, "model_epoch_%d.pth" % epoch)
        util.synchronize()

        if rank == 0:
            logger.warning(separator)
            logger.warning("Evaluate on valid")
        result = test(cfg, model, valid_data, filtered_data=filtered_data, device=device, logger=logger)
        if result > best_result:
            best_result = result
            best_epoch = epoch

    if rank == 0:
        logger.warning("Load checkpoint from model_epoch_%d.pth", best_epoch)
    state = torch.load("model_epoch_%d.pth" % best_epoch, map_location=device)
    model.load_state_dict(state["model"])
    util.synchronize()


def resolve_path(path, root):
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    return os.path.join(root, path)


def main():
    args = parse_args()
    launch_dir = os.getcwd()
    root = os.path.abspath(os.path.expanduser(args.root))
    config_path = resolve_path(args.config, launch_dir)
    ckpt_path = resolve_path(args.ckpt, root)
    save_ckpt = resolve_path(args.save_ckpt, root)

    context = {
        "dataset": args.dataset,
        "version": args.version,
        "root": root,
        "gpus": args.gpus,
        "ckpt": ckpt_path,
        "epochs": args.epochs,
        "bpe": args.bpe,
    }
    cfg = util.load_config(config_path, context=context)
    cfg.train.batch_size = args.batch_size
    cfg.task.num_negative = args.num_negative

    working_dir = util.create_working_directory(cfg)
    torch.manual_seed(args.seed + util.get_rank())

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d", args.seed)
        logger.warning("Config file: %s", config_path)
        logger.warning("Initial checkpoint: %s", ckpt_path)
        logger.warning("Best-valid checkpoint will be saved to: %s", save_ckpt)
        logger.warning(pprint.pformat(cfg))

    dataset = util.build_dataset(cfg)
    device = util.get_device(cfg)
    train_data, valid_data, _test_data = dataset[0], dataset[1], dataset[2]
    train_data = train_data.to(device)
    valid_data = valid_data.to(device)
    valid_eval_data = valid_data
    if args.valid_limit and args.valid_limit > 0:
        valid_eval_data = copy.copy(valid_data)
        valid_eval_data.target_edge_index = valid_data.target_edge_index[:, : args.valid_limit]
        valid_eval_data.target_edge_type = valid_data.target_edge_type[: args.valid_limit]
        if util.get_rank() == 0:
            logger.warning("Checkpoint selection uses first %d inf_valid triples.", args.valid_limit)

    # For checkpoint selection, do not touch inf_test. This filter contains only
    # the inference graph plus inf_valid target edges.
    val_filtered_data = Data(
        edge_index=torch.cat([valid_data.edge_index, valid_data.target_edge_index], dim=1),
        edge_type=torch.cat([valid_data.edge_type, valid_data.target_edge_type]),
        num_nodes=valid_data.num_nodes,
    ).to(device)

    model = Ultra(
        rel_model_cfg=cfg.model.relation_model,
        entity_model_cfg=cfg.model.entity_model,
    )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"])
    set_train_scope(model, args.train_scope)
    if util.get_rank() == 0:
        logger.warning("Train scope: %s", args.train_scope)
        logger.warning("Training negatives per positive: %d", cfg.task.num_negative)
    model = model.to(device)

    train_and_validate_limited(
        cfg,
        model,
        train_data,
        valid_eval_data,
        filtered_data=val_filtered_data,
        device=device,
        logger=logger,
        batch_per_epoch=cfg.train.batch_per_epoch,
    )

    if util.get_rank() == 0:
        os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)
        torch.save({"model": model.state_dict()}, save_ckpt)
        logger.warning(separator)
        logger.warning("Saved best-valid finetuned checkpoint to %s", save_ckpt)
        logger.warning("Working directory: %s", working_dir)


if __name__ == "__main__":
    main()
