"""Train DualResNet18 (age + antler heads, one shared backbone) with the combined loss.

Input:  a config from models/dual_resnet18/configs/ and the train/val splits (DualDeerDataset)
Output: <run_dir>/<run_name>_best.pt   best epoch by mean val macro-F1 across the two heads
        <run_dir>/<run_name>_log.csv   one row per epoch: losses, per-head F1, learning rates, time

Schedule (handoff Step 5): AdamW with two learning rates (lr_backbone for the pretrained ResNet18,
lr_heads for the month MLP and both heads), cosine decay, backbone frozen for the first
`freeze_epochs` (heads warm up on stable features first), early stop after `early_stop_patience`
epochs without improvement.

Usage (from the repo root):
    uv run python -m models.dual_resnet18.train                        # configs/default.toml
    uv run python -m models.dual_resnet18.train --config no_month.toml
    uv run python -m models.dual_resnet18.train --subset 20 --epochs 30   # sanity check: train loss -> ~0
"""

import argparse  # CLI flags
import csv  # per-epoch log
import random  # seeding
import time  # epoch timing

import numpy as np  # seeding
import torch  # tensors, optimizer, checkpoint
from sklearn.metrics import f1_score  # per-head F1
from torch.utils.data import DataLoader, Subset  # batching, sanity-check subset
from tqdm import tqdm  # progress bar

from models.dual_resnet18.dataset import (  # data + run paths
    DualDeerDataset,
    checkpoint_path,
    load_config,
)
from models.dual_resnet18.inference import (
    pick_device,  # same device choice as inference
)
from models.dual_resnet18.losses import (  # combined loss
    dual_loss,
    inverse_frequency_weights,
)
from models.dual_resnet18.model import DualResNet18  # the model

LOG_COLUMNS = [
    'epoch', 'frozen', 'lr_backbone', 'lr_heads',
    'train_loss', 'train_loss_age', 'train_loss_antler',
    'val_loss', 'val_loss_age', 'val_loss_antler',
    'val_age_f1_young', 'val_age_macro_f1', 'val_antler_f1_antlered', 'val_antler_macro_f1',
    'val_mean_macro_f1', 'epoch_seconds',
]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so runs are repeatable (up to GPU nondeterminism).

    Args:
        seed: Seed from the config's [data] table.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: DualResNet18, train_cfg: dict) -> torch.optim.Optimizer:
    """AdamW with two parameter groups: a small lr for the pretrained backbone, a larger one for the rest.

    The backbone already has useful ImageNet features, so it only needs gentle nudging; the month MLP and
    heads start from random weights and need to move faster.

    Args:
        model: The model.
        train_cfg: The config's [train] table.

    Returns:
        Optimizer whose param_groups[0] is the backbone and param_groups[1] the month MLP + heads.
    """
    backbone = [p for n, p in model.named_parameters() if n.startswith('backbone.')]
    rest = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    return torch.optim.AdamW(
        [{'params': backbone, 'lr': train_cfg['lr_backbone']}, {'params': rest, 'lr': train_cfg['lr_heads']}],
        weight_decay=train_cfg['weight_decay'],
    )


def train_one_epoch(
    model: DualResNet18,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_kwargs: dict,
    device: torch.device,
    frozen: bool,
) -> dict[str, float]:
    """One pass over the training data with a single backward pass per batch for both heads.

    Args:
        model: The model.
        loader: Training DataLoader.
        optimizer: Optimizer from build_optimizer.
        loss_kwargs: lam, age_weight, antler_weight for dual_loss.
        device: Where the model lives.
        frozen: Whether the backbone is frozen this epoch.

    Returns:
        Mean total, age, and antler loss over the epoch.
    """
    model.train()
    if frozen:
        # Frozen weights still let BatchNorm update its running mean/var in train mode; eval() stops that
        model.backbone.eval()
    sums = {'loss': 0.0, 'loss_age': 0.0, 'loss_antler': 0.0}
    n = 0
    for batch in tqdm(loader, desc='train', leave=False):
        image, month = batch['image'].to(device), batch['month'].to(device)
        age_y, antler_y = batch['age_label'].to(device), batch['antler_label'].to(device)

        optimizer.zero_grad()
        age_logits, antler_logits = model(image, month)
        loss, loss_age, loss_antler = dual_loss(
            age_logits=age_logits, antler_logits=antler_logits, age_y=age_y, antler_y=antler_y, **loss_kwargs
        )
        loss.backward()
        optimizer.step()

        b = image.size(0)
        sums['loss'] += loss.item() * b
        sums['loss_age'] += loss_age.item() * b
        sums['loss_antler'] += loss_antler.item() * b
        n += b
    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def evaluate(model: DualResNet18, loader: DataLoader, loss_kwargs: dict, device: torch.device) -> dict[str, float]:
    """Val losses and per-head F1 (on the rare class, which the challenge scores, and macro).

    Args:
        model: The model.
        loader: Validation DataLoader.
        loss_kwargs: lam, age_weight, antler_weight for dual_loss.
        device: Where the model lives.

    Returns:
        Mean losses, F1 per head, and the mean macro-F1 used for model selection.
    """
    model.eval()
    sums = {'loss': 0.0, 'loss_age': 0.0, 'loss_antler': 0.0}
    age_true, age_pred, ant_true, ant_pred = [], [], [], []
    for batch in loader:
        image, month = batch['image'].to(device), batch['month'].to(device)
        age_y, antler_y = batch['age_label'].to(device), batch['antler_label'].to(device)
        age_logits, antler_logits = model(image, month)
        loss, loss_age, loss_antler = dual_loss(
            age_logits=age_logits, antler_logits=antler_logits, age_y=age_y, antler_y=antler_y, **loss_kwargs
        )
        b = image.size(0)
        sums['loss'] += loss.item() * b
        sums['loss_age'] += loss_age.item() * b
        sums['loss_antler'] += loss_antler.item() * b
        age_true += age_y.tolist()
        age_pred += age_logits.argmax(dim=1).tolist()
        ant_true += antler_y.tolist()
        ant_pred += antler_logits.argmax(dim=1).tolist()

    n = len(age_true)
    out = {k: v / n for k, v in sums.items()}
    out['age_f1_young'] = f1_score(y_true=age_true, y_pred=age_pred, zero_division=0)
    out['age_macro_f1'] = f1_score(y_true=age_true, y_pred=age_pred, average='macro', zero_division=0)
    out['antler_f1_antlered'] = f1_score(y_true=ant_true, y_pred=ant_pred, zero_division=0)
    out['antler_macro_f1'] = f1_score(y_true=ant_true, y_pred=ant_pred, average='macro', zero_division=0)
    out['mean_macro_f1'] = (out['age_macro_f1'] + out['antler_macro_f1']) / 2
    return out


def main() -> None:
    """Parse flags, train, log every epoch, and keep the best checkpoint."""
    parser = argparse.ArgumentParser(description='Train DualResNet18.')
    parser.add_argument('--config', default='default.toml', help="Config file in models/dual_resnet18/configs/")
    parser.add_argument('--subset', type=int, default=None, help="Train on only the first N train images (sanity check)")
    parser.add_argument('--epochs', type=int, default=None, help="Override [train] epochs")
    args = parser.parse_args()

    config = load_config(name=args.config)
    train_cfg = config['train']
    epochs = args.epochs or train_cfg['epochs']
    seed_everything(seed=config['data']['seed'])
    device = pick_device()
    print('device:', device, '| run:', config['run_name'])

    train_ds = DualDeerDataset(split='train', config=config)
    val_ds = DualDeerDataset(split='val', config=config)
    counts = train_ds.class_counts()
    print('train counts:', counts, '| val size:', len(val_ds))
    train_data = Subset(train_ds, indices=range(args.subset)) if args.subset else train_ds
    loader_kwargs = {
        'batch_size': train_cfg['batch_size'],
        'num_workers': train_cfg['num_workers'],
        'pin_memory': device.type == 'cuda',
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    loss_kwargs: dict = {'lam': train_cfg['lam'], 'age_weight': None, 'antler_weight': None}
    if train_cfg['class_weights']:
        loss_kwargs['age_weight'] = inverse_frequency_weights(counts=counts['age']).to(device)
        loss_kwargs['antler_weight'] = inverse_frequency_weights(counts=counts['antler']).to(device)
        print('class weights: age', loss_kwargs['age_weight'].tolist(), '| antler', loss_kwargs['antler_weight'].tolist())

    model = DualResNet18(**config['model']).to(device)
    optimizer = build_optimizer(model=model, train_cfg=train_cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    can_freeze = hasattr(model, 'freeze_backbone') and train_cfg['freeze_epochs'] > 0

    config['run_dir'].mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(config=config)
    log_path = config['run_dir'] / f"{config['run_name']}_log.csv"
    best, best_epoch, stale = -1.0, 0, 0
    start = time.time()
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            frozen = can_freeze and epoch <= train_cfg['freeze_epochs']
            if frozen:
                model.freeze_backbone()
            elif can_freeze:
                model.unfreeze_backbone()
            epoch_start = time.time()
            lrs = [g['lr'] for g in optimizer.param_groups]
            tr = train_one_epoch(
                model=model, loader=train_loader, optimizer=optimizer, loss_kwargs=loss_kwargs, device=device,
                frozen=frozen,
            )
            va = evaluate(model=model, loader=val_loader, loss_kwargs=loss_kwargs, device=device)
            scheduler.step()
            secs = time.time() - epoch_start

            writer.writerow({
                'epoch': epoch, 'frozen': frozen, 'lr_backbone': lrs[0], 'lr_heads': lrs[1],
                'train_loss': tr['loss'], 'train_loss_age': tr['loss_age'], 'train_loss_antler': tr['loss_antler'],
                'val_loss': va['loss'], 'val_loss_age': va['loss_age'], 'val_loss_antler': va['loss_antler'],
                'val_age_f1_young': va['age_f1_young'], 'val_age_macro_f1': va['age_macro_f1'],
                'val_antler_f1_antlered': va['antler_f1_antlered'], 'val_antler_macro_f1': va['antler_macro_f1'],
                'val_mean_macro_f1': va['mean_macro_f1'], 'epoch_seconds': round(secs, 1),
            })
            f.flush()
            print(
                f"epoch {epoch}/{epochs}{' (frozen)' if frozen else ''} | "
                f"train {tr['loss']:.3f} (age {tr['loss_age']:.3f}, ant {tr['loss_antler']:.3f}) | "
                f"val {va['loss']:.3f} | F1 young {va['age_f1_young']:.3f}, antlered {va['antler_f1_antlered']:.3f}, "
                f"mean macro {va['mean_macro_f1']:.3f} | {secs:.0f}s, {(time.time() - start) / 60:.1f} min"
            )

            if va['mean_macro_f1'] > best:
                best, best_epoch, stale = va['mean_macro_f1'], epoch, 0
                torch.save(model.state_dict(), ckpt)
            else:
                stale += 1
                if stale >= train_cfg['early_stop_patience']:
                    print(f"early stop: no improvement for {stale} epochs")
                    break

    print(f"best val mean macro-F1 {best:.3f} at epoch {best_epoch} -> {ckpt}")
    print(f"log -> {log_path}")


if __name__ == '__main__':
    main()
