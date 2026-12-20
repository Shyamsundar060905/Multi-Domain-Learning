"""Train ONE Mobile-CDNet on several change-detection datasets at once, with
optional per-dataset parts (models/model_md.py).  Run from the repository root
on the DGX (MobileCDNet env), e.g.

    CUDA_VISIBLE_DEVICES=3 python tools/train_md.py --datasets LEVIR WHU SYSU \\
        --domain-bn --enc-adapters --diff-adapters --dec-adapters

Data: <data_root>/<DATASET>/{train,val,test}/{A,B,label,list} (the layout
tools/train.py reads), default data_root ~/mcd_data.

Everything that is not about multiple datasets is taken from tools/train.py:
BCE + Dice loss on the sigmoid output, Adam (betas 0.9/0.99, eps 1e-8, weight
decay 1e-4), poly learning rate with the same 200-step warm-up, seed 2333, the
same augmentations and normalisation, batch size 32, no validation after
epoch 0, and the pooled confusion-matrix scores of metric_tool.py.  (The
visualisation images train.py saves are not written.)

Multi-dataset schedule
  * Training goes in rounds: one batch from each dataset, in --datasets order,
    one optimizer step per batch.  A batch never mixes datasets.
  * --max_steps counts rounds, i.e. steps PER DATASET, so each dataset gets as
    many steps as in its own tools/train.py run.
  * One epoch = one pass over the smallest training set.  With a single
    dataset the epochs, learning-rate schedule and number of steps are exactly
    those of tools/train.py.
  * From epoch 1 on, every dataset's val split is scored after each epoch; the
    checkpoint with the best MEAN val F1 is kept and finally scored on every
    test split.
  * Gradients are cleared with zero_grad(set_to_none=True).  With plain
    zero_grad() (torch 1.8) the other datasets' parameters get zero gradients,
    and Adam keeps moving them through momentum and weight decay during this
    dataset's steps.

Reconstruction task (--recon, weight --recon-weight, default 0.1)
  * A second decoder rebuilds each date's input image from that date's
    deepest encoder features (models/model_md.py).  The change path is not
    modified; the reconstruction decoder is used for training only.
  * Loss per batch: BCE + Dice (change) + w * 1/2 (MSE(T1', T1) + MSE(T2', T2)),
    the MSE on the normalised input images, as on the bottleneck-reconstruction
    branch.  "Train Loss" in the epoch lines stays the change loss alone;
    Recon(tr) is the reconstruction MSE and PSNR(val) the validation PSNR on
    [0, 1] images.  Checkpoint selection still uses the change F1 only.

Fusion (--fusion-stages 1/2/3, needs --recon)
  * |date-1 - date-2| of the reconstruction decoder's stage-k features is
    appended to the input of the change-decoder block of the same size
    (1 -> cat4, 2 -> cat3, 3 -> cat2), with those new weights starting at
    zero; a change head per stage on the same difference adds
    --fusion-head-weight (default 1.0, 0 = no heads) x the main output's
    BCE + Dice, averaged over stages, as on the bottleneck-reconstruction
    branch.  Head(tr) in the epoch lines is that head loss.
  * --fusion-attention: instead of concatenating that difference as it is,
    weight it first, per channel and per pixel, with weights computed from the
    change decoder's features and the difference together (models/model_md.py,
    FusionAttention).  All weights start at 1, i.e. at the plain
    concatenation.  Shared by all datasets and used at test time.
  * --fusion-res-attention (instead of --fusion-attention): residual
    attention the other way round.  Weights per channel and per pixel, from
    the change decoder's features F and the difference D_k together, stress
    parts of F: F_att = F + weights x F.  The block then reads
    [F, D_k, F_att]; its weights for F_att start at zero, so it starts as the
    plain fusion (models/model_md.py, ResidualFusionAttention).  Shared by
    all datasets and used at test time.
  * --att-domain (with --fusion-attention): domain-aware attention.  The
    attention stays shared; each dataset also scales and shifts its channel
    logits and shifts its pixel logit (899 parameters per dataset over stages
    1-3), all starting at zero, i.e. at the shared attention.

Distillation (--distill, needs --recon; instead of fusion)
  * The change decoder learns from the reconstruction side; nothing teaches
    the reconstruction side back, and the change map is computed exactly as
    without --distill (none of this is used at test time).
  * Teacher map: |date-1 - date-2| of the reconstruction decoder's last stage
    -> 1x1 conv -> sigmoid, trained on the label with
    --teacher-weight (default 1) x BCE + Dice.
  * CE: --ce-weight (default 1) x BCE(change map, teacher map), the teacher
    map held fixed (detached).  Binary cross-entropy with a soft target, so
    its minimum is the teacher's own entropy, not 0.
  * MSE: --distill-weight (default 1) x the mean over 3 pairs of
    MSE(1x1 conv(change-decoder feature), |date-1 - date-2| of the
    reconstruction stage of the same size), the reconstruction side held
    fixed: cat4 <-> stage 1 (1/16), cat3 <-> stage 2 (1/8), cat2 <-> stage 3
    (1/4).
  * Teacher(tr), CE(tr) and MSE(tr) in the epoch lines are those three
    losses; F1 teacher(val) / the Test teacher line score the teacher map.

Adapter triplet loss (--triplet, needs --enc-adapters and 2+ datasets)
  * Makes each dataset's adapter specific to its own dataset.  In a step on
    dataset d, the features entering the deepest encoder adapter (1/32) go
    through d's adapter, and what the adapter ADDS to them is averaged over the
    image and scaled to a unit vector (models/model_md.py, adapter_embedding):
      anchor    an image of d;
      positive  another image of d from the same batch (either date);
      negative  an image of another dataset, put through d's adapter as well.
    Loss: mean over all such triplets of
      max(0, dist(anchor, positive) - dist(anchor, negative) + margin),
    dist = 1 - cosine similarity, --triplet-margin (default 0.3), added with
    --triplet-weight (default 0.1).
  * The negatives are the other datasets' features from their own latest steps
    (the same or the previous round), so no extra images are loaded or encoded
    and the batches stay the same as without --triplet.
  * Only d's deepest encoder adapter is trained by it: the features are held
    fixed, so it cannot push the datasets apart in the shared encoder, and the
    negatives do not enter d's BatchNorm statistics.
  * Starts at epoch 1: adapters begin at zero (they add nothing), so there is
    nothing to compare before that.  No new parameters; not used at test time.
  * Triplet(tr) in the epoch lines is that loss, followed by the share of
    triplets still inside the margin.  0% means the loss has nothing left to
    do.  tools/triplet_stats.py measures the same on any finished run.

Adapter orthogonality (--adapter-orth W, needs --enc-adapters and 2+ datasets)
  * The directions a dataset's deepest encoder adapter (320 ch, 1/32) can add
    to the features are the columns of its up-projection.  In a step on
    dataset d the loss + W x overlap(d) pushes d's directions away from the
    other datasets' (held fixed, so only d's adapter is trained by it):
    overlap = mean squared cosine between any direction of d and any of
    another dataset (unit columns, ||U_d^T U_o||^2 / b^2, mean over the
    others); 0 = orthogonal, about 1/320 = 0.003 for random directions,
    1 = all the same direction.
  * From the first step (the adapters start at zero, so it is 0 at first).
    No new parameters; not used at test time.  Orth(tr) in the epoch lines
    is that overlap.

Base-network improvements (each off by default; models/model_md.py)
  * --fuse-sum: the decoder reads [|d1 - d2|, d1 + d2] at every level.
  * --refine: a 1/2-size refinement stage added to the change logit.
  * --deep-sup: side heads on cat4 / cat3 trained with --deep-sup-weight
    (default 0.4) x BCE + Dice, averaged over the 2 heads; training only.
    Side(tr) in the epoch lines is that loss.
  * --aug-rot90: random 0/90/180/270 degree rotation (square inputs).
  * --aug-color: brightness / contrast jitter drawn separately per date.
  Use the SAME choice of these for every row you compare (single-dataset,
  shared, adapters), so a gain is not mistaken for an adapter effect.
  Test-time flips and a val-chosen threshold are in tools/eval_md.py.

Less training data (--train-fraction F, 0 < F <= 1, default 1)
  * Each dataset trains on round(F x its train tiles), a fixed random subset
    chosen from --seed only (its own random generator, so the starting
    weights are the same as a full-data run); val and test stay whole.  The
    kept file names are written to train_subset_<dataset>.txt in the run
    folder.  --max_steps is unchanged, so the run takes as many steps as a
    full-data run and makes more passes over the smaller set.  The subsets
    are nested for one seed (the 10% tiles are among the 20%, those among
    the 45%).
  * Epochs get short, so validating after each one costs more than the
    training.  --val-every K validates (and picks / saves the checkpoint)
    every K epochs and after the last one; the run folder gets _val<K>.

Run folder
  * Named after the datasets, the per-dataset parts, the reconstruction weight,
    the fusion stages, the triplet loss, the base-network improvements,
    --train-fraction (_train<F>), --max_steps and --lr; a --seed other than
    2333 adds _seed<N>, so repeats with different seeds do not collide.
  * A new run refuses to start if its folder exists (add --resume to continue
    it).  A new run that stops before its first checkpoint (saved after
    epoch 1) -- an error such as a full GPU, or Ctrl+C -- removes its folder
    again, so the same command can simply be run again.
"""
import math
import os
import sys
import time
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import dataset as myDataLoader  # noqa: E402
import Transforms as myTransforms  # noqa: E402
from metric_tool import ConfuseMatrixMeter  # noqa: E402
from models.model_md import MultiDatasetNet  # noqa: E402

DATASETS = ('LEVIR', 'WHU', 'SYSU')
SPLITS = ('train', 'val', 'test')
DEFAULT_SEED = 2333  # tools/train.py's seed
DEFAULT_MARGIN = 0.3  # --triplet-margin, on 1 - cosine similarity (0 ... 2)
# Same as tools/train.py (OpenCV reads BGR; ToTensor flips the channel order).
MEAN = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
STD = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
# After ToTensor's flip each 3-channel half of the input is in RGB order.
RGB_MEAN = MEAN[2::-1]
RGB_STD = STD[2::-1]
# Per-dataset parts: (option attribute, tag in the run name, what it is).
PART_INFO = (
    ('domain_bn', 'bn', 'BatchNorm layers (encoder + decoder)'),
    ('enc_adapters', 'enc', 'adapters on the 5 encoder outputs'),
    ('diff_adapters', 'diff', 'adapters on the 5 difference maps'),
    ('dec_adapters', 'dec', 'adapters after the 12 decoder convs'),
)


def BCEDiceLoss(inputs, targets):
    """Same as tools/train.py: BCE + (1 - Dice) on the sigmoid output."""
    bce = F.binary_cross_entropy(inputs, targets)
    inter = (inputs * targets).sum()
    eps = 1e-5
    dice = (2 * inter + eps) / (inputs.sum() + targets.sum() + eps)
    return bce + 1 - dice


def adjust_learning_rate(args, optimizer, epoch, cur_round, total_rounds):
    """tools/train.py's schedule, counted in rounds (= steps with one dataset)."""
    if args.lr_mode == 'step':
        lr = args.lr * (0.1 ** (epoch // args.step_loss))
    elif args.lr_mode == 'poly':
        lr = args.lr * (1 - cur_round * 1.0 / total_rounds) ** 0.9
    else:
        raise ValueError('Unknown lr mode {}'.format(args.lr_mode))
    if epoch == 0 and cur_round < 200:
        lr = args.lr * 0.9 * (cur_round + 1) / 200 + 0.1 * args.lr  # warm_up
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


class Cycle(object):
    """Endless batches from a DataLoader; a new (reshuffled) pass starts when one ends."""

    def __init__(self, loader):
        self.loader = loader
        self.it = None

    def next(self):
        if self.it is None:
            self.it = iter(self.loader)
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.loader)
            return next(self.it)


def to_device(img, target, device):
    pre = img[:, 0:3].to(device).float()
    post = img[:, 3:6].to(device).float()
    return pre, post, target.to(device).float()


def binarize(output):
    return torch.where(output > 0.5, torch.ones_like(output), torch.zeros_like(output)).long()


def recon_mse(recons, pre, post):
    """Reconstruction loss: mean of the two dates' MSE on the normalised images."""
    r1, r2 = recons
    return 0.5 * (F.mse_loss(r1, pre) + F.mse_loss(r2, post))


def unnormalize(t):
    """Normalised RGB input -> [0, 1] image (for PSNR)."""
    mean = t.new_tensor(RGB_MEAN).view(1, 3, 1, 1)
    std = t.new_tensor(RGB_STD).view(1, 3, 1, 1)
    return (t * std + mean).clamp(0.0, 1.0)


def batch_psnr(recons, pre, post):
    """PSNR (dB) of one batch on [0, 1] images, as on the bottleneck-reconstruction branch."""
    r1, r2 = recons
    raw = 0.5 * (F.mse_loss(unnormalize(r1), unnormalize(pre))
                 + F.mse_loss(unnormalize(r2), unnormalize(post))).item()
    return 10.0 * math.log10(1.0 / max(raw, 1e-10))


def side_loss(aux, target):
    """--deep-sup: BCE + Dice of each side head's map against the label, averaged over the heads."""
    return torch.stack([BCEDiceLoss(s, target) for s in aux['side']]).mean()


def distill_losses(aux, output, target):
    """The three --distill losses: (teacher, CE, MSE).

    teacher: BCE + Dice of the teacher map against the label (trains the teacher head and,
             through it, the reconstruction decoder and the encoder).
    CE:      BCE of the change map against the teacher map, the teacher map detached.
    MSE:     mean over the 3 pairs of MSE(projected change-decoder feature, reconstruction
             difference), the reconstruction difference detached.
    The detaching is what makes the change decoder the student: CE and MSE never train the
    reconstruction side.
    """
    kd = aux['distill']
    teacher_map = kd['teacher_map']
    teacher = BCEDiceLoss(teacher_map, target)
    ce = F.binary_cross_entropy(output, teacher_map.detach())
    mse = torch.stack([F.mse_loss(student, recon_diff.detach()) for student, recon_diff in kd['pairs']]).mean()
    return teacher, ce, mse


def triplet_terms(own, tile, foreign, margin):
    """(loss, share of triplets inside the margin) over every (anchor, positive, negative).

    own:     N unit vectors of this dataset's images (anchors and positives);
    tile:    N tile numbers; a positive is always another tile, never the anchor's other date;
    foreign: M unit vectors of other datasets' images (negatives).
    """
    d_pos = 1 - own @ own.t()                                     # N x N
    d_neg = 1 - own @ foreign.t()                                 # N x M
    other_tile = tile[:, None] != tile[None, :]
    gap = F.relu(d_pos[:, :, None] - d_neg[:, None, :] + margin)[other_tile]   # (anchor, positive) pairs x M
    return gap.mean(), (gap.detach() > 0).float().mean().item()


def triplet_loss(model, adapter_in, dataset, bank, margin):
    """--triplet for one step on ``dataset``: (loss, share inside the margin), or None while
    ``bank`` ({dataset: features from its latest step}) has no other dataset yet.

    Everything goes through ``dataset``'s own adapter, the other datasets' features included.
    """
    others = [x for d, x in bank.items() if d != dataset]
    if not others:
        return None
    n = adapter_in[0].shape[0]
    tile = torch.arange(n, device=adapter_in[0].device).repeat(2)   # date 1 and date 2 of the same tiles
    own = model.adapter_embedding(torch.cat(adapter_in), dataset)
    foreign = model.adapter_embedding(torch.cat(others), dataset)
    return triplet_terms(own, tile, foreign, margin)


@torch.no_grad()
def evaluate(model, loader, dataset, device, recon=False):
    """Change loss, change scores, (with recon) the mean PSNR over batches, and (with
    --distill) the teacher map's scores (else None)."""
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    teacher_meter = None
    losses, psnrs = [], []
    for img, target in loader:
        pre, post, target = to_device(img, target, device)
        if recon:
            output, aux = model(pre, post, dataset, return_aux=True)
            psnrs.append(batch_psnr(aux['recon'], pre, post))
            if aux['distill'] is not None:
                if teacher_meter is None:
                    teacher_meter = ConfuseMatrixMeter(n_class=2)
                teacher_meter.update_cm(pr=binarize(aux['distill']['teacher_map']).cpu().numpy(),
                                        gt=target.cpu().numpy())
        else:
            output = model(pre, post, dataset)
        losses.append(BCEDiceLoss(output, target).item())
        meter.update_cm(pr=binarize(output).cpu().numpy(), gt=target.cpu().numpy())
    psnr = sum(psnrs) / len(psnrs) if psnrs else None
    teacher_scores = teacher_meter.get_scores() if teacher_meter is not None else None
    return sum(losses) / len(losses), meter.get_scores(), psnr, teacher_scores


def train_epoch(args, model, optimizer, cycles, epoch, rounds_per_epoch, total_rounds, device):
    model.train()
    meters = {d: ConfuseMatrixMeter(n_class=2) for d in args.datasets}
    losses = {d: [] for d in args.datasets}
    rec_losses = {d: [] for d in args.datasets}
    head_losses = {d: [] for d in args.datasets}
    kd_losses = {d: [] for d in args.datasets}
    side_losses = {d: [] for d in args.datasets}
    tri_losses = {d: [] for d in args.datasets}   # (loss, share of triplets inside the margin)
    orth_losses = {d: [] for d in args.datasets}  # --adapter-orth: overlap with the other datasets' adapters
    bank = {}   # --triplet: each dataset's latest features entering the deepest encoder adapter
    use_aux = args.recon or args.deep_sup or args.triplet
    lr = None
    for r in range(rounds_per_epoch):
        cur = epoch * rounds_per_epoch + r
        start = time.time()
        lr = adjust_learning_rate(args, optimizer, epoch, cur, total_rounds)
        for d in args.datasets:
            img, target = cycles[d].next()
            pre, post, target = to_device(img, target, device)
            if use_aux:
                output, aux = model(pre, post, d, return_aux=True)
                cd_loss = loss = BCEDiceLoss(output, target)
                if aux['side']:
                    s_loss = side_loss(aux, target)
                    loss = loss + args.deep_sup_weight * s_loss
                    side_losses[d].append(s_loss.item())
            if args.recon:
                rec_loss = recon_mse(aux['recon'], pre, post)
                loss = loss + args.recon_weight * rec_loss
                rec_losses[d].append(rec_loss.item())
                if aux['heads']:
                    # Fusion heads: the main output's loss, averaged over stages (as on the branch).
                    head_loss = torch.stack([BCEDiceLoss(h, target) for h in aux['heads'].values()]).mean()
                    loss = loss + args.fusion_head_weight * head_loss
                    head_losses[d].append(head_loss.item())
                if aux['distill'] is not None:
                    teacher, ce, mse = distill_losses(aux, output, target)
                    loss = loss + args.teacher_weight * teacher + args.ce_weight * ce + args.distill_weight * mse
                    kd_losses[d].append((teacher.item(), ce.item(), mse.item()))
            if args.triplet and epoch > 0:   # in epoch 0 the adapters are still leaving zero
                tri = triplet_loss(model, aux['adapter_in'], d, bank, args.triplet_margin)
                if tri is not None:
                    loss = loss + args.triplet_weight * tri[0]
                    tri_losses[d].append((tri[0].item(), tri[1]))
                bank[d] = torch.cat(aux['adapter_in']).detach()
            if not use_aux:
                output = model(pre, post, d)
                cd_loss = loss = BCEDiceLoss(output, target)
            if args.adapter_orth > 0:
                overlap = model.adapter_orthogonality(d)
                loss = loss + args.adapter_orth * overlap
                orth_losses[d].append(overlap.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses[d].append(cd_loss.item())
            with torch.no_grad():
                meters[d].update_cm(pr=binarize(output).cpu().numpy(), gt=target.cpu().numpy())
        if r % 5 == 0:
            left = (total_rounds - cur - 1) * (time.time() - start) / 3600
            last = ' '.join('%s %.3f' % (d, losses[d][-1]) for d in args.datasets)
            print('\rround: [%d/%d] lr: %.7f loss: %s time:%.3f h'
                  % (cur + 1, total_rounds, lr, last, left), end='')
    print()

    def mean(v):
        return sum(v) / len(v) if v else None

    def means(v):  # column means of a list of tuples: (teacher, CE, MSE), (triplet loss, share)
        return tuple(sum(col) / len(v) for col in zip(*v)) if v else None

    stats = {d: (mean(losses[d]), meters[d].get_scores(), mean(rec_losses[d]), mean(head_losses[d]),
                 means(kd_losses[d]), mean(side_losses[d]), means(tri_losses[d]), mean(orth_losses[d]))
             for d in args.datasets}
    return stats, lr


def parts_tag(args):
    """'bn-enc-diff-dec' style tag of the per-dataset parts that are on ('shared' if none)."""
    tags = [tag for flag, tag, _ in PART_INFO if getattr(args, flag)]
    return '-'.join(tags) if tags else 'shared'


def fusion_tag(args):
    """'fus2' (stage 2, head weight 1), 'fus123h0.5', 'fus123-att' (with attention),
    'fus123-resatt' (with residual attention), ... ; '' without fusion."""
    if not args.fusion_stages:
        return ''
    return 'fus' + ''.join(str(k) for k in args.fusion_stages) + (
        '' if args.fusion_head_weight == 1.0 else 'h%g' % args.fusion_head_weight) + (
        '-att' if args.fusion_attention else '') + ('-dom' if args.att_domain else '') + (
        '-resatt' if args.fusion_res_attention else '')


def distill_tag(args):
    """'kd-ce1-mse1' (teacher weight 1), 'kd-ce0.5-mse1-t2', ... ; '' without --distill."""
    if not args.distill:
        return ''
    return 'kd-ce%g-mse%g' % (args.ce_weight, args.distill_weight) + (
        '' if args.teacher_weight == 1.0 else '-t%g' % args.teacher_weight)


def triplet_tag(args):
    """'tri0.1' (default margin), 'tri0.1m0.5', ... ; '' without --triplet."""
    if not args.triplet:
        return ''
    return 'tri%g' % args.triplet_weight + (
        '' if args.triplet_margin == DEFAULT_MARGIN else 'm%g' % args.triplet_margin)


def base_tag(args):
    """'sum-ref-ds0.4-rot-col' style tag of the base-network improvements that are on ('' if none)."""
    tags = []
    if args.fuse_sum:
        tags.append('sum')
    if args.refine:
        tags.append('ref')
    if args.deep_sup:
        tags.append('ds%g' % args.deep_sup_weight)
    if args.aug_rot90:
        tags.append('rot')
    if args.aug_color:
        tags.append('col')
    return '-'.join(tags)


def run_label(args):
    label = '%s | %s' % ('-'.join(args.datasets), parts_tag(args))
    if base_tag(args):
        label += ' | base+ %s' % base_tag(args)
    if args.recon:
        label += ' | recon %g' % args.recon_weight
    if args.fusion_stages:
        label += ' | fusion stage%s %s (head weight %g)' % (
            's' if len(args.fusion_stages) > 1 else '',
            ', '.join(str(k) for k in args.fusion_stages), args.fusion_head_weight)
        if args.fusion_attention:
            label += ' with %sattention' % ('domain-aware ' if args.att_domain else '')
        if args.fusion_res_attention:
            label += ' with residual attention'
    if args.distill:
        label += ' | distill CE %g, MSE %g (teacher %g)' % (args.ce_weight, args.distill_weight,
                                                           args.teacher_weight)
    if args.triplet:
        label += ' | adapter triplet %g (margin %g)' % (args.triplet_weight, args.triplet_margin)
    if args.adapter_orth > 0:
        label += ' | adapter orthogonality %g' % args.adapter_orth
    if args.train_fraction < 1:
        label += ' | %g%% of training tiles' % (100 * args.train_fraction)
    if args.seed != DEFAULT_SEED:
        label += ' | seed %d' % args.seed
    return label


def run_dir(args):
    """Run folder.  The default seed leaves the name as it always was; any other seed adds
    _seed<N>, so repeats of one experiment with different seeds get their own folders."""
    tag = parts_tag(args) + ('_rec%g' % args.recon_weight if args.recon else '')
    if args.fusion_stages:
        tag += '_' + fusion_tag(args)
    if args.distill:
        tag += '_' + distill_tag(args)
    if args.triplet:
        tag += '_' + triplet_tag(args)
    if args.adapter_orth > 0:
        tag += '_orth%g' % args.adapter_orth
    if args.train_fraction < 1:
        tag += '_train%g' % args.train_fraction
    if args.val_every > 1:
        tag += '_val%d' % args.val_every
    if base_tag(args):
        tag += '_' + base_tag(args)
    if args.seed != DEFAULT_SEED:
        tag += '_seed%d' % args.seed
    return '%s_%s_%s_iter_%d_lr_%s' % (args.savedir, '-'.join(args.datasets), tag,
                                       args.max_steps, str(args.lr))


def train_subset(n, fraction, seed):
    """Indices (sorted) of the training tiles kept with --train-fraction: round(fraction x n) of
    the n tiles, at least 1, a random choice that depends only on n, fraction and seed.  It uses
    its own random generator, so the model starts from exactly the same weights as a full-data
    run."""
    k = max(1, int(round(fraction * n)))
    return sorted(int(i) for i in np.random.RandomState(seed).permutation(n)[:k])


def remove_unfinished_run(savedir, own_files):
    """For a NEW run that stopped before its first checkpoint: deletes the files this script
    wrote into its run folder, then the folder itself if nothing else is in it.  Never deletes
    anything else.  Returns what was done, for the message."""
    try:
        for path in own_files:
            if os.path.isfile(path):
                os.remove(path)
        left = sorted(os.listdir(savedir))
        if not left:
            os.rmdir(savedir)
    except OSError as e:
        return 'could not clean up %s (%s); delete it by hand before running the same command again.' % (
            savedir, e)
    if left:
        return 'left %s in place: it also holds %s, which this script did not write.' % (
            savedir, ', '.join(left))
    return 'removed %s, so the same command can simply be run again.' % savedir


def describe(args, model, total_params, shared_params, per_dataset, sizes):
    """Header lines saying what this run is (printed and written to the log)."""
    bar = '=' * 78
    lines = [bar, 'EXPERIMENT: ' + run_label(args), bar,
             'Datasets: %s  (data root %s)' % (', '.join(args.datasets), args.data_root)]
    if args.train_fraction < 1:
        lines.append('Training tiles: %g%% of each train split (fixed random subset from seed %d, listed in '
                     'train_subset_<dataset>.txt in the run folder); val and test unchanged'
                     % (100 * args.train_fraction, args.seed))
    lines += ['Per-dataset parts (each dataset gets its own copy):',
              '  %-5s  %-38s  %7s  %14s' % ('', 'part', 'modules', 'params/dataset')]
    for flag, _, desc in PART_INFO:
        on = getattr(args, flag)
        lines.append('  %-5s  %-38s  %7s  %14s' % (
            '[ON]' if on else '[off]', desc, len(model.parts[flag]) if on else '-',
            '{:,}'.format(sizes[flag]) if on else '-'))
    shared = "the base network's conv layers (encoder + decoder) and classifier"
    if not args.domain_bn:
        shared += ', and all its BatchNorm layers'
    if args.recon:
        shared += '; the reconstruction decoder' + (' (except its BatchNorms)' if args.domain_bn else '')
    if args.fusion_stages and args.fusion_head_weight > 0:
        shared += '; the fusion heads' + (' (except their BatchNorms)' if args.domain_bn else '')
    if args.distill:
        shared += '; the distillation parts'
    lines.append('Shared by all datasets: ' + shared)
    if any(getattr(args, flag) for flag, _, _ in PART_INFO[1:]):
        lines.append('Adapter: 1x1 conv down to max(C/%d, 8) channels -> BN -> ReLU -> 1x1 conv up '
                     '(starts at zero) -> dropout %g, added to its input'
                     % (args.adapter_reduction, args.adapter_dropout))
    n_recon = model.recon_parameter_count()
    if args.recon:
        lines += [
            "Reconstruction task: ON  (%s)" % (
                'its stage differences feed the change decoder (fusion below)' if args.fusion_stages
                else 'training only; the change path is unchanged and never uses it'),
            "  decoder: each date's deepest encoder features (320 ch, 1/32 size) -> 5 x [2x2 up-conv -> BN -> "
            "ReLU] (256, 128, 64, 32, 16 ch) -> 3x3 conv to RGB; one decoder run once per date, "
            "one output conv per date",
            "  loss: + %g x 1/2 (MSE(T1', T1) + MSE(T2', T2)) on the normalised images" % args.recon_weight,
            "  parameters: {:,} (BatchNorms {})".format(
                n_recon, 'per dataset' if args.domain_bn else 'shared')]
        if args.fusion_stages:
            where = {1: 'stage 1 (256 ch, 1/16) -> cat4', 2: 'stage 2 (128 ch, 1/8) -> cat3',
                     3: 'stage 3 (64 ch, 1/4) -> cat2'}
            lines += [
                'Fusion: ON  |date-1 - date-2| of the reconstruction decoder\'s stage features is appended to '
                'the input of the change-decoder block of the same size: '
                + '; '.join(where[k] for k in args.fusion_stages),
                '  new input weights in those blocks: {:,} (start at zero, so the untrained change map is '
                'unchanged)'.format(sum(model.fusion_widened.values()))]
            if args.fusion_attention:
                lines.append('  fusion attention: ON  that difference is first weighted per channel and per pixel, '
                             'from the change features and the difference together; parameters {:,} (shared, '
                             'weights start at 1)'.format(
                                 model.fusion_attention_parameter_count() - len(args.datasets) * sizes.get(
                                     'att_domain', 0)))
                if args.att_domain:
                    lines.append('  domain-aware: each dataset scales and shifts the channel logits and shifts the '
                                 'pixel logit; {:,} parameters per dataset, starting at zero'.format(
                                     sizes['att_domain']))
            elif args.fusion_res_attention:
                lines.append('  fusion attention: RESIDUAL  the block reads [F, D_k, F + weights x F], weights per '
                             'channel and per pixel from F and D_k together; parameters {:,} (shared; attention '
                             '{:,} + block weights for F_att {:,}, which start at zero)'.format(
                                 model.res_attention_parameter_count(),
                                 model.res_attention_parameter_count() - sum(model.res_attention_widened.values()),
                                 sum(model.res_attention_widened.values())))
            else:
                lines.append('  fusion attention: off (plain concatenation)')
            if args.fusion_head_weight > 0:
                lines.append('  fusion change head per stage (up-convs to full size -> 1x1 conv): loss + %g x '
                             'BCE + Dice, mean over stages; parameters {:,} (training only)'.format(
                                 model.fusion_head_parameter_count()) % args.fusion_head_weight)
            else:
                lines.append('  fusion change heads: off (--fusion-head-weight 0)')
        else:
            lines.append('Fusion: off')
        if args.distill:
            lines += [
                'Distillation: ON  (training only; the change decoder learns from the reconstruction side, '
                'which nothing teaches back; the change map is computed as without it)',
                '  teacher map: |date-1 - date-2| of reconstruction stage 5 (16 ch, full size) -> 1x1 conv -> '
                'sigmoid; loss + %g x BCE + Dice against the label' % args.teacher_weight,
                '  CE: loss + %g x BCE(change map, teacher map), teacher map fixed' % args.ce_weight,
                '  MSE: loss + %g x mean over 3 pairs of MSE(1x1 conv(change-decoder feature), |date-1 - date-2| '
                'of the reconstruction stage), reconstruction side fixed: cat4 (32 ch) -> stage 1 (256 ch, 1/16); '
                'cat3 (24 ch) -> stage 2 (128 ch, 1/8); cat2 (24 ch) -> stage 3 (64 ch, 1/4)' % args.distill_weight,
                '  parameters: {:,} (teacher head + 3 projections; training only)'.format(
                    model.distill_parameter_count())]
        else:
            lines.append('Distillation: off')
    else:
        lines.append('Reconstruction task: off')
    if args.triplet:
        lines += [
            "Adapter triplet loss: ON  (from epoch 1; training only, no new parameters)",
            "  on what a dataset's deepest encoder adapter (320 ch, 1/32) adds: its own images close together, "
            "other datasets' images put through the same adapter far away",
            '  loss: + %g x mean max(0, dist(anchor, positive) - dist(anchor, negative) + %g), dist = 1 - cosine '
            'similarity; trains that adapter only' % (args.triplet_weight, args.triplet_margin)]
    else:
        lines.append('Adapter triplet loss: off')
    if args.adapter_orth > 0:
        lines += [
            "Adapter orthogonality: ON  (training only, no new parameters)",
            "  each dataset's deepest encoder adapter (320 ch, 1/32) is pushed to add features in directions "
            "orthogonal to the other datasets' adapters (held fixed); loss + %g x overlap, overlap = mean "
            "squared cosine between the up-projections' directions (0 orthogonal, ~0.003 random, 1 the same)"
            % args.adapter_orth]
    else:
        lines.append('Adapter orthogonality: off')
    improvements = []
    if args.fuse_sum:
        improvements.append('decoder reads [|d1 - d2|, d1 + d2] at every level (+{:,} first-conv weights, '
                            'starting at zero)'.format(model.sum_widened))
    if args.refine:
        improvements.append('1/2-size refinement stage added to the change logit (+{:,} parameters, last conv '
                            'starting at zero; BatchNorms {})'.format(
                                model.refine_parameter_count(), 'per dataset' if args.domain_bn else 'shared'))
    if args.deep_sup:
        improvements.append('deep supervision on cat4 / cat3: loss + %g x BCE + Dice, mean over 2 heads '
                            '(+%d parameters, training only)' % (args.deep_sup_weight,
                                                                 model.side_head_parameter_count()))
    if args.aug_rot90:
        improvements.append('augmentation: random 0/90/180/270 degree rotation')
    if args.aug_color:
        improvements.append('augmentation: brightness / contrast jitter, separately per date')
    if improvements:
        lines.append('Base-network improvements: ON')
        lines += ['  ' + s for s in improvements]
    else:
        lines.append('Base-network improvements: off')
    lines += [
        'Parameters: total {:,} = shared {:,} + {} x {:,} per dataset'.format(
            total_params, shared_params, len(args.datasets), per_dataset),
        'Per-dataset parameters: {:,} ({})'.format(
            per_dataset, ', '.join('{} {:,}'.format(k, v) for k, v in sizes.items())),
        'Total network parameters (excluding idr): ' + str(total_params)]
    if args.recon or args.deep_sup:
        lines.append('Parameters the change map uses (training-only parts left out): {:,}'.format(
            total_params - sum(q.numel() for q in model.training_only_parameters())))
    loss = 'BCE + Dice'
    if args.deep_sup:
        loss += ' + %g x deep-supervision BCE + Dice' % args.deep_sup_weight
    if args.recon:
        loss += ' + %g x reconstruction MSE' % args.recon_weight
    if args.fusion_stages and args.fusion_head_weight > 0:
        loss += ' + %g x fusion-head BCE + Dice' % args.fusion_head_weight
    if args.distill:
        loss += ' + %g x teacher BCE + Dice + %g x CE(teacher) + %g x feature MSE' % (
            args.teacher_weight, args.ce_weight, args.distill_weight)
    if args.triplet:
        loss += ' + %g x adapter triplet' % args.triplet_weight
    if args.adapter_orth > 0:
        loss += ' + %g x adapter orthogonality' % args.adapter_orth
    lines += [
        'Training: %dx%d input, batch %d per dataset, Adam lr %g (%s), loss %s, seed %d'
        % (args.inWidth, args.inHeight, args.batch_size, args.lr, args.lr_mode, loss, args.seed),
        bar]
    return lines


def parse_args(argv=None):
    p = ArgumentParser(description='Multi-dataset Mobile-CDNet with per-dataset parts')
    p.add_argument('--datasets', nargs='+', required=True, choices=DATASETS,
                   help='datasets trained together; each is <data_root>/<NAME>')
    p.add_argument('--data_root', default='~/mcd_data')
    p.add_argument('--inWidth', type=int, default=256)
    p.add_argument('--inHeight', type=int, default=256)
    p.add_argument('--max_steps', type=int, default=40000, help='steps PER DATASET (rounds)')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--step_loss', type=int, default=100, help="epochs per x0.1 with --lr_mode step")
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--lr_mode', default='poly', help='poly or step')
    p.add_argument('--savedir', default='./results_md', help='prefix of the run folder')
    p.add_argument('--logFile', default='trainValLog.txt')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED,
                   help='a seed other than %d is added to the run folder name (_seed<N>)' % DEFAULT_SEED)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true',
                   help="continue the run in this run's folder from its last epoch")
    p.add_argument('--domain-bn', action='store_true', help='per-dataset BatchNorm (encoder + decoder)')
    p.add_argument('--enc-adapters', action='store_true', help='per-dataset adapters on the 5 encoder outputs')
    p.add_argument('--diff-adapters', action='store_true', help='per-dataset adapters on the 5 difference maps')
    p.add_argument('--dec-adapters', action='store_true', help='per-dataset adapters after the 12 decoder convs')
    p.add_argument('--adapter-reduction', type=int, default=16)
    p.add_argument('--adapter-dropout', type=float, default=0.1)
    p.add_argument('--recon', action='store_true',
                   help='add the reconstruction task (a second decoder rebuilds each date; training only)')
    p.add_argument('--recon-weight', type=float, default=0.1,
                   help='weight of the reconstruction MSE (with --recon)')
    p.add_argument('--fusion-stages', type=int, nargs='+', choices=(1, 2, 3), default=[],
                   help='with --recon: reconstruction stages whose |date-1 - date-2| feeds the change decoder')
    p.add_argument('--fusion-head-weight', type=float, default=1.0,
                   help='weight of the fusion change heads\' loss (0 = no heads)')
    p.add_argument('--fusion-attention', action='store_true',
                   help='with --fusion-stages: weight the reconstruction difference per channel and per pixel '
                        'before it is concatenated')
    p.add_argument('--fusion-res-attention', action='store_true',
                   help='with --fusion-stages, instead of --fusion-attention: residual attention on the change '
                        'features (F + weights x F), the block reads [F, D_k, F_att]')
    p.add_argument('--att-domain', action='store_true',
                   help='with --fusion-attention: each dataset also scales and shifts the attention logits '
                        '(starting at zero)')
    p.add_argument('--adapter-orth', type=float, default=0.0,
                   help="with --enc-adapters and 2+ datasets: weight of the loss that makes each dataset's "
                        "deepest encoder adapter orthogonal to the others' (0 = off)")
    p.add_argument('--distill', action='store_true',
                   help='with --recon, instead of fusion: the change decoder learns from the reconstruction '
                        'side (CE on the change map, MSE on 3 decoder features); training only')
    p.add_argument('--ce-weight', type=float, default=None,
                   help='with --distill: weight of BCE(change map, teacher map) (default 1)')
    p.add_argument('--distill-weight', type=float, default=None,
                   help='with --distill: weight of the feature MSE (default 1)')
    p.add_argument('--teacher-weight', type=float, default=None,
                   help='with --distill: weight of the teacher map\'s BCE + Dice on the label (default 1)')
    p.add_argument('--triplet', action='store_true',
                   help="with --enc-adapters and 2+ datasets: triplet loss that makes each dataset's deepest "
                        "encoder adapter specific to its own dataset; training only")
    p.add_argument('--triplet-weight', type=float, default=0.1,
                   help='with --triplet: weight of the triplet loss (default 0.1)')
    p.add_argument('--triplet-margin', type=float, default=DEFAULT_MARGIN,
                   help='with --triplet: margin, on 1 - cosine similarity (default %g)' % DEFAULT_MARGIN)
    p.add_argument('--fuse-sum', action='store_true',
                   help='base network: the decoder reads [|d1 - d2|, d1 + d2] at every level')
    p.add_argument('--refine', action='store_true',
                   help='base network: 1/2-size refinement stage added to the change logit')
    p.add_argument('--deep-sup', action='store_true',
                   help='base network: deep-supervision heads on cat4 / cat3 (training only)')
    p.add_argument('--deep-sup-weight', type=float, default=0.4,
                   help='with --deep-sup: weight of the side heads\' BCE + Dice (default 0.4)')
    p.add_argument('--aug-rot90', action='store_true', help='augmentation: random 90-degree rotations')
    p.add_argument('--aug-color', action='store_true',
                   help='augmentation: brightness / contrast jitter, separately per date')
    p.add_argument('--train-fraction', type=float, default=1.0,
                   help='train on this fraction of each dataset\'s train split (a fixed random subset chosen '
                        'from --seed; val and test unchanged; default 1 = all)')
    p.add_argument('--val-every', type=int, default=1,
                   help='validate (and pick / save checkpoints) every K epochs and after the last one '
                        '(default 1 = every epoch); for small --train-fraction, where epochs are short')
    args = p.parse_args(argv)
    if not 0 < args.train_fraction <= 1:
        p.error('--train-fraction must be in (0, 1]')
    if args.val_every < 1:
        p.error('--val-every must be >= 1')
    if args.deep_sup and not args.deep_sup_weight > 0:
        p.error('--deep-sup-weight must be > 0')
    if args.aug_rot90 and args.inWidth != args.inHeight:
        p.error('--aug-rot90 needs a square input (--inWidth == --inHeight)')
    if len(set(args.datasets)) != len(args.datasets):
        p.error('--datasets lists a dataset twice')
    if args.triplet:
        if not args.enc_adapters:
            p.error('--triplet needs --enc-adapters (it trains the deepest encoder adapter)')
        if len(args.datasets) < 2:
            p.error('--triplet needs at least 2 datasets (the negatives come from the others)')
        if args.batch_size < 2:
            p.error('--triplet needs --batch_size >= 2 (a positive is another tile of the batch)')
        if not args.triplet_weight > 0 or not args.triplet_margin > 0:
            p.error('--triplet-weight and --triplet-margin must be > 0')
    if args.recon and not args.recon_weight > 0:
        p.error('--recon-weight must be > 0')
    args.fusion_stages = sorted(set(args.fusion_stages))
    if args.fusion_stages and not args.recon:
        p.error('--fusion-stages needs --recon')
    if args.fusion_attention and not args.fusion_stages:
        p.error('--fusion-attention needs --fusion-stages')
    if args.fusion_res_attention and not args.fusion_stages:
        p.error('--fusion-res-attention needs --fusion-stages')
    if args.fusion_attention and args.fusion_res_attention:
        p.error('use --fusion-attention or --fusion-res-attention, not both')
    if args.att_domain and not args.fusion_attention:
        p.error('--att-domain needs --fusion-attention')
    if args.adapter_orth < 0:
        p.error('--adapter-orth must be >= 0')
    if args.adapter_orth > 0 and (not args.enc_adapters or len(args.datasets) < 2):
        p.error('--adapter-orth needs --enc-adapters and at least 2 datasets')
    if args.fusion_head_weight < 0:
        p.error('--fusion-head-weight must be >= 0')
    kd_weights = (('ce_weight', '--ce-weight'), ('distill_weight', '--distill-weight'),
                  ('teacher_weight', '--teacher-weight'))
    if args.distill:
        if not args.recon:
            p.error('--distill needs --recon')
        if args.fusion_stages:
            p.error('--distill replaces fusion; drop --fusion-stages')
        for attr, flag in kd_weights:
            if getattr(args, attr) is None:
                setattr(args, attr, 1.0)
            elif getattr(args, attr) < 0:
                p.error('%s must be >= 0' % flag)
        if args.ce_weight > 0 and not args.teacher_weight > 0:
            p.error('--ce-weight > 0 needs --teacher-weight > 0 (an untrained teacher map would teach noise)')
    else:
        for attr, flag in kd_weights:
            if getattr(args, attr) is not None:
                p.error('%s needs --distill' % flag)
    args.data_root = os.path.expanduser(args.data_root)
    return args


def main(argv=None):
    args = parse_args(argv)
    print('Called with args:')
    print(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is not available (use --device cpu only for tests)')

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    model = MultiDatasetNet(args.datasets, domain_bn=args.domain_bn,
                            enc_adapters=args.enc_adapters, diff_adapters=args.diff_adapters,
                            dec_adapters=args.dec_adapters, adapter_reduction=args.adapter_reduction,
                            adapter_dropout=args.adapter_dropout, recon=args.recon,
                            fusion_stages=args.fusion_stages, fusion_heads=args.fusion_head_weight > 0,
                            distill=args.distill, fuse_sum=args.fuse_sum, refine=args.refine,
                            deep_sup=args.deep_sup, fusion_attention=args.fusion_attention,
                            fusion_res_attention=args.fusion_res_attention, att_domain=args.att_domain)

    savedir = run_dir(args)
    if os.path.isdir(savedir) and not args.resume:
        raise SystemExit('%s already exists. Add --resume to continue it, or move it away '
                         'to start again.' % savedir)
    roots = {}
    for d in args.datasets:
        roots[d] = os.path.join(args.data_root, d)
        for split in SPLITS:
            lst = os.path.join(roots[d], split, 'list', split + '.txt')
            if not os.path.isfile(lst):
                raise SystemExit('missing %s (expected <data_root>/%s/%s/{A,B,label,list})'
                                 % (lst, d, split))
    model = model.to(device)

    total_params = sum(q.numel() for q in model.parameters())
    shared_params = sum(q.numel() for q in model.shared_parameters())
    sizes = model.part_sizes()
    per_dataset = sum(sizes.values())
    header = describe(args, model, total_params, shared_params, per_dataset, sizes)
    print('\n'.join(header))

    train_tf = myTransforms.Compose(
        ([myTransforms.RandomColorJitter()] if args.aug_color else [])   # on 0-255 pixels, so before Normalize
        + [myTransforms.Normalize(mean=MEAN, std=STD),
           myTransforms.Scale(args.inWidth, args.inHeight),
           myTransforms.RandomCropResize(int(7. / 224. * args.inWidth)),
           myTransforms.RandomFlip()]
        + ([myTransforms.RandomRot90()] if args.aug_rot90 else [])
        + [myTransforms.RandomExchange(),
           myTransforms.ToTensor()])
    eval_tf = myTransforms.Compose([
        myTransforms.Normalize(mean=MEAN, std=STD),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.ToTensor()
    ])

    loaders = {}
    subsets = {}   # dataset -> training file names kept, with --train-fraction < 1
    for d in args.datasets:
        sets = {s: myDataLoader.Dataset(s, file_root=roots[d], transform=train_tf if s == 'train' else eval_tf)
                for s in SPLITS}
        n_all = len(sets['train'])
        if args.train_fraction < 1:
            keep = train_subset(n_all, args.train_fraction, args.seed)
            subsets[d] = [sets['train'].file_list[i] for i in keep]
            sets['train'] = torch.utils.data.Subset(sets['train'], keep)
        loaders[d] = {
            'train': torch.utils.data.DataLoader(
                sets['train'], batch_size=args.batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=False, drop_last=True),
            'val': torch.utils.data.DataLoader(
                sets['val'], shuffle=False, batch_size=args.batch_size,
                num_workers=args.num_workers, pin_memory=False),
            'test': torch.utils.data.DataLoader(
                sets['test'], shuffle=False, batch_size=args.batch_size,
                num_workers=args.num_workers, pin_memory=False),
        }
        if len(loaders[d]['train']) == 0:
            raise SystemExit('%s: fewer training tiles than one batch' % d)
        print('  %-5s train %d%s tiles (%d batches per pass), val %d, test %d' % (
            d, len(sets['train']), ' of %d' % n_all if args.train_fraction < 1 else '',
            len(loaders[d]['train']), len(sets['val']), len(sets['test'])))

    rounds_per_epoch = min(len(loaders[d]['train']) for d in args.datasets)
    max_epochs = int(np.ceil(args.max_steps / rounds_per_epoch))
    total_rounds = rounds_per_epoch * max_epochs
    print('Schedule: %d rounds/epoch x %d epochs = %d rounds = %d optimizer steps (%d per dataset)'
          % (rounds_per_epoch, max_epochs, total_rounds, total_rounds * len(args.datasets), total_rounds))
    print('Checkpoint selection: best mean val F1 over %s%s' % (
        ', '.join(args.datasets),
        ', checked every %d epochs (and after the last)' % args.val_every if args.val_every > 1 else ''))
    print('Run folder: %s' % savedir)

    optimizer = torch.optim.Adam(model.parameters(), args.lr, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)

    config = {
        'datasets': list(args.datasets), 'domain_bn': args.domain_bn,
        'enc_adapters': args.enc_adapters, 'diff_adapters': args.diff_adapters,
        'dec_adapters': args.dec_adapters, 'adapter_reduction': args.adapter_reduction,
        'adapter_dropout': args.adapter_dropout, 'max_steps': args.max_steps,
        'batch_size': args.batch_size, 'lr': args.lr, 'lr_mode': args.lr_mode,
        'inWidth': args.inWidth, 'inHeight': args.inHeight, 'seed': args.seed,
    }
    if args.recon:  # only then, so runs from before --recon existed still resume
        config['recon_weight'] = args.recon_weight
    if args.fusion_stages:
        config['fusion_stages'] = list(args.fusion_stages)
        config['fusion_head_weight'] = args.fusion_head_weight
        if args.fusion_attention:  # only then, so earlier fusion runs still resume
            config['fusion_attention'] = True
            if args.att_domain:
                config['att_domain'] = True
        if args.fusion_res_attention:  # likewise
            config['fusion_res_attention'] = True
    if args.distill:
        config['distill'] = {'ce_weight': args.ce_weight, 'distill_weight': args.distill_weight,
                             'teacher_weight': args.teacher_weight}
    if args.triplet:
        config['triplet'] = {'weight': args.triplet_weight, 'margin': args.triplet_margin}
    if args.adapter_orth > 0:
        config['adapter_orth'] = args.adapter_orth
    if args.train_fraction < 1:  # only then, so earlier runs still resume
        config['train_fraction'] = args.train_fraction
    if args.val_every > 1:  # likewise
        config['val_every'] = args.val_every
    # Base-network improvements: only the ones that are on, so earlier runs still resume.
    for key, on, value in (('fuse_sum', args.fuse_sum, True), ('refine', args.refine, True),
                           ('deep_sup_weight', args.deep_sup, args.deep_sup_weight),
                           ('aug_rot90', args.aug_rot90, True), ('aug_color', args.aug_color, True)):
        if on:
            config[key] = value
    ckpt_path = os.path.join(savedir, 'checkpoint.pth.tar')
    best_path = os.path.join(savedir, 'best_model.pth')
    start_epoch, best_mean, best_epoch = 0, 0.0, -1
    if args.resume:
        if not os.path.isfile(ckpt_path):
            raise SystemExit('nothing to resume: %s not found (no epoch after epoch 0 finished). '
                             'Move %s away and start again.' % (ckpt_path, savedir))
        ck = torch.load(ckpt_path, map_location=device)
        if ck['config'] != config:
            raise SystemExit('checkpoint settings differ from this command:\n  checkpoint %s\n  command    %s'
                             % (ck['config'], config))
        model.load_state_dict(ck['state_dict'])
        optimizer.load_state_dict(ck['optimizer'])
        start_epoch, best_mean, best_epoch = ck['epoch'], ck['best_mean'], ck['best_epoch']
        print('=> resumed from %s: next epoch %d, best mean val F1 %.4f (epoch %d). Weights, optimizer and '
              'learning-rate schedule continue exactly; the batch order, augmentations and dropout start '
              'again from the seed, so this is not identical to an uninterrupted run.'
              % (ckpt_path, start_epoch, best_mean, best_epoch))

    # The run folder is made only now, after the model is on the GPU and the data and optimizer
    # are set up, so a run that fails during setup leaves no folder behind.  A NEW run that stops
    # before its first checkpoint (saved after epoch 1) -- e.g. the GPU fills up during epoch 0,
    # or Ctrl+C -- has nothing to resume, so it removes its folder again on the way out and the
    # same command can simply be run again.  (kill -9 or a lost session cannot be caught; then
    # the folder stays.)  A resumed run's folder is never removed.
    if args.resume:
        os.makedirs(savedir, exist_ok=True)
    else:
        try:
            os.makedirs(savedir)
        except FileExistsError:
            raise SystemExit('%s appeared while this run was being set up (another start of the same '
                             'command?); leaving it alone.' % savedir)
    log_path = os.path.join(savedir, args.logFile)
    subset_paths = {d: os.path.join(savedir, 'train_subset_%s.txt' % d) for d in subsets}
    have_checkpoint = args.resume
    logger = None
    try:
        if not args.resume:
            for d, names in subsets.items():
                with open(subset_paths[d], 'w') as f:
                    f.write('\n'.join(names) + '\n')
        logger = open(log_path, 'a' if args.resume else 'w')
        if args.resume:
            logger.write('Resumed: next epoch %d\n' % start_epoch)
        else:
            logger.write('\n'.join(header) + '\n')
            logger.write('Config: %s\n' % config)
            logger.write('Epoch\tDataset\tKappa (val)\tIoU (val)\tF1 (val)\tR (val)\tP (val)%s%s\n'
                         % ('\tPSNR (val)' if args.recon else '', '\tF1 teacher (val)' if args.distill else ''))
        logger.flush()

        cycles = {d: Cycle(loaders[d]['train']) for d in args.datasets}
        for epoch in range(start_epoch, max_epochs):
            stats, lr = train_epoch(args, model, optimizer, cycles, epoch, rounds_per_epoch,
                                    total_rounds, device)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            if epoch == 0:
                continue  # tools/train.py does not validate after epoch 0
            if epoch % args.val_every and epoch != max_epochs - 1:
                continue  # --val-every K: validate (and save) every K epochs and after the last one

            val = {d: evaluate(model, loaders[d]['val'], d, device, recon=args.recon) for d in args.datasets}
            mean_f1 = float(np.mean([val[d][1]['F1'] for d in args.datasets]))
            for d in args.datasets:
                s = val[d][1]
                logger.write('%d\t%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f%s%s\n'
                             % (epoch, d, s['Kappa'], s['IoU'], s['F1'], s['recall'], s['precision'],
                                '\t%.2f' % val[d][2] if args.recon else '',
                                '\t%.4f' % val[d][3]['F1'] if val[d][3] is not None else ''))
            logger.write('%d\tmean F1\t\t\t%.4f\n' % (epoch, mean_f1))
            logger.flush()

            note = ''
            if best_mean <= mean_f1:
                best_mean, best_epoch = mean_f1, epoch
                torch.save(model.state_dict(), best_path)
                note = '  * new best, saved'
            torch.save({'epoch': epoch + 1, 'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(), 'best_mean': best_mean,
                        'best_epoch': best_epoch, 'config': config, 'lr': lr}, ckpt_path)
            have_checkpoint = True

            print('Epoch No. %d:\tmean F1(val) = %.4f\t(best %.4f @ epoch %d)%s'
                  % (epoch, mean_f1, best_mean, best_epoch, note))
            for d in args.datasets:
                print('    %-5s\tTrain Loss = %.4f\tVal Loss = %.4f\t F1(tr) = %.4f\t F1(val) = %.4f%s'
                      % (d, stats[d][0], val[d][0], stats[d][1]['F1'], val[d][1]['F1'],
                         ('\t Recon(tr) = %.4f\t PSNR(val) = %.2f dB' % (stats[d][2], val[d][2])
                          if args.recon else '')
                         + ('\t Side(tr) = %.4f' % stats[d][5] if stats[d][5] is not None else '')
                         + ('\t Head(tr) = %.4f' % stats[d][3] if stats[d][3] is not None else '')
                         + ('\t Teacher(tr) = %.4f\t CE(tr) = %.4f\t MSE(tr) = %.4f\t F1 teacher(val) = %.4f'
                            % (stats[d][4] + (val[d][3]['F1'],)) if stats[d][4] is not None else '')
                         + ('\t Triplet(tr) = %.4f (%.1f%% inside margin)' % (stats[d][6][0], 100 * stats[d][6][1])
                            if stats[d][6] is not None else '')
                         + ('\t Orth(tr) = %.4f' % stats[d][7] if stats[d][7] is not None else '')))
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    except BaseException:  # any error, including running out of GPU memory, and Ctrl+C
        if not have_checkpoint:
            if logger is not None:
                logger.close()
            sys.stdout.flush()
            print('\nThis run stopped before its first checkpoint (saved after epoch 1), so there is nothing '
                  'to resume; ' + remove_unfinished_run(savedir, [log_path, best_path, ckpt_path]
                                                          + list(subset_paths.values()))
                  + ' What stopped it is printed below.', file=sys.stderr)
            sys.stderr.flush()
        raise

    if not os.path.isfile(best_path):
        raise SystemExit('no validated epoch, so no best model (need at least 2 epochs)')
    model.load_state_dict(torch.load(best_path, map_location=device))
    print('\nTesting the best checkpoint: epoch %d, mean val F1 %.4f' % (best_epoch, best_mean))
    test_f1 = []
    for d in args.datasets:
        _, s, psnr, teacher_s = evaluate(model, loaders[d]['test'], d, device, recon=args.recon)
        test_f1.append(s['F1'])
        print('[%s] Test :\t Kappa (te) = %.4f\t IoU (te) = %.4f\t F1 (te) = %.4f\t R (te) = %.4f\t P (te) = %.4f'
              % (d, s['Kappa'], s['IoU'], s['F1'], s['recall'], s['precision']))
        logger.write('Test\t%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n'
                     % (d, s['Kappa'], s['IoU'], s['F1'], s['recall'], s['precision']))
        if args.recon:
            print('[%s] Test reconstruction: PSNR = %.2f dB' % (d, psnr))
            logger.write('Test\t%s\tPSNR\t%.2f\n' % (d, psnr))
        if teacher_s is not None:
            print('[%s] Test teacher map (reconstruction side, training only, not the result):\t F1 = %.4f\t '
                  'IoU = %.4f' % (d, teacher_s['F1'], teacher_s['IoU']))
            logger.write('Test\t%s\tteacher F1\t%.4f\n' % (d, teacher_s['F1']))
    print('Mean test F1 over %s: %.4f' % (', '.join(args.datasets), float(np.mean(test_f1))))
    logger.write('Test\tmean F1\t\t\t%.4f\n' % float(np.mean(test_f1)))
    logger.close()


if __name__ == '__main__':
    main()
