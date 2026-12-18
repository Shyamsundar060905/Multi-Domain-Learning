"""Multi-dataset Mobile-CDNet: one network shared by every dataset, plus
per-dataset parts that can each be switched on:

  domain_bn      every BatchNorm in the encoder (features[0..17]) and in the
                 decoder becomes one BatchNorm per dataset (its own scale,
                 shift and running statistics), each starting as an exact copy
                 of the original (ImageNet) BatchNorm.            51 + 12 layers
  enc_adapters   a residual adapter per dataset on each of the 5 encoder
                 outputs the decoder uses (features[1], [3], [6], [13], [17]).
                 Applied in line: the adapted feature also feeds the next
                 encoder block.                                       5 adapters
  diff_adapters  a residual adapter per dataset on each of the 5 difference
                 maps |date-1 features - date-2 features|.            5 adapters
  dec_adapters   a residual adapter per dataset after each of the decoder's
                 12 conv-BN-ReLU layers.                             12 adapters

Everything else -- every conv weight and the final classifier -- is shared.

Optional second task, ``recon``: a reconstruction decoder rebuilds each input
image from that date's deepest encoder features (features[17], the same
tensor the change path takes its deepest difference from).  It is a side
branch: nothing flows from it into the change path, so the change map is
computed exactly as without it; it only shapes the shared encoder through its
loss, and it is not needed at test time.  Same design as the
bottleneck-reconstruction branch's ReconstructionDecoder (5 stride-2
transposed convs + BatchNorm + ReLU, a 3x3 output conv per date), run once per
date with the same weights.  Its BatchNorms are per dataset when domain_bn is
on.

Optional fusion, ``fusion_stages`` (needs recon), as the bottleneck-
reconstruction branch's reconstruction-change exchange: for each chosen
reconstruction stage k, D_k = |stage-k features of date 1 - of date 2| is
  * concatenated to the input of the change-decoder block at the same size
    (stage 1, 256 ch, 1/16 -> cat4;  2, 128 ch, 1/8 -> cat3;  3, 64 ch,
    1/4 -> cat2); that block's first conv gets the extra input channels,
    with their weights starting at zero, so the untrained change map is
    still BaseNet's;
  * (fusion_heads) fed to its own change head (2x2 up-convs + BN + ReLU to
    full size, then a 1x1 conv; the branch's AuxDecoder) for an extra loss.
With fusion the change map depends on reconstruction stages 1..max(k), so
those are needed at test time too.
``fusion_attention`` (needs fusion_stages) weights D_k before it is
concatenated: one weight per channel and one per pixel, both computed from
the change decoder's features and D_k together (FusionAttention), so the
change decoder decides which parts of the reconstruction side to listen to.
Every weight starts at exactly 1, so it starts as the plain concatenation.
Shared by all datasets; used at test time.  The fusion heads still read the
unweighted D_k.
``fusion_res_attention`` (needs fusion_stages; instead of fusion_attention):
residual attention the other way round.  Per channel and per pixel weights
in (0, 1), computed from the change decoder's features F and D_k together,
stress parts of F: F_att = F + weights x F (ResidualFusionAttention).  The
change-decoder block then reads [F, D_k, F_att] -- the original features,
the reconstruction difference and the attended features -- with its weights
for F_att starting at zero, so the untrained change map is the plain
fusion's.  Those extra weights are added after every other part is made,
so every other starting weight is the plain fusion's too.  Shared by all
datasets; used at test time.
``att_domain`` (needs fusion_attention): domain-aware fusion attention.  The
attention stays shared, but each dataset gets a scale and a shift of its
channel logits and a shift of its pixel logit (AttentionShift: 2 x 448 + 3 =
899 parameters per dataset over stages 1-3), all zero at the start, so it
starts as the shared attention.  Each dataset can then trust different
reconstruction channels.

Adapter orthogonality (--adapter-orth in tools/train_md.py; adds no module):
``adapter_orthogonality`` measures how much one dataset's deepest encoder
adapter overlaps with the other datasets' ones; the loss pushes each
dataset's adapter to correct the features in its own directions.

Optional distillation, ``distill`` (needs recon; instead of fusion): the
change decoder learns from the reconstruction side, during training only.
  * teacher change map: |date-1 - date-2| of the reconstruction decoder's
    last stage (16 ch, full size) -> 1x1 conv -> sigmoid (``teacher_head``);
  * three feature pairs of the same size: the outputs of cat4 / cat3 / cat2
    (32 / 24 / 24 ch at 1/16, 1/8, 1/4), each through its own 1x1 conv
    (``distill_proj``) to the channels of |date-1 - date-2| of
    reconstruction stage 1 / 2 / 3 (256 / 128 / 64 ch).
The losses are in tools/train_md.py.  Nothing flows from these parts into
the change map, so it is computed exactly as without them, and none of them
is needed at test time.

Base-network improvements (each independent, each off by default):

  fuse_sum   the decoder sees [|date-1 - date-2|, date-1 + date-2] at each of
             the 5 levels instead of the difference alone (the sum says what
             is there, the difference that it changed).  The first conv of
             conv2d1..4 and DoubleConv5 gets the extra input channels, their
             weights starting at zero, so the untrained change map is still
             BaseNet's.  Both terms are symmetric, so swapping the dates still
             gives the same output.
  refine     a 1/2-size refinement stage: the 1/2-size difference map (which
             BaseNet only average-pools down to 1/4) and the decoder's last
             1/4-size feature (cat2's output, upsampled x2) -> conv-BN-ReLU
             x 3 -> a 3x3 conv to one channel, ADDED to BaseNet's logit before
             the sigmoid (upsampled x2 to full size; BaseNet's own logit is
             upsampled x4 as before).  That last conv starts at zero, so the
             untrained change map is still BaseNet's.  Its BatchNorms are per
             dataset when domain_bn is on.  Used at test time.
  deep_sup   deep supervision: a 1x1 conv on the outputs of cat4 (1/16) and
             cat3 (1/8), upsampled to full size -> sigmoid, each trained on the
             label (loss in tools/train_md.py).  Training only: nothing flows
             from them into the change map.

Support for the adapter triplet loss (--triplet in tools/train_md.py): it adds
no module and no parameter.  ``adapter_embedding`` gives the unit vector that
loss compares: what one dataset's deepest encoder adapter would ADD to a set
of features (its own dataset's or another's), averaged over the image.  The
features are held fixed and no BatchNorm statistic is updated, so only that
one adapter can be trained by it.  ``return_aux`` hands out the features that
went into that adapter (``adapter_in``).

* With every switch off the network IS models.model.BaseNet: same modules,
  same parameter names, same outputs.
* Every adapter's last 1x1 conv starts at zero, so with switches on the
  untrained network still gives BaseNet's outputs.
* Creating the adapters, the reconstruction decoder, the fusion parts or the
  distillation parts does not change the random-number stream, so every
  switch combination starts from the same shared weights and (same seed,
  same datasets) trains on the same batches in the same order.
tools/check_md.py checks all of this.
"""
import copy
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import BaseNet

# Encoder outputs the decoder uses (the indices MobileNetV2.forward collects)
# and their channels (= the decoder's in_d).
TAPS = (1, 3, 6, 13, 17)
CHANNELS = (16, 24, 32, 96, 320)
PARTS = ('domain_bn', 'enc_adapters', 'diff_adapters', 'dec_adapters')
# How many per-dataset modules each part must create (fail loudly otherwise).
PART_MODULES = {'domain_bn': 63, 'enc_adapters': 5, 'diff_adapters': 5, 'dec_adapters': 12}
# Reconstruction decoder stage widths (as on the bottleneck-reconstruction branch).
RECON_WIDTHS = (256, 128, 64, 32, 16)
# Fusion: reconstruction stage -> change-decoder block at the same size, and
# that block's original input channels (d4+e4, d3+e3, e2+d2+d1).
FUSION_TARGETS = {1: ('cat4', 192), 2: ('cat3', 64), 3: ('cat2', 72)}
# Fusion change-head widths per stage and the prior its output starts at
# (the branch's _RC_HEAD_WIDTHS and prior).
FUSION_HEAD_WIDTHS = {1: (128, 64, 32, 16), 2: (64, 32, 16), 3: (32, 16)}
FUSION_PRIOR = 0.02
# Distillation pairs: (reconstruction stage, change-decoder block whose output is matched,
# that output's channels).  Same sizes: 1/16, 1/8, 1/4.
DISTILL_PAIRS = ((1, 'cat4', 32), (2, 'cat3', 24), (3, 'cat2', 24))
# fuse_sum: the decoder block that first reads each level's difference map (same order as CHANNELS).
SUM_BLOCKS = ('conv2d1', 'conv2d2', 'conv2d3', 'conv2d4', 'DoubleConv5')
# refine: width of the 1/2-size refinement stage; channels of cat2's output (its 1/4-size input).
REFINE_WIDTH = 16
CAT2_CHANNELS = 24
# deep_sup: side heads on the outputs of cat4 (32 ch, 1/16) and cat3 (24 ch, 1/8), and the prior
# their outputs start at (as the fusion heads).
SIDE_CHANNELS = (32, 24)
SIDE_PRIOR = 0.02


class ResidualAdapter(nn.Module):
    """1x1 down -> BN -> ReLU -> 1x1 up (zero-init) -> dropout, added to the input.

    Same design as the adapters of the U-Net multi-domain models.
    """

    def __init__(self, channels, reduction=16, dropout=0.1):
        super(ResidualAdapter, self).__init__()
        bottleneck = max(channels // reduction, 8)
        self.down = nn.Conv2d(channels, bottleneck, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(bottleneck)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Conv2d(bottleneck, channels, kernel_size=1, bias=False)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_normal_(self.down.weight, nonlinearity='relu')
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.dropout(self.up(self.act(self.bn(self.down(x)))))

    def correction(self, x):
        """What the adapter adds to ``x`` at test time: forward(x) - x in eval mode.

        Uses the running BatchNorm statistics and no dropout whatever mode the model is in,
        so it neither updates the statistics nor draws random numbers: another dataset's
        features can be passed through without leaving a trace in this adapter.
        """
        h = F.batch_norm(self.down(x), self.bn.running_mean, self.bn.running_var, self.bn.weight, self.bn.bias,
                         training=False, eps=self.bn.eps)
        return self.up(F.relu(h))


class ReconstructionDecoder(nn.Module):
    """Rebuilds one date's image from that date's deepest encoder features.

    As the bottleneck-reconstruction branch's ReconstructionDecoder: each stage
    is a 2x2 stride-2 transposed conv (no bias) -> BatchNorm -> ReLU, so 5
    stages take 1/32 size back to full size; then a 3x3 conv to RGB, with a
    separate output conv for each date.  PyTorch's default initialisation.
    """

    def __init__(self, in_ch, widths=RECON_WIDTHS, out_channels=3):
        super(ReconstructionDecoder, self).__init__()
        self.ups = nn.ModuleList()
        self.norms = nn.ModuleList()
        ch = in_ch
        for w in widths:
            self.ups.append(nn.ConvTranspose2d(ch, w, kernel_size=2, stride=2, bias=False))
            self.norms.append(nn.BatchNorm2d(w))
            ch = w
        self.act = nn.ReLU(inplace=True)
        self.head_t1 = nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)
        self.head_t2 = nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)

    def stage_features(self, x, n=None):
        """Outputs of the first ``n`` stages (all 5 by default); stage k = result[k-1]."""
        feats = []
        for up, norm in list(zip(self.ups, self.norms))[:n]:
            x = self.act(norm(up(x)))
            feats.append(x)
        return feats

    def forward(self, x, date, return_feats=False):
        """Rebuilt image; with ``return_feats`` also each stage's output (stage k = feats[k-1])."""
        if date not in ('t1', 't2'):
            raise ValueError("date must be 't1' or 't2', got %r" % (date,))
        feats = self.stage_features(x)
        image = (self.head_t1 if date == 't1' else self.head_t2)(feats[-1])
        return (image, feats) if return_feats else image


class FusionHead(nn.Module):
    """Change head on one reconstruction stage's difference D_k.

    The bottleneck-reconstruction branch's AuxDecoder: 2x2 stride-2 up-convs
    (no bias) -> BatchNorm -> ReLU back to full size, then a 1x1 conv; that
    last conv starts with weights N(0, 0.01) and bias log(p / (1 - p)),
    p = 0.02, as there.  Returns probabilities (sigmoid), like the main output.
    """

    def __init__(self, in_ch, widths):
        super(FusionHead, self).__init__()
        self.ups = nn.ModuleList()
        self.norms = nn.ModuleList()
        ch = in_ch
        for w in widths:
            self.ups.append(nn.ConvTranspose2d(ch, w, kernel_size=2, stride=2, bias=False))
            self.norms.append(nn.BatchNorm2d(w))
            ch = w
        self.act = nn.ReLU(inplace=True)
        self.classifier = nn.Conv2d(ch, 1, kernel_size=1)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.constant_(self.classifier.bias, math.log(FUSION_PRIOR / (1.0 - FUSION_PRIOR)))

    def forward(self, x):
        for up, norm in zip(self.ups, self.norms):
            x = self.act(norm(up(x)))
        return torch.sigmoid(self.classifier(x))


class AttentionShift(nn.Module):
    """One dataset's adjustment of a FusionAttention (``att_domain``): channel logit x (1 + gamma)
    + beta, pixel logit + bias.  All zero at the start, i.e. the shared attention unchanged."""

    def __init__(self, channels):
        super(AttentionShift, self).__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, 1, 1, 1))

    def shift(self, by_channel, by_pixel):
        return by_channel * (1 + self.gamma) + self.beta, by_pixel + self.bias


class FusionAttention(nn.Module):
    """Weights one reconstruction difference D_k before it joins the change decoder.

    channel: [mean of the change features, mean of D_k, max of D_k] over the image -> 1x1 conv
             -> ReLU -> 1x1 conv: one weight per channel of D_k (which channels matter);
    spatial: [mean, max over channels of the change features and of D_k] -> 7x7 conv: one
             weight per pixel (where to trust D_k).
    Both end in 2 x sigmoid, so weights lie in (0, 2); the last convs start at zero, so every
    weight starts at exactly 1 and the module starts by returning D_k unchanged.
    ``datasets`` (att_domain): each dataset also gets an AttentionShift of both logits before the
    sigmoid, all zero at the start (``domain``, a PerDataset; the model sets its active dataset).
    """

    def __init__(self, change_channels, recon_channels, reduction=16, datasets=None):
        super(FusionAttention, self).__init__()
        hidden = max(recon_channels // reduction, 8)
        self.channel = nn.Sequential(
            nn.Conv2d(change_channels + 2 * recon_channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, recon_channels, kernel_size=1))
        self.spatial = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        for last in (self.channel[2], self.spatial):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.domain = None
        if datasets:
            self.domain = PerDataset(OrderedDict((d, AttentionShift(recon_channels)) for d in datasets))

    def weights(self, change, diff):
        """(N x C x 1 x 1 channel weights, N x 1 x H x W spatial weights) for ``diff``."""
        pooled = torch.cat([F.adaptive_avg_pool2d(change, 1), F.adaptive_avg_pool2d(diff, 1),
                            F.adaptive_max_pool2d(diff, 1)], dim=1)
        maps = torch.cat([change.mean(dim=1, keepdim=True), change.max(dim=1, keepdim=True)[0],
                          diff.mean(dim=1, keepdim=True), diff.max(dim=1, keepdim=True)[0]], dim=1)
        by_channel, by_pixel = self.channel(pooled), self.spatial(maps)
        if self.domain is not None:
            if self.domain.active is None:
                raise RuntimeError('domain-aware attention used before a dataset was set')
            by_channel, by_pixel = self.domain.per_dataset[self.domain.active].shift(by_channel, by_pixel)
        return 2 * torch.sigmoid(by_channel), 2 * torch.sigmoid(by_pixel)

    def forward(self, change, diff):
        by_channel, by_pixel = self.weights(change, diff)
        return diff * by_channel * by_pixel


class ResidualFusionAttention(nn.Module):
    """Residual attention from the reconstruction side onto the change decoder's features F.

    channel: [mean of F, mean of D_k, max of D_k] over the image -> 1x1 conv -> ReLU -> 1x1 conv
             -> sigmoid: one weight per channel of F (which change features to stress);
    spatial: [mean, max over channels of F and of D_k] -> 7x7 conv -> sigmoid: one weight per
             pixel (where to stress them).
    Output F_att = F + (channel weight x pixel weight) x F: residual, so F is never lost, only
    stressed (factors between 1 and 2).  The change-decoder block then reads [F, D_k, F_att];
    its weights for F_att start at zero, so the untrained change map is the plain fusion's.
    """

    def __init__(self, change_channels, recon_channels, reduction=16):
        super(ResidualFusionAttention, self).__init__()
        hidden = max(change_channels // reduction, 8)
        self.channel = nn.Sequential(
            nn.Conv2d(change_channels + 2 * recon_channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, change_channels, kernel_size=1))
        self.spatial = nn.Conv2d(4, 1, kernel_size=7, padding=3)

    def weights(self, change, diff):
        """(N x C x 1 x 1 channel weights, N x 1 x H x W spatial weights) for ``change``, in (0, 1)."""
        pooled = torch.cat([F.adaptive_avg_pool2d(change, 1), F.adaptive_avg_pool2d(diff, 1),
                            F.adaptive_max_pool2d(diff, 1)], dim=1)
        maps = torch.cat([change.mean(dim=1, keepdim=True), change.max(dim=1, keepdim=True)[0],
                          diff.mean(dim=1, keepdim=True), diff.max(dim=1, keepdim=True)[0]], dim=1)
        return torch.sigmoid(self.channel(pooled)), torch.sigmoid(self.spatial(maps))

    def forward(self, change, diff):
        by_channel, by_pixel = self.weights(change, diff)
        return change + change * by_channel * by_pixel


class Refine(nn.Module):
    """1/2-size refinement stage (``refine``): returns a 1-channel logit at 1/2 size.

    skip: the 1/2-size difference map -> 3x3 conv -> BN -> ReLU (REFINE_WIDTH ch);
    fuse: [cat2's output upsampled x2, skip] -> (3x3 conv -> BN -> ReLU) x 2;
    cls:  3x3 conv to 1 channel, weights and bias starting at zero (so it adds nothing at first).
    """

    def __init__(self, c1_channels, s2_channels=CAT2_CHANNELS, width=REFINE_WIDTH):
        super(Refine, self).__init__()
        self.skip = nn.Sequential(
            nn.Conv2d(c1_channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(s2_channels + width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True))
        self.cls = nn.Conv2d(width, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.cls.weight)
        nn.init.zeros_(self.cls.bias)

    def forward(self, c1, s2):
        up = F.interpolate(s2, size=c1.shape[-2:], mode='bilinear')
        return self.cls(self.fuse(torch.cat([up, self.skip(c1)], dim=1)))


def _widen_first_conv(seq, old_in, extra):
    """Give the first conv of ``seq`` ``extra`` more input channels, their weights at zero."""
    old = seq[0]
    if not isinstance(old, nn.Conv2d) or old.in_channels != old_in:
        raise RuntimeError('expected a Conv2d with %d input channels first, found %r' % (old_in, old))
    new = nn.Conv2d(old_in + extra, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old_in].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    seq[0] = new
    return extra * old.out_channels * old.kernel_size[0] * old.kernel_size[1]


class PerDataset(nn.Module):
    """One copy of a module per dataset; runs the active dataset's copy.

    MultiDatasetNet.forward sets the active dataset before anything runs, so
    these can sit inside the original nn.Sequential blocks.
    """

    def __init__(self, copies):
        super(PerDataset, self).__init__()
        self.per_dataset = nn.ModuleDict(copies)
        self.active = None

    def forward(self, x):
        if self.active is None:
            raise RuntimeError('PerDataset module used before a dataset was set')
        return self.per_dataset[self.active](x)


def _adapter(channels, datasets, reduction, dropout):
    return PerDataset(OrderedDict(
        (d, ResidualAdapter(channels, reduction, dropout)) for d in datasets))


def _per_dataset_batchnorms(module, datasets):
    """Replace every BatchNorm2d under ``module`` by per-dataset copies of it."""
    made = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            pd = PerDataset(OrderedDict((d, copy.deepcopy(child)) for d in datasets))
            setattr(module, name, pd)
            made.append(pd)
        else:
            made += _per_dataset_batchnorms(child, datasets)
    return made


def _with_adapters(seq, datasets, reduction, dropout):
    """Copy of a conv-BN-ReLU nn.Sequential with a per-dataset adapter after each ReLU."""
    layers, made, out_ch = [], [], None
    for layer in seq.children():
        layers.append(layer)
        if isinstance(layer, nn.Conv2d):
            out_ch = layer.out_channels
        elif isinstance(layer, nn.ReLU):
            ad = _adapter(out_ch, datasets, reduction, dropout)
            layers.append(ad)
            made.append(ad)
    return nn.Sequential(*layers), made


class MultiDatasetNet(nn.Module):
    """Mobile-CDNet (models.model.BaseNet) with optional per-dataset parts.

    ``base``: a BaseNet to build from (its encoder and decoder modules are
    taken over and modified); by default a new BaseNet(3, 1) is made, exactly
    as tools/train.py does.
    """

    def __init__(self, datasets, domain_bn=False, enc_adapters=False, diff_adapters=False,
                 dec_adapters=False, adapter_reduction=16, adapter_dropout=0.1, base=None,
                 recon=False, fusion_stages=(), fusion_heads=True, distill=False,
                 fuse_sum=False, refine=False, deep_sup=False, fusion_attention=False,
                 fusion_res_attention=False, att_domain=False):
        super(MultiDatasetNet, self).__init__()
        datasets = list(datasets)
        if not datasets or len(set(datasets)) != len(datasets):
            raise ValueError('datasets must be distinct names, got %r' % (datasets,))
        fusion_stages = tuple(sorted(set(int(k) for k in fusion_stages)))
        if fusion_stages and not recon:
            raise ValueError('fusion needs the reconstruction decoder (recon=True)')
        if distill and not recon:
            raise ValueError('distillation needs the reconstruction decoder (recon=True)')
        if distill and fusion_stages:
            raise ValueError('distillation replaces fusion; use one or the other')
        if not set(fusion_stages) <= set(FUSION_TARGETS):
            raise ValueError('fusion stages must be among 1, 2, 3; got %s' % (fusion_stages,))
        if fusion_attention and not fusion_stages:
            raise ValueError('fusion attention needs at least one fusion stage')
        if fusion_res_attention and not fusion_stages:
            raise ValueError('residual fusion attention needs at least one fusion stage')
        if fusion_attention and fusion_res_attention:
            raise ValueError('use either fusion attention or residual fusion attention, not both')
        if att_domain and not fusion_attention:
            raise ValueError('domain-aware attention (att_domain) needs fusion_attention')
        self.datasets = datasets
        if base is None:
            base = BaseNet(3, 1)
        self.backbone = base.backbone      # MobileNetV2, ImageNet weights
        self.swa = base.swa                # NeighborFeatureAggregation decoder
        if tuple(self.swa.in_d) != CHANNELS:
            raise ValueError('decoder channels %s, expected %s' % (self.swa.in_d, CHANNELS))

        self.enc_adapters = None
        self.diff_adapters = None
        self.parts = OrderedDict((p, []) for p in PARTS)
        r, p = adapter_reduction, adapter_dropout

        if domain_bn:
            for i in range(TAPS[-1] + 1):  # features[18] is never used
                self.parts['domain_bn'] += _per_dataset_batchnorms(self.backbone.features[i], datasets)
            self.parts['domain_bn'] += _per_dataset_batchnorms(self.swa, datasets)

        rng = torch.get_rng_state()
        if enc_adapters:
            self.enc_adapters = nn.ModuleList([_adapter(c, datasets, r, p) for c in CHANNELS])
            self.parts['enc_adapters'] = list(self.enc_adapters)
        if diff_adapters:
            self.diff_adapters = nn.ModuleList([_adapter(c, datasets, r, p) for c in CHANNELS])
            self.parts['diff_adapters'] = list(self.diff_adapters)
        if dec_adapters:
            for name in ('conv2d1', 'conv2d2', 'conv2d3', 'conv2d4'):
                seq, made = _with_adapters(getattr(self.swa, name), datasets, r, p)
                setattr(self.swa, name, seq)
                self.parts['dec_adapters'] += made
            for name in ('DoubleConv5', 'cat4', 'cat3', 'cat2'):
                block = getattr(self.swa, name)
                block.double_conv, made = _with_adapters(block.double_conv, datasets, r, p)
                self.parts['dec_adapters'] += made
        # fuse_sum: each level's first decoder conv also reads date-1 + date-2 (new weights at zero).
        self.fuse_sum = bool(fuse_sum)
        self.sum_widened = 0
        if self.fuse_sum:
            for name, ch in zip(SUM_BLOCKS, CHANNELS):
                block = getattr(self.swa, name)
                seq = block.double_conv if name == 'DoubleConv5' else block
                self.sum_widened += _widen_first_conv(seq, ch, ch)
        self.recon = None
        self.recon_bn = []
        if recon:
            # Same starting decoder whichever adapters are on.
            torch.set_rng_state(rng)
            self.recon = ReconstructionDecoder(CHANNELS[-1])
            if domain_bn:
                self.recon_bn = _per_dataset_batchnorms(self.recon, datasets)
                if len(self.recon_bn) != len(RECON_WIDTHS):
                    raise RuntimeError('reconstruction decoder: made %d per-dataset BatchNorms, expected %d'
                                       % (len(self.recon_bn), len(RECON_WIDTHS)))
        # Fusion (made after the reconstruction decoder, so that decoder starts the same with or without it).
        self.fusion_stages = fusion_stages
        self.fusion_widened = OrderedDict()   # stage -> extra change-decoder weights
        self.fusion_heads = None
        self.fusion_bn = []
        for k in fusion_stages:
            block, old_in = FUSION_TARGETS[k]
            self.fusion_widened[k] = _widen_first_conv(getattr(self.swa, block).double_conv, old_in,
                                                       RECON_WIDTHS[k - 1])
        if fusion_stages and fusion_heads:
            self.fusion_heads = nn.ModuleDict(OrderedDict(
                (str(k), FusionHead(RECON_WIDTHS[k - 1], FUSION_HEAD_WIDTHS[k])) for k in fusion_stages))
            if domain_bn:
                self.fusion_bn = _per_dataset_batchnorms(self.fusion_heads, datasets)
        # Distillation (made after the reconstruction decoder, so that decoder starts the same with or
        # without it; never together with fusion).  No BatchNorms, so nothing in it is per dataset.
        self.teacher_head = None
        self.distill_proj = None
        if distill:
            self.teacher_head = nn.Conv2d(RECON_WIDTHS[-1], 1, kernel_size=1)
            nn.init.normal_(self.teacher_head.weight, std=0.01)      # as the fusion heads' classifier
            nn.init.constant_(self.teacher_head.bias, math.log(FUSION_PRIOR / (1.0 - FUSION_PRIOR)))
            self.distill_proj = nn.ModuleList([nn.Conv2d(ch, RECON_WIDTHS[k - 1], kernel_size=1)
                                               for k, _, ch in DISTILL_PAIRS])
        # Refinement stage and deep-supervision heads: each made from the same random state, so
        # they start the same whichever other parts are on.
        self.refine = None
        self.refine_bn = []
        if refine:
            torch.set_rng_state(rng)
            self.refine = Refine(CHANNELS[0] * (2 if self.fuse_sum else 1))
            if domain_bn:
                self.refine_bn = _per_dataset_batchnorms(self.refine, datasets)
                if len(self.refine_bn) != 3:
                    raise RuntimeError('refinement stage: made %d per-dataset BatchNorms, expected 3'
                                       % len(self.refine_bn))
        self.side_heads = None
        if deep_sup:
            torch.set_rng_state(rng)
            self.side_heads = nn.ModuleList([nn.Conv2d(ch, 1, kernel_size=1) for ch in SIDE_CHANNELS])
            for head in self.side_heads:
                nn.init.normal_(head.weight, std=0.01)
                nn.init.constant_(head.bias, math.log(SIDE_PRIOR / (1.0 - SIDE_PRIOR)))
        # Attention on the fused reconstruction differences: one module per fusion stage, no BatchNorm.
        # att_domain adds only zero tensors, so the shared attention starts the same with or without it.
        self.fusion_attention = None
        self.att_domain = []
        if fusion_attention:
            torch.set_rng_state(rng)
            self.fusion_attention = nn.ModuleDict(OrderedDict(
                (str(k), FusionAttention(FUSION_TARGETS[k][1], RECON_WIDTHS[k - 1],
                                         datasets=datasets if att_domain else None)) for k in fusion_stages))
            if att_domain:
                self.att_domain = [fa.domain for fa in self.fusion_attention.values()]
        # Residual attention: made last, from the saved random state, so every other part starts as in
        # the plain fusion model.  Each fused block's first conv gets F_att's channels after D_k's,
        # weights at zero (so the untrained change map is the plain fusion's).
        self.fusion_res_attention = None
        self.res_attention_widened = OrderedDict()   # stage -> extra change-decoder weights for F_att
        if fusion_res_attention:
            torch.set_rng_state(rng)
            self.fusion_res_attention = nn.ModuleDict(OrderedDict(
                (str(k), ResidualFusionAttention(FUSION_TARGETS[k][1], RECON_WIDTHS[k - 1]))
                for k in fusion_stages))
            for k in fusion_stages:
                block, old_in = FUSION_TARGETS[k]
                self.res_attention_widened[k] = _widen_first_conv(
                    getattr(self.swa, block).double_conv, old_in + RECON_WIDTHS[k - 1], old_in)
        torch.set_rng_state(rng)

        on = {'domain_bn': domain_bn, 'enc_adapters': enc_adapters,
              'diff_adapters': diff_adapters, 'dec_adapters': dec_adapters}
        for part, mods in self.parts.items():
            want = PART_MODULES[part] if on[part] else 0
            if len(mods) != want:
                raise RuntimeError('%s: made %d per-dataset modules, expected %d'
                                   % (part, len(mods), want))
        self.switches = on
        self._per_dataset = ([m for mods in self.parts.values() for m in mods] + self.recon_bn + self.fusion_bn
                             + self.refine_bn + self.att_domain)

    # ------------------------------------------------------------------
    def set_dataset(self, dataset):
        if dataset not in self.datasets:
            raise ValueError('unknown dataset %r; this model has %s' % (dataset, self.datasets))
        for m in self._per_dataset:
            m.active = dataset

    def encode(self, x, adapter_in=None):
        """MobileNetV2.forward, with the encoder adapters applied at the 5 outputs.

        ``adapter_in``: a list that gets the features entering the deepest encoder adapter
        (nothing is added without encoder adapters).
        """
        feats = []
        for idx, layer in enumerate(self.backbone.features):
            if idx > TAPS[-1]:
                break  # features[18] runs in MobileNetV2.forward but its output is never used
            x = layer(x)
            if idx in TAPS:
                if self.enc_adapters is not None:
                    if adapter_in is not None and idx == TAPS[-1]:
                        adapter_in.append(x)
                    x = self.enc_adapters[TAPS.index(idx)](x)
                feats.append(x)
        return feats

    def adapter_orthogonality(self, dataset):
        """Overlap between ``dataset``'s deepest encoder adapter and the other datasets' ones
        (--adapter-orth): the directions an adapter can ADD to the features are the columns of its
        up-projection U (320 x b); with unit columns, overlap = mean over the other datasets of
        ||U_d^T U_o||_F^2 / b^2, the mean squared cosine between any direction of d and any of o.
        0 = orthogonal; about 1/320 for random directions; 1 = all the same direction.  The other
        datasets' U are held fixed, so only ``dataset``'s adapter is trained by it.  Columns
        shorter than 1e-3 are not scaled up (the adapters start at zero)."""
        if self.enc_adapters is None or len(self.datasets) < 2:
            raise RuntimeError('adapter_orthogonality needs enc_adapters and at least 2 datasets')
        per = self.enc_adapters[-1].per_dataset

        def unit_columns(d):
            return F.normalize(per[d].up.weight.flatten(1), dim=0, eps=1e-3)

        own = unit_columns(dataset)
        terms = [(own.t() @ unit_columns(o).detach()).pow(2).mean()
                 for o in self.datasets if o != dataset]
        return torch.stack(terms).mean()

    def adapter_embedding(self, x, dataset):
        """Unit vectors (N x 320) for the triplet loss: what ``dataset``'s deepest encoder adapter
        would add to the features ``x`` (as collected by encode's ``adapter_in``), averaged over
        each image.  ``x`` is detached: gradients reach that one adapter and nothing else."""
        if self.enc_adapters is None:
            raise RuntimeError('adapter_embedding needs a model built with enc_adapters=True')
        added = self.enc_adapters[-1].per_dataset[dataset].correction(x.detach())
        return F.normalize(added.mean(dim=(2, 3)), dim=1, eps=1e-6)

    def decode(self, c, fused=None, return_feats=False):
        """NeighborFeatureAggregation.forward, starting from the difference maps.

        ``fused``: {stage: D_k} from fusion, appended (last) to the input of
        cat4 / cat3 / cat2 for stage 1 / 2 / 3; empty or None = the original.
        With fusion_attention each D_k is weighted first; with
        fusion_res_attention the block reads [F, D_k, F + weights x F] (F: its own inputs).
        ``return_feats``: also return the outputs of cat4, cat3 and cat2
        (for distillation).
        """
        fused = fused or {}
        s = self.swa

        def cat(parts, stage):
            if stage in fused:
                if fused[stage].shape[-2:] != parts[0].shape[-2:]:
                    raise ValueError('fusion stage %d is %s, its change-decoder block is %s'
                                     % (stage, tuple(fused[stage].shape[-2:]), tuple(parts[0].shape[-2:])))
                diff = fused[stage]
                if self.fusion_attention is not None:
                    diff = self.fusion_attention[str(stage)](torch.cat(parts, dim=1), diff)
                if self.fusion_res_attention is not None:   # [F, D_k, F_att]
                    attended = self.fusion_res_attention[str(stage)](torch.cat(parts, dim=1), diff)
                    parts = parts + [diff, attended]
                else:
                    parts = parts + [diff]
            return torch.cat(parts, dim=1)

        c1, c2, c3, c4, c5 = c
        d1 = s.conv2d1(s.downsample(c1))
        d2 = s.conv2d2(c2)
        d3 = s.conv2d3(c3)
        d4 = s.conv2d4(c4)
        d5 = s.DoubleConv5(c5)
        e4 = F.interpolate(d5, scale_factor=(2, 2), mode='bilinear')
        f4 = s.cat4(cat([d4, e4], 1))
        e3 = F.interpolate(f4, scale_factor=(2, 2), mode='bilinear')
        f3 = s.cat3(cat([d3, e3], 2))
        e2 = F.interpolate(f3, scale_factor=(2, 2), mode='bilinear')
        s2 = s.cat2(cat([e2, d2, d1], 3))
        out = s.cls(s2)
        return (out, [f4, f3, s2]) if return_feats else out

    def forward(self, x1, x2, dataset, return_aux=False):
        """Change probability map; with ``return_aux`` (needs recon, deep_sup or enc_adapters) also
        {'recon': (T1', T2') or None, 'heads': {stage: fusion-head probability map},
         'distill': None, or {'teacher_map': teacher change probability map,
                              'pairs': [(projected change-decoder feature,
                                         reconstruction difference), ...]},
         'side': [] or the deep-supervision probability maps (cat4, cat3) at full size,
         'adapter_in': None or (date 1, date 2) features entering the deepest encoder adapter}.

        Without fusion the reconstruction decoder only reads each date's
        deepest features and is run only for ``return_aux``.  With fusion the
        change map uses its stage differences, so its stages up to the last
        fused one always run; the later stages and the RGB outputs still run
        only for ``return_aux`` (training, PSNR), so plain inference does not
        pay for them.  (The decoder draws no random numbers, so where it runs
        does not change dropout.)
        """
        self.set_dataset(dataset)
        adapter_in = []
        f1 = self.encode(x1, adapter_in)
        f2 = self.encode(x2, adapter_in)
        c = [torch.abs(a - b) for a, b in zip(f1, f2)]
        if self.diff_adapters is not None:
            c = [ad(ci) for ad, ci in zip(self.diff_adapters, c)]
        if self.fuse_sum:
            c = [torch.cat([ci, a + b], dim=1) for ci, a, b in zip(c, f1, f2)]
        if return_aux and self.recon is None and self.side_heads is None and self.enc_adapters is None:
            raise RuntimeError('return_aux=True needs a model built with recon=True, deep_sup=True or '
                               'enc_adapters=True')
        recons, fused, heads = None, {}, OrderedDict()
        if self.recon is not None and (return_aux or self.fusion_stages):
            if return_aux:
                r1, s1 = self.recon(f1[-1], 't1', return_feats=True)
                r2, s2 = self.recon(f2[-1], 't2', return_feats=True)
                recons = (r1, r2)
            else:  # the change map alone: only the stages up to the last fused one
                last = max(self.fusion_stages)
                s1 = self.recon.stage_features(f1[-1], last)
                s2 = self.recon.stage_features(f2[-1], last)
            fused = {k: torch.abs(s1[k - 1] - s2[k - 1]) for k in self.fusion_stages}
            if return_aux and self.fusion_heads is not None:
                heads = OrderedDict((k, self.fusion_heads[str(k)](fused[k])) for k in self.fusion_stages)
        kd = return_aux and self.teacher_head is not None
        logit, cd_feats = self.decode(c, fused, return_feats=True)   # cd_feats: outputs of cat4, cat3, cat2
        logit = F.interpolate(logit, scale_factor=(4, 4), mode='bilinear')
        if self.refine is not None:
            logit = logit + F.interpolate(self.refine(c[0], cd_feats[2]), scale_factor=(2, 2), mode='bilinear')
        mask = torch.sigmoid(logit)
        if not return_aux:
            return mask
        distill = None
        if kd:  # s1, s2: both dates' reconstruction stage features (computed above for return_aux)
            distill = {
                'teacher_map': torch.sigmoid(self.teacher_head(torch.abs(s1[-1] - s2[-1]))),
                'pairs': [(proj(feat), torch.abs(s1[k - 1] - s2[k - 1]))
                          for (k, _, _), proj, feat in zip(DISTILL_PAIRS, self.distill_proj, cd_feats)]}
        side = []
        if self.side_heads is not None:
            side = [torch.sigmoid(F.interpolate(head(feat), size=mask.shape[-2:], mode='bilinear'))
                    for head, feat in zip(self.side_heads, cd_feats[:2])]
        return mask, {'recon': recons, 'heads': heads, 'distill': distill, 'side': side,
                      'adapter_in': tuple(adapter_in) if adapter_in else None}

    # ------------------------------------------------------------------
    def dataset_parameters(self, dataset):
        """Parameters that belong to ``dataset`` only."""
        return [q for m in self._per_dataset for q in m.per_dataset[dataset].parameters()]

    def shared_parameters(self):
        own = {id(q) for d in self.datasets for q in self.dataset_parameters(d)}
        return [q for q in self.parameters() if id(q) not in own]

    def part_sizes(self, dataset=None):
        """Parameters of one dataset in each per-dataset part (plus 'recon_bn' with recon)."""
        d = self.datasets[0] if dataset is None else dataset
        groups = list(self.parts.items())
        if self.recon is not None:
            groups.append(('recon_bn', self.recon_bn))
        if self.fusion_heads is not None:
            groups.append(('fusion_bn', self.fusion_bn))
        if self.refine is not None:
            groups.append(('refine_bn', self.refine_bn))
        if self.att_domain:
            groups.append(('att_domain', self.att_domain))
        return OrderedDict((part, sum(q.numel() for m in mods for q in m.per_dataset[d].parameters()))
                           for part, mods in groups)

    def refine_parameter_count(self):
        """All refinement-stage parameters (every dataset's BatchNorm copies included)."""
        return 0 if self.refine is None else sum(q.numel() for q in self.refine.parameters())

    def side_head_parameter_count(self):
        return 0 if self.side_heads is None else sum(q.numel() for q in self.side_heads.parameters())

    def recon_parameter_count(self):
        """All reconstruction-decoder parameters (every dataset's BatchNorm copies included)."""
        return 0 if self.recon is None else sum(q.numel() for q in self.recon.parameters())

    def fusion_head_parameter_count(self):
        return 0 if self.fusion_heads is None else sum(q.numel() for q in self.fusion_heads.parameters())

    def fusion_attention_parameter_count(self):
        return 0 if self.fusion_attention is None else sum(q.numel() for q in self.fusion_attention.parameters())

    def res_attention_parameter_count(self):
        """Residual-attention modules plus the change-decoder weights that read F_att."""
        if self.fusion_res_attention is None:
            return 0
        return (sum(q.numel() for q in self.fusion_res_attention.parameters())
                + sum(self.res_attention_widened.values()))

    def distill_parameter_count(self):
        """Teacher head + the three projections (0 without distillation)."""
        if self.teacher_head is None:
            return 0
        return sum(q.numel() for m in (self.teacher_head, self.distill_proj) for q in m.parameters())

    def training_only_parameters(self):
        """Parameters the change map never uses (they only serve the training losses):
        the reconstruction stages after the last fusion stage, the two RGB output
        convs, the fusion heads and the distillation parts; without fusion, the whole
        reconstruction decoder; and the deep-supervision heads."""
        mods = []
        if self.recon is not None:
            k = max(self.fusion_stages) if self.fusion_stages else 0
            mods += list(self.recon.ups)[k:] + list(self.recon.norms)[k:] + [self.recon.head_t1, self.recon.head_t2]
            if self.fusion_heads is not None:
                mods.append(self.fusion_heads)
            if self.teacher_head is not None:
                mods += [self.teacher_head, self.distill_proj]
        if self.side_heads is not None:
            mods.append(self.side_heads)
        return [q for m in mods for q in m.parameters()]
