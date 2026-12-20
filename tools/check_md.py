"""Checks for the multi-dataset Mobile-CDNet before any training.  Run on the
DGX (MobileCDNet env) from the repository root; it runs on the CPU and takes
about a minute:

    python tools/check_md.py

1. ImageNet weights: every MobileNetV2 tensor gets an ImageNet value (only
   the unused 1000-class classifier is left over) and BaseNet's encoder holds
   exactly those values.
2. All switches off: same parameter names and count as BaseNet, same output.
3. Per-dataset BatchNorms are exact copies of the originals; with every
   switch on, the untrained network still gives BaseNet's output (each
   adapter starts as the identity); turning parts on does not change the
   shared starting weights or the random stream (so the same batches).
4. Parameters per dataset for each part, and in total.
5. A training step on WHU leaves every LEVIR and SYSU parameter and
   BatchNorm statistic unchanged and trains all of WHU's adapters.  Also shows
   that plain zero_grad() would NOT leave them unchanged.
6. Swapping date 1 and date 2 gives the same output.
7. Reconstruction task: the change map is exactly BaseNet's with the
   reconstruction decoder added (the change path is untouched), every other
   weight and the random stream are unchanged, the reconstruction loss reaches
   the encoder but not the change decoder (and the change loss does not reach
   the reconstruction decoder), parameter counts, per-dataset isolation, and
   the PSNR helper exactly inverts the input normalisation.
8. Fusion: the widened change-decoder conv keeps its original weights and
   starts the new ones at zero (untrained change map = BaseNet's), nothing
   else changes, parameter counts, the change map alone does not run the
   training-only parts, which losses reach which parts, the date-swap
   symmetry, stages 1-3 with every part on, per-dataset isolation, and fusion
   without reconstruction is refused.
9. Distillation: the change map is exactly BaseNet's (the change path is
   untouched), every other weight and the random stream are unchanged,
   parameter counts (all training only), output shapes, the change map alone
   runs none of the reconstruction side, the CE and MSE losses train the
   change side only and the teacher loss the reconstruction side only,
   per-dataset isolation, date-swap symmetry, and distillation without
   reconstruction or together with fusion is refused.
10. Base-network improvements (--fuse-sum, --refine, --deep-sup): each
   starts as a no-op (untrained change map = BaseNet's), the random stream
   and every other starting weight are unchanged, parameter counts, the
   deep-supervision heads are training only, which losses reach which
   parts, per-dataset isolation, date-swap symmetry; the rotation keeps
   image and label aligned and the colour jitter treats the dates separately
   and never touches the label.
11. Adapter triplet loss (--triplet): the change map is unchanged, the
   compared vector is what the adapter adds at test time, the loss equals a
   plain loop over all triplets, it trains the step's own deepest encoder
   adapter and nothing else, leaves BatchNorm statistics and the random
   stream alone, waits until another dataset has been seen, and goes down
   when trained.
12. Fusion attention (--fusion-attention): starts exactly as the plain
   concatenation, every other weight and the random stream are unchanged,
   parameter counts, the weights depend on the change features and the
   difference, all stages get gradient, date-swap symmetry, per-dataset
   isolation, and attention without fusion is refused.
12b. Residual fusion attention (--fusion-res-attention): every other weight
   and the random stream are unchanged, the fused blocks keep their weights
   and read F_att with weights at zero (so a trained plain fusion model gives
   the same change map), parameter counts, all stages get gradient, output
   = F + weights x F, date-swap symmetry, per-dataset isolation, refusals.
12c. Domain-aware attention (--att-domain): only zero per-dataset shifts are
   added (same change map as the shared attention), parameter counts, each
   dataset trains only its own shifts and gets its own weights, refusals.
12d. Adapter orthogonality (--adapter-orth): 0 at the start, equals a by-hand
   computation, trains only the step's own deepest encoder adapter, and
   goes down when trained.
13. tools/train_md.py end to end on tiny synthetic data: two datasets with
   every part on, a refused re-run, --resume, one dataset with every part
   off, one dataset with --recon, one with --recon and fusion at stage 2,
   one with --recon and --distill, and one with every base-network
   improvement; the experiment header at the start says what is on and the
   parameter counts.  A new run that stops before its first checkpoint (simulated out
   of GPU memory, Ctrl+C) removes its run folder so the same command runs
   again; one that stops later, or a resumed one, keeps it and resumes; a
   file the script did not write is never deleted.  tools/eval_md.py
   rebuilds a finished run and its 'standard' score equals train_md.py's
   test F1 (old and new runs), with test-time flips and a val threshold.
   A run with --triplet, and tools/triplet_stats.py on it and on an older run.
   A run with --fusion-attention, rebuilt by tools/eval_md.py.
   A run with --fusion-res-attention, resumed and rebuilt by tools/eval_md.py.
   A two-dataset run with --att-domain and --adapter-orth, resumed and rebuilt.
   A two-dataset run with --train-fraction 0.5 (subset size, the subset files,
   the random streams untouched, resume, eval_md.py, refusals), nested
   subsets, and the same with --val-every 2.
"""
import contextlib
import copy
import io
import os
import random
import re
import shutil
import sys
import tempfile

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
for path in (TOOLS, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import cv2  # noqa: E402
from torch.hub import load_state_dict_from_url  # noqa: E402

from models.MobileNetV2 import MobileNetV2, model_urls  # noqa: E402
from models.model import BaseNet  # noqa: E402
from models.model_md import MultiDatasetNet  # noqa: E402
import eval_md  # noqa: E402
import train_md  # noqa: E402
import triplet_stats  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(('  PASS  ' if cond else '  FAIL  ') + msg)
    ok = ok and bool(cond)


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def count(m):
    return sum(q.numel() for q in m.parameters())


DS = ['LEVIR', 'WHU', 'SYSU']
ALL_ON = dict(domain_bn=True, enc_adapters=True, diff_adapters=True, dec_adapters=True)
torch.manual_seed(0)
x1 = torch.randn(2, 3, 64, 64)
x2 = torch.randn(2, 3, 64, 64)
target = (torch.rand(2, 1, 64, 64) > 0.8).float()


def max_diff(a, b):
    return (a - b).abs().max().item()


def same_output(model, base, dataset, mode):
    m, b = copy.deepcopy(model), copy.deepcopy(base)
    getattr(m, mode)()
    getattr(b, mode)()
    with torch.no_grad():
        return max_diff(m(x1, x2, dataset), b(x1, x2))


print('=== 1. ImageNet weights ===')
sd = load_state_dict_from_url(model_urls['mobilenet_v2'], progress=False)
res = MobileNetV2().load_state_dict(sd, strict=False)
missing = [k for k in res.missing_keys if not k.endswith('num_batches_tracked')]
check(not missing, 'every MobileNetV2 weight has an ImageNet value (missing: %s)' % missing[:5])
check(bool(res.unexpected_keys) and all(k.startswith('classifier.') for k in res.unexpected_keys),
      'only the unused classifier is left over: %s' % res.unexpected_keys)
torch.manual_seed(0)
base = quiet(BaseNet, 3, 1)
bsd = base.backbone.state_dict()
keys = [k for k in bsd if not k.endswith('num_batches_tracked')]
check(all(k in sd and torch.equal(bsd[k], sd[k]) for k in keys),
      "BaseNet's encoder holds exactly the ImageNet values (%d tensors)" % len(keys))
base_total = count(base)
print('  BaseNet parameters: {:,}'.format(base_total))

print('\n=== 2. every switch off = BaseNet ===')
md0 = MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base))
check(list(md0.state_dict()) == list(base.state_dict()), 'same parameter names, same order')
check(count(md0) == base_total, 'same parameter count ({:,})'.format(count(md0)))
for mode in ('eval', 'train'):
    d = same_output(md0, base, 'LEVIR', mode)
    check(d <= 1e-6, '%s mode: same output as BaseNet (max |difference| %.1e)' % (mode, d))

print('\n=== 3. per-dataset parts start as no-ops ===')
md_bn = MultiDatasetNet(DS, domain_bn=True, base=copy.deepcopy(base))
check(len(md_bn.parts['domain_bn']) == 63, '63 BatchNorms made per-dataset (51 encoder + 12 decoder)')
ref = base.state_dict()
copies = [(n, t) for n, t in md_bn.state_dict().items() if '.per_dataset.' in n]
exact = True
for name, t in copies:
    head, rest = name.split('.per_dataset.', 1)
    exact = exact and torch.equal(t, ref[head + '.' + rest.split('.', 1)[1]])
check(exact and len(copies) == 63 * 5 * len(DS),
      'every per-dataset BatchNorm (weights + running statistics) is an exact copy (%d tensors)' % len(copies))
md = MultiDatasetNet(DS, base=copy.deepcopy(base), **ALL_ON)
for mode in ('eval', 'train'):
    worst = max(same_output(md, base, d, mode) for d in DS)
    check(worst <= 1e-6, 'every part on, untrained, %s mode: BaseNet output for all 3 datasets '
          '(max |difference| %.1e)' % (mode, worst))
torch.manual_seed(1)
off = quiet(MultiDatasetNet, DS)
rng_off = torch.get_rng_state()
torch.manual_seed(1)
on = quiet(MultiDatasetNet, DS, **ALL_ON)
rng_on = torch.get_rng_state()
check(torch.equal(rng_off, rng_on), 'parts on or off: same random stream afterwards (same batches)')
check(torch.equal(off.swa.cls.weight, on.swa.cls.weight)
      and torch.equal(off.swa.cat2.double_conv[0].weight, on.swa.cat2.double_conv[0].weight),
      'parts on or off: same starting shared decoder weights')

print('\n=== 4. parameter counts ===')
EXPECT = {'domain_bn': (32800, 63), 'enc_adapters': (15592, 5),
          'diff_adapters': (15592, 5), 'dec_adapters': (10176, 12)}
for part, (per, n_mods) in EXPECT.items():
    m = MultiDatasetNet(DS, base=copy.deepcopy(base), **{part: True})
    sizes = [sum(q.numel() for q in m.dataset_parameters(d)) for d in DS]
    extra = (len(DS) - 1) * per if part == 'domain_bn' else len(DS) * per
    check(len(m.parts[part]) == n_mods and sizes == [per] * len(DS) and count(m) == base_total + extra,
          '{:13s} {} modules, {:,} per dataset, total {:,}'.format(part, len(m.parts[part]), sizes[0], count(m)))
per_all = sum(p for p, _ in EXPECT.values())
sizes = [sum(q.numel() for q in md.dataset_parameters(d)) for d in DS]
shared = sum(q.numel() for q in md.shared_parameters())
check(sizes == [per_all] * len(DS) and per_all == 74160, 'every part on: {:,} per dataset'.format(sizes[0]))
check(count(md) == base_total - 32800 + len(DS) * per_all and shared + sum(sizes) == count(md),
      'every part on, 3 datasets: total {:,} = shared {:,} + 3 x {:,}'.format(count(md), shared, per_all))
ids = [{id(q) for q in md.dataset_parameters(d)} for d in DS]
check(not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]),
      'no parameter belongs to two datasets')

print('\n=== 5. one dataset\'s step leaves the others alone ===')


def one_step(model, opt, dataset, set_to_none):
    model.train()
    loss = train_md.BCEDiceLoss(model(x1, x2, dataset), target)
    opt.zero_grad(set_to_none=set_to_none)
    loss.backward()
    opt.step()


trained = None
for set_to_none in (True, False):
    m = copy.deepcopy(md)
    opt = torch.optim.Adam(m.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
    one_step(m, opt, 'LEVIR', set_to_none)
    one_step(m, opt, 'SYSU', set_to_none)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    one_step(m, opt, 'WHU', set_to_none)
    after = m.state_dict()
    moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
             and not torch.equal(before[k], after[k])]
    if set_to_none:
        trained = m
        check(not moved, 'zero_grad(set_to_none=True): a WHU step changes no LEVIR/SYSU tensor '
              '(%d changed)' % len(moved))
        ups = [k for k in after if '.per_dataset.WHU.' in k and k.endswith('up.weight')]
        check(len(ups) == 22 and all(after[k].abs().sum().item() > 0 for k in ups),
              "a WHU step trains all 22 of WHU's adapters (their zero-initialised last convs moved)")
        shared_moved = any(not torch.equal(before[k], after[k]) for k in after
                           if k.startswith('swa.cls.'))
        check(shared_moved, 'a WHU step trains the shared classifier')
    else:
        print('  INFO  plain zero_grad(): %d LEVIR/SYSU tensors change during a WHU step '
              '(why train_md.py uses set_to_none=True)' % len(moved))

print('\n=== 6. swapping the dates ===')
trained.eval()
with torch.no_grad():
    worst = max(max_diff(trained(x1, x2, d), trained(x2, x1, d)) for d in DS)
check(worst <= 1e-6, 'trained model, all 3 datasets: same output with the dates swapped '
      '(max |difference| %.1e)' % worst)

print('\n=== 7. reconstruction task (--recon) ===')
RECON_SHARED = 501760 + 870   # 5 transposed convs + the two 3x3 output convs
RECON_BN = 992                # BatchNorm weight + bias: 2 x (256 + 128 + 64 + 32 + 16)
mr = MultiDatasetNet(['LEVIR'], recon=True, base=copy.deepcopy(base))
check(count(mr) - base_total == RECON_SHARED + RECON_BN == mr.recon_parameter_count() == 503622,
      'one dataset: the reconstruction decoder adds {:,} parameters'.format(count(mr) - base_total))
check(list(base.state_dict()) == [k for k in mr.state_dict() if not k.startswith('recon.')],
      'every change-path tensor keeps its name and order; the only new ones are recon.*')
for mode in ('eval', 'train'):
    d = same_output(mr, base, 'LEVIR', mode)
    check(d <= 1e-6, '%s mode: change map identical to BaseNet with the reconstruction decoder added '
          '(max |difference| %.1e)' % (mode, d))
mr.eval()
with torch.no_grad():
    plain = mr(x1, x2, 'LEVIR')
    mask_r, aux_r = mr(x1, x2, 'LEVIR', return_aux=True)
    r1, r2 = aux_r['recon']
check(torch.equal(plain, mask_r), 'the change map is the same whether or not the reconstructions are computed')
check(tuple(r1.shape) == tuple(r2.shape) == tuple(x1.shape), "T1' and T2' have the input's shape (2, 3, 64, 64)")

torch.manual_seed(1)
a = quiet(MultiDatasetNet, DS, **ALL_ON)
rng_a = torch.get_rng_state()
torch.manual_seed(1)
b = quiet(MultiDatasetNet, DS, recon=True, **ALL_ON)
rng_b = torch.get_rng_state()
torch.manual_seed(1)
c = quiet(MultiDatasetNet, DS, recon=True)
sa, sb = a.state_dict(), b.state_dict()
check(torch.equal(rng_a, rng_b), 'reconstruction on or off: same random stream afterwards (same batches)')
check(all(torch.equal(sa[k], sb[k]) for k in sa), 'reconstruction on or off: every other weight starts the same')
check(torch.equal(b.recon.ups[0].weight, c.recon.ups[0].weight)
      and torch.equal(b.recon.head_t2.weight, c.recon.head_t2.weight),
      'the reconstruction decoder starts the same whichever other parts are on')


def has_grad(module):
    return any(q.grad is not None and q.grad.abs().sum().item() > 0 for q in module.parameters())


mg = MultiDatasetNet(DS, recon=True, base=copy.deepcopy(base), **ALL_ON)
mg.train()
recons = mg(x1, x2, 'WHU', return_aux=True)[1]['recon']
mg.zero_grad(set_to_none=True)
train_md.recon_mse(recons, x1, x2).backward()
change_side = [q for n, q in mg.named_parameters() if n.startswith('swa.') or n.startswith('diff_adapters.')]
check(all(q.grad is None for q in change_side),
      'the reconstruction loss sends no gradient into the change decoder or the difference adapters')
check(has_grad(mg.backbone.features[0]) and has_grad(mg.backbone.features[17]) and has_grad(mg.recon),
      'the reconstruction loss trains the reconstruction decoder and reaches the shared encoder (first and last block)')
mg.zero_grad(set_to_none=True)
mask_g, _ = mg(x1, x2, 'WHU', return_aux=True)
train_md.BCEDiceLoss(mask_g, target).backward()
check(all(q.grad is None for q in mg.recon.parameters()),
      'the change loss sends no gradient into the reconstruction decoder (both computed in one pass)')
mg.zero_grad(set_to_none=True)

per_r = sum(mg.part_sizes().values())
shared_r = sum(q.numel() for q in mg.shared_parameters())
check(len(mg.recon_bn) == 5 and mg.part_sizes()['recon_bn'] == RECON_BN and per_r == 74160 + RECON_BN
      and count(mg) == count(md) + RECON_SHARED + len(DS) * RECON_BN and shared_r + len(DS) * per_r == count(mg),
      'every part on + reconstruction, 3 datasets: 5 reconstruction BatchNorms per dataset; '
      'total {:,} = shared {:,} + 3 x {:,}'.format(count(mg), shared_r, per_r))


def rec_step(model, opt, dataset):
    model.train()
    mask, aux = model(x1, x2, dataset, return_aux=True)
    loss = train_md.BCEDiceLoss(mask, target) + 0.1 * train_md.recon_mse(aux['recon'], x1, x2)
    if aux['heads']:
        loss = loss + torch.stack([train_md.BCEDiceLoss(h, target) for h in aux['heads'].values()]).mean()
    if aux['distill'] is not None:
        loss = loss + sum(train_md.distill_losses(aux, mask, target))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


m = copy.deepcopy(mg)
opt = torch.optim.Adam(m.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
rec_step(m, opt, 'LEVIR')
rec_step(m, opt, 'SYSU')
before = {k: v.clone() for k, v in m.state_dict().items()}
rec_step(m, opt, 'WHU')
after = m.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
recon_moved = any(not torch.equal(before[k], after[k]) for k in after if k.startswith('recon.ups.'))
check(not moved and recon_moved, 'with reconstruction: a WHU step changes no LEVIR/SYSU tensor (%d changed) '
      'and trains the shared reconstruction convs' % len(moved))
m.eval()
with torch.no_grad():
    worst = max(max_diff(m(x1, x2, d), m(x2, x1, d)) for d in DS)
check(worst <= 1e-6, 'with reconstruction, trained: same change map with the dates swapped '
      '(max |difference| %.1e)' % worst)

img6 = np.random.RandomState(1).randint(0, 256, (8, 8, 6)).astype(np.uint8)
t6, _ = train_md.myTransforms.Compose([train_md.myTransforms.Normalize(mean=train_md.MEAN, std=train_md.STD),
                                       train_md.myTransforms.ToTensor()])(img6, np.zeros((8, 8), np.uint8))
want = torch.from_numpy(img6[:, :, ::-1].astype(np.float32).transpose(2, 0, 1).copy() / 255.0)
got = torch.cat([train_md.unnormalize(t6[None, 0:3].float()), train_md.unnormalize(t6[None, 3:6].float())], 1)[0]
check(max_diff(got, want) <= 1e-5, "PSNR helper: unnormalising the inputs gives back the original [0, 1] RGB "
      "pixels (max |difference| %.1e)" % max_diff(got, want))

print('\n=== 8. fusion (--fusion-stages, needs --recon) ===')
BLOCK = {1: 'cat4', 2: 'cat3', 3: 'cat2'}
WIDEN = {1: 256 * 96 * 9, 2: 128 * 32 * 9, 3: 64 * 48 * 9}   # new first-conv weights in cat4 / cat3 / cat2
HEAD = {2: 128 * 64 * 4 + 64 * 32 * 4 + 32 * 16 * 4 + 2 * (64 + 32 + 16) + 16 + 1}   # stage-2 head: 43,249
RECON_TO_2 = 320 * 256 * 4 + 2 * 256 + 256 * 128 * 4 + 2 * 128   # reconstruction stages 1-2: 459,520
torch.manual_seed(3)
mr3 = MultiDatasetNet(['LEVIR'], recon=True, base=copy.deepcopy(base))
rng_r = torch.get_rng_state()
torch.manual_seed(3)
mf = MultiDatasetNet(['LEVIR'], recon=True, fusion_stages=(2,), base=copy.deepcopy(base))
rng_f = torch.get_rng_state()
check(torch.equal(rng_r, rng_f), 'fusion on or off: same random stream afterwards (same batches)')
sr, sf = mr3.state_dict(), mf.state_dict()
wkey = 'swa.cat3.double_conv.0.weight'
check(all(torch.equal(sr[k], sf[k]) for k in sr if k != wkey)
      and all(k.startswith('fusion_heads.') for k in sf if k not in sr),
      'fusion on or off: every other weight (reconstruction decoder included) starts the same; '
      'the only new tensors are fusion_heads.*')
check(tuple(sf[wkey].shape) == (32, 192, 3, 3) and torch.equal(sf[wkey][:, :64], sr[wkey])
      and sf[wkey][:, 64:].abs().sum().item() == 0,
      "stage 2: cat3's first conv takes 64 + 128 inputs; the original 64 keep their weights, the new 128 start at zero")
for mode in ('eval', 'train'):
    d = same_output(mf, base, 'LEVIR', mode)
    check(d <= 1e-5, "%s mode, untrained: the change map is still BaseNet's (max |difference| %.1e)" % (mode, d))
n_change = base_total + WIDEN[2] + RECON_TO_2
n_only = sum(q.numel() for q in mf.training_only_parameters())
check(mf.fusion_widened[2] == WIDEN[2] and mf.fusion_head_parameter_count() == HEAD[2]
      and count(mf) == base_total + 503622 + WIDEN[2] + HEAD[2] and count(mf) - n_only == n_change,
      'stage 2: +{:,} change-decoder weights, +{:,} head; the change map uses {:,} of the {:,} '
      '(reconstruction stages 1-2 included)'.format(WIDEN[2], HEAD[2], n_change, count(mf)))
mf.eval()
with torch.no_grad():
    plain_f = mf(x1, x2, 'LEVIR')
    mask_f, aux_f = mf(x1, x2, 'LEVIR', return_aux=True)
check(torch.equal(plain_f, mask_f) and list(aux_f['heads']) == [2]
      and tuple(aux_f['heads'][2].shape) == (2, 1, 64, 64),
      'the change map is the same with or without the extra outputs; one stage-2 head map at full size')
calls = []
hooks = [mod.register_forward_hook(lambda *_: calls.append(1))
         for mod in (mf.recon.ups[2], mf.recon.head_t1, mf.recon.head_t2, mf.fusion_heads['2'])]
with torch.no_grad():
    mf(x1, x2, 'LEVIR')
    n_plain = len(calls)
    mf(x1, x2, 'LEVIR', return_aux=True)
    n_aux = len(calls) - n_plain
for h in hooks:
    h.remove()
check(n_plain == 0 and n_aux == 5,
      'the change map alone runs only reconstruction stages 1-2: stage 3, the RGB outputs and the fusion head '
      'are not run (%d calls); with the extra outputs they are (%d calls)' % (n_plain, n_aux))

mf.train()
mf.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(mf(x1, x2, 'LEVIR'), target).backward()
gw = mf.swa.cat3.double_conv[0].weight.grad
late = list(mf.recon.ups)[2:] + list(mf.recon.norms)[2:] + [mf.recon.head_t1, mf.recon.head_t2, mf.fusion_heads]
check(gw is not None and gw[:, 64:].abs().sum().item() > 0
      and all(q.grad is None for mod in late for q in mod.parameters()),
      'change loss: the new cat3 weights get gradient (so fusion can switch on); reconstruction stages 3-5, '
      'the RGB outputs and the fusion head take no part')
opt_f = torch.optim.Adam(mf.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
opt_f.step()
mf.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(mf(x1, x2, 'LEVIR'), target).backward()
check(has_grad(mf.recon.ups[0]) and has_grad(mf.recon.ups[1]),
      'after one step: the change loss reaches reconstruction stages 1-2 through the fusion')
mf.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(mf(x1, x2, 'LEVIR', return_aux=True)[1]['heads'][2], target).backward()
check(has_grad(mf.fusion_heads) and has_grad(mf.recon.ups[1]) and has_grad(mf.backbone.features[17])
      and all(q.grad is None for q in mf.swa.parameters())
      and all(q.grad is None for mod in list(mf.recon.ups)[2:] for q in mod.parameters()),
      'fusion-head loss: trains the head, reconstruction stages 1-2 and the encoder; never the change decoder '
      'or reconstruction stages 3-5')
mf.zero_grad(set_to_none=True)
mf.eval()
with torch.no_grad():
    sw = max_diff(mf(x1, x2, 'LEVIR'), mf(x2, x1, 'LEVIR'))
check(sw <= 1e-6, 'with fusion, after a step: same change map with the dates swapped (max |difference| %.1e)' % sw)

torch.manual_seed(4)
m123 = MultiDatasetNet(DS, recon=True, fusion_stages=(1, 2, 3), base=copy.deepcopy(base), **ALL_ON)
shapes = {k: tuple(getattr(m123.swa, BLOCK[k]).double_conv[0].weight.shape) for k in (1, 2, 3)}
check(shapes == {1: (96, 448, 3, 3), 2: (32, 192, 3, 3), 3: (48, 136, 3, 3)},
      'stages 1, 2, 3 with every part on: cat4 / cat3 / cat2 take 192+256 / 64+128 / 72+64 inputs')
for mode in ('eval', 'train'):
    worst = max(same_output(m123, base, d, mode) for d in DS)
    check(worst <= 1e-5, "stages 1-3, every part on, untrained, %s mode: BaseNet's change map for all 3 datasets "
          "(max |difference| %.1e)" % (mode, worst))
per_f = sum(m123.part_sizes().values())
shared_f = sum(q.numel() for q in m123.shared_parameters())
check(m123.part_sizes()['fusion_bn'] == 800 and shared_f + len(DS) * per_f == count(m123),
      'stages 1-3: the three heads\' BatchNorms are per dataset (800 each); total {:,} = shared {:,} + 3 x {:,}'
      .format(count(m123), shared_f, per_f))
opt = torch.optim.Adam(m123.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
rec_step(m123, opt, 'LEVIR')
rec_step(m123, opt, 'SYSU')
before = {k: v.clone() for k, v in m123.state_dict().items()}
rec_step(m123, opt, 'WHU')
after = m123.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
check(not moved, 'stages 1-3, every part on: a WHU step changes no LEVIR/SYSU tensor (%d changed)' % len(moved))
try:
    MultiDatasetNet(['LEVIR'], fusion_stages=(2,), base=copy.deepcopy(base))
    refused_m = False
except ValueError:
    refused_m = True
check(refused_m, 'fusion without the reconstruction decoder is refused')

print('\n=== 9. distillation (--distill, needs --recon) ===')
# Teacher head 16 + 1; projections 32->256, 24->128, 24->64 with bias: 8,448 + 3,200 + 1,600.
KD_PARAMS = (16 + 1) + (32 * 256 + 256) + (24 * 128 + 128) + (24 * 64 + 64)   # 13,265
KD_KEYS = ('teacher_head.', 'distill_proj.')
torch.manual_seed(5)
mr5 = MultiDatasetNet(['LEVIR'], recon=True, base=copy.deepcopy(base))
rng_r5 = torch.get_rng_state()
torch.manual_seed(5)
mk = MultiDatasetNet(['LEVIR'], recon=True, distill=True, base=copy.deepcopy(base))
rng_k = torch.get_rng_state()
check(torch.equal(rng_r5, rng_k), 'distillation on or off: same random stream afterwards (same batches)')
s5, sk = mr5.state_dict(), mk.state_dict()
check(list(s5) == [k for k in sk if not k.startswith(KD_KEYS)] and all(torch.equal(s5[k], sk[k]) for k in s5),
      'distillation on or off: every other tensor (reconstruction decoder included) keeps its name, order and '
      'starting value; the only new ones are teacher_head.* and distill_proj.*')
for mode in ('eval', 'train'):
    d = same_output(mk, base, 'LEVIR', mode)
    check(d <= 1e-6, "%s mode: change map identical to BaseNet's with distillation added (max |difference| %.1e)"
          % (mode, d))
n_only_k = sum(q.numel() for q in mk.training_only_parameters())
check(mk.distill_parameter_count() == KD_PARAMS == 13265 and count(mk) == base_total + 503622 + KD_PARAMS
      and count(mk) - n_only_k == base_total,
      'distillation adds {:,} parameters (teacher head 17; projections 8,448 / 3,200 / 1,600), all training '
      'only: total {:,}, the change map uses BaseNet\'s {:,}'.format(KD_PARAMS, count(mk), base_total))
mk.eval()
with torch.no_grad():
    plain_k = mk(x1, x2, 'LEVIR')
    mask_k, aux_k = mk(x1, x2, 'LEVIR', return_aux=True)
pair_shapes = [(tuple(st.shape), tuple(te.shape)) for st, te in aux_k['distill']['pairs']]
check(torch.equal(plain_k, mask_k) and tuple(aux_k['distill']['teacher_map'].shape) == (2, 1, 64, 64)
      and pair_shapes == [((2, 256, 4, 4),) * 2, ((2, 128, 8, 8),) * 2, ((2, 64, 16, 16),) * 2]
      and not aux_k['heads'],
      'same change map with or without the extra outputs; teacher map at full size; the 3 pairs '
      '(projected change-decoder feature, reconstruction difference) are 256 ch at 1/16, 128 at 1/8, 64 at 1/4')
calls = []
hooks = [mod.register_forward_hook(lambda *_: calls.append(1))
         for mod in (mk.recon, mk.teacher_head, mk.distill_proj[0], mk.distill_proj[2])]
with torch.no_grad():
    mk(x1, x2, 'LEVIR')
for h in hooks:
    h.remove()
check(not calls, 'the change map alone runs none of the reconstruction decoder, teacher head or projections '
      '(%d calls)' % len(calls))

mk.train()


def kd_backward(model, which):
    model.zero_grad(set_to_none=True)
    mask, aux = model(x1, x2, 'LEVIR', return_aux=True)
    teacher, ce, mse = train_md.distill_losses(aux, mask, target)
    {'teacher': teacher, 'ce': ce, 'mse': mse}[which].backward()


def no_grad(*modules):
    return all(q.grad is None for m in modules for q in m.parameters())


kd_backward(mk, 'ce')
check(has_grad(mk.swa) and has_grad(mk.backbone.features[17])
      and no_grad(mk.recon, mk.teacher_head, mk.distill_proj),
      'CE loss: trains the change decoder and the encoder; never the reconstruction decoder, the teacher head '
      'or the projections (the teacher map is fixed)')
kd_backward(mk, 'mse')
check(has_grad(mk.distill_proj) and has_grad(mk.swa.cat2) and has_grad(mk.swa.cat4)
      and has_grad(mk.backbone.features[17]) and no_grad(mk.recon, mk.teacher_head, mk.swa.cls),
      'feature MSE: trains the projections, the change decoder up to cat2 and the encoder; never the '
      'reconstruction decoder, the teacher head or the final classifier')
kd_backward(mk, 'teacher')
check(has_grad(mk.teacher_head) and has_grad(mk.recon.ups[4]) and has_grad(mk.backbone.features[17])
      and no_grad(mk.swa, mk.distill_proj, mk.recon.head_t1, mk.recon.head_t2),
      'teacher loss: trains the teacher head, the reconstruction decoder and the encoder; never the change '
      'decoder or the projections')
mk.zero_grad(set_to_none=True)

torch.manual_seed(6)
mk3 = MultiDatasetNet(DS, recon=True, distill=True, base=copy.deepcopy(base), **ALL_ON)
per_k = sum(mk3.part_sizes().values())
shared_k = sum(q.numel() for q in mk3.shared_parameters())
check(per_k == 74160 + RECON_BN and shared_k + len(DS) * per_k == count(mk3)
      and count(mk3) == count(mg) + KD_PARAMS,
      'every part on + distillation, 3 datasets: the distillation parts are shared (per dataset still {:,}); '
      'total {:,} = shared {:,} + 3 x {:,}'.format(per_k, count(mk3), shared_k, per_k))
opt = torch.optim.Adam(mk3.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
rec_step(mk3, opt, 'LEVIR')
rec_step(mk3, opt, 'SYSU')
before = {k: v.clone() for k, v in mk3.state_dict().items()}
rec_step(mk3, opt, 'WHU')
after = mk3.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
kd_moved = all(not torch.equal(before[k], after[k]) for k in after if k.startswith(KD_KEYS))
check(not moved and kd_moved, 'every part on + distillation: a WHU step changes no LEVIR/SYSU tensor (%d changed) '
      'and trains every distillation tensor' % len(moved))
mk3.eval()
with torch.no_grad():
    worst = max(max_diff(mk3(x1, x2, d), mk3(x2, x1, d)) for d in DS)
check(worst <= 1e-6, 'with distillation, trained: same change map with the dates swapped (max |difference| %.1e)'
      % worst)
for kw, why in ((dict(distill=True), 'without the reconstruction decoder'),
                (dict(recon=True, distill=True, fusion_stages=(2,)), 'together with fusion')):
    try:
        MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base), **kw)
        refused_k = False
    except ValueError:
        refused_k = True
    check(refused_k, 'distillation %s is refused' % why)

print('\n=== 10. base-network improvements (--fuse-sum, --refine, --deep-sup, augmentations) ===')
SUM_WIDEN = 24 * 16 * 9 + 24 * 24 * 9 + 32 * 32 * 9 + 96 * 96 * 9 + 96 * 320 * 9   # 377,280 new first-conv weights
REFINE = 16 * 16 * 9 + 40 * 16 * 9 + 16 * 16 * 9 + 3 * 32 + (16 * 9 + 1)        # 10,609 (3 BatchNorms: 96)
REFINE_SUM = REFINE + 16 * 16 * 9                                                 # 12,913: skip conv reads 32 ch
SIDE = (32 + 1) + (24 + 1)                                                        # 58: 1x1 heads on cat4, cat3
BASE_PLUS = dict(fuse_sum=True, refine=True, deep_sup=True)
SUM_IN = {'swa.conv2d1.0.weight': 16, 'swa.conv2d2.0.weight': 24, 'swa.conv2d3.0.weight': 32,
          'swa.conv2d4.0.weight': 96, 'swa.DoubleConv5.double_conv.0.weight': 320}
torch.manual_seed(7)
m_off = quiet(MultiDatasetNet, DS, **ALL_ON)
rng_off7 = torch.get_rng_state()
torch.manual_seed(7)
m_on = quiet(MultiDatasetNet, DS, **dict(ALL_ON, **BASE_PLUS))
rng_on7 = torch.get_rng_state()
check(torch.equal(rng_off7, rng_on7), 'improvements on or off: same random stream afterwards (same batches)')
so, sn = m_off.state_dict(), m_on.state_dict()
new_keys = [k for k in sn if k not in so]
check(all(torch.equal(so[k], sn[k]) for k in so if k not in SUM_IN)
      and all(sn[k].shape[1] == 2 * c and torch.equal(sn[k][:, :c], so[k]) and sn[k][:, c:].abs().sum().item() == 0
              for k, c in SUM_IN.items())
      and new_keys and all(k.startswith(('refine.', 'side_heads.')) for k in new_keys),
      'improvements on or off: every other weight starts the same; the 5 widened first convs keep their weights '
      'and start the new (date-1 + date-2) inputs at zero; the only new tensors are refine.* and side_heads.*')
m_bp = MultiDatasetNet(DS, base=copy.deepcopy(base), **dict(ALL_ON, **BASE_PLUS))
for mode in ('eval', 'train'):
    worst = max(same_output(m_bp, base, d, mode) for d in DS)
    check(worst <= 1e-5, "every part and improvement on, untrained, %s mode: BaseNet's change map for all 3 "
          "datasets (max |difference| %.1e)" % (mode, worst))
m_s = MultiDatasetNet(['LEVIR'], fuse_sum=True, base=copy.deepcopy(base))
check(m_s.sum_widened == SUM_WIDEN == 377280 and count(m_s) == base_total + SUM_WIDEN,
      '--fuse-sum: +{:,} decoder weights'.format(m_s.sum_widened))
m_r = MultiDatasetNet(['LEVIR'], refine=True, base=copy.deepcopy(base))
check(m_r.refine_parameter_count() == REFINE == 10609 and count(m_r) == base_total + REFINE
      and not m_r.training_only_parameters(),
      '--refine: +{:,} parameters, all used for the change map'.format(m_r.refine_parameter_count()))
m_d = MultiDatasetNet(['LEVIR'], deep_sup=True, base=copy.deepcopy(base))
check(m_d.side_head_parameter_count() == SIDE == 58 and count(m_d) == base_total + SIDE
      and sum(q.numel() for q in m_d.training_only_parameters()) == SIDE,
      '--deep-sup: +{} parameters, all training only'.format(m_d.side_head_parameter_count()))
per_b = sum(m_bp.part_sizes().values())
shared_b = sum(q.numel() for q in m_bp.shared_parameters())
check(m_bp.part_sizes()['refine_bn'] == 96 and per_b == 74160 + 96
      and count(m_bp) == count(md) + SUM_WIDEN + REFINE_SUM + (len(DS) - 1) * 96 + SIDE
      and shared_b + len(DS) * per_b == count(m_bp),
      "every part and improvement on, 3 datasets: the refinement stage's 3 BatchNorms are per dataset (96 each); "
      "total {:,} = shared {:,} + 3 x {:,}".format(count(m_bp), shared_b, per_b))
m_bp.eval()
with torch.no_grad():
    plain_b = m_bp(x1, x2, 'LEVIR')
    mask_b, aux_b = m_bp(x1, x2, 'LEVIR', return_aux=True)
check(torch.equal(plain_b, mask_b) and len(aux_b['side']) == 2 and aux_b['recon'] is None
      and all(tuple(s.shape) == (2, 1, 64, 64) for s in aux_b['side']),
      'same change map with or without the extra outputs; 2 deep-supervision maps at full size; no reconstruction')
calls = []
hooks = [h.register_forward_hook(lambda *_: calls.append(1)) for h in m_bp.side_heads]
with torch.no_grad():
    m_bp(x1, x2, 'LEVIR')
for h in hooks:
    h.remove()
check(not calls, 'the change map alone does not run the deep-supervision heads (%d calls)' % len(calls))
try:
    md0(x1, x2, 'LEVIR', return_aux=True)
    refused_a = False
except RuntimeError:
    refused_a = True
check(refused_a, 'return_aux without --recon or --deep-sup is refused')

mb = copy.deepcopy(m_bp)
mb.train()
mb.zero_grad(set_to_none=True)
mask_t, _ = mb(x1, x2, 'WHU', return_aux=True)
train_md.BCEDiceLoss(mask_t, target).backward()
gw4 = mb.swa.conv2d4[0].weight.grad
gw5 = mb.swa.DoubleConv5.double_conv[0].weight.grad
check(has_grad(mb.refine.cls) and gw4 is not None and gw4[:, 96:].abs().sum().item() > 0
      and gw5 is not None and gw5[:, 320:].abs().sum().item() > 0 and no_grad(mb.side_heads),
      'change loss: the refinement output conv and the new (date-1 + date-2) weights get gradient (so both can '
      'switch on); the deep-supervision heads take no part')
mb.zero_grad(set_to_none=True)
_, aux_t = mb(x1, x2, 'WHU', return_aux=True)
train_md.side_loss(aux_t, target).backward()
check(has_grad(mb.side_heads) and has_grad(mb.swa.cat4) and has_grad(mb.swa.cat3)
      and has_grad(mb.backbone.features[17]) and no_grad(mb.swa.cat2, mb.swa.cls, mb.refine),
      'deep-supervision loss: trains the heads, cat4, cat3 and the encoder; never cat2, the classifier or the '
      'refinement stage')
mb.zero_grad(set_to_none=True)


def bp_step(model, opt, dataset):
    model.train()
    mask, aux = model(x1, x2, dataset, return_aux=True)
    loss = train_md.BCEDiceLoss(mask, target) + 0.4 * train_md.side_loss(aux, target)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


opt = torch.optim.Adam(mb.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
bp_step(mb, opt, 'LEVIR')
bp_step(mb, opt, 'SYSU')
before = {k: v.clone() for k, v in mb.state_dict().items()}
bp_step(mb, opt, 'WHU')
after = mb.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
check(not moved and not torch.equal(before['refine.cls.weight'], after['refine.cls.weight'])
      and any(not torch.equal(before[k], after[k]) for k in after if '.per_dataset.WHU.' in k and k.startswith('refine.')),
      'every part and improvement on: a WHU step changes no LEVIR/SYSU tensor (%d changed), trains the shared '
      "refinement output conv and WHU's own refinement BatchNorms" % len(moved))
mb.eval()
with torch.no_grad():
    worst = max(max_diff(mb(x1, x2, d), mb(x2, x1, d)) for d in DS)
check(worst <= 1e-6, 'every improvement on, trained: same change map with the dates swapped (max |difference| %.1e)'
      % worst)

T = train_md.myTransforms
img_a = np.random.RandomState(2).randint(0, 256, (8, 8, 6)).astype(np.uint8)
lab_a = (np.random.RandomState(3).rand(8, 8) > 0.5).astype(np.uint8) * 255
img_a[:, :, 0] = lab_a   # channel 0 carries the label, so alignment can be seen after rotating
aligned, seen = True, set()
random.seed(0)
for _ in range(40):
    im, lb = T.RandomRot90()(img_a, lab_a)
    aligned = aligned and np.array_equal(im[:, :, 0], lb) and im.shape == img_a.shape and im.flags['C_CONTIGUOUS']
    seen |= {k for k in range(4) if np.array_equal(lb, np.rot90(lab_a, k))}
check(aligned and seen == {0, 1, 2, 3}, '--aug-rot90: image and label always rotate together; all 4 rotations occur')
twin = np.concatenate([img_a[:, :, :3], img_a[:, :, :3]], axis=2)   # the same picture as both dates
im, lb = T.RandomColorJitter(p=1.0)(twin, lab_a)
check(np.array_equal(lb, lab_a) and im.shape == twin.shape and im.dtype == np.float32
      and im.min() >= 0 and im.max() <= 255 and not np.allclose(im[:, :, :3], im[:, :, 3:]),
      '--aug-color: label untouched, pixels stay in [0, 255], and the two dates get different jitter')

print('\n=== 11. adapter triplet loss (--triplet) ===')
tm = copy.deepcopy(md)
opt = torch.optim.Adam(tm.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for d in DS:
    one_step(tm, opt, d, True)   # one step each, so every adapter has left zero
tm.eval()
bank = {}
with torch.no_grad():
    for d in DS:
        plain_t = tm(x1, x2, d)
        mask_t, aux_t = tm(x1, x2, d, return_aux=True)
        bank[d] = torch.cat(aux_t['adapter_in'])
        check(torch.equal(plain_t, mask_t) and [tuple(f.shape) for f in aux_t['adapter_in']] == [(2, 320, 2, 2)] * 2
              and aux_t['recon'] is None and not aux_t['side'],
              '%s: same change map with or without the extra outputs; they hold the features entering the '
              'deepest encoder adapter, for both dates' % d)
    levir = tm.enc_adapters[-1].per_dataset['LEVIR']
    added = levir(bank['LEVIR']) - bank['LEVIR']
    diff_c = max_diff(added, levir.correction(bank['LEVIR']))
check(diff_c <= 1e-5 and added.abs().max().item() > 0,
      'the compared vector is what the adapter adds in eval mode (max |difference| %.1e)' % diff_c)

torch.manual_seed(8)
own_v = torch.nn.functional.normalize(torch.randn(6, 5), dim=1)
for_v = torch.nn.functional.normalize(torch.randn(4, 5), dim=1)
tile_v = torch.tensor([0, 1, 2, 0, 1, 2])
loop = [max(0.0, (1 - own_v[i] @ own_v[j]).item() - (1 - own_v[i] @ for_v[k]).item() + 0.3)
        for i in range(6) for j in range(6) for k in range(4) if tile_v[i] != tile_v[j]]
l_v, in_v = train_md.triplet_terms(own_v, tile_v, for_v, 0.3)
check(len(loop) == 6 * 4 * 4 and abs(l_v.item() - sum(loop) / len(loop)) <= 1e-5
      and abs(in_v - sum(g > 0 for g in loop) / len(loop)) <= 1e-5,
      'the loss equals a plain loop over all (anchor, positive, negative); the same tile is never a positive')
same_dir = torch.tensor([[1., 0.], [1., 0.]])
two_tiles = torch.tensor([0, 1])
l_far, in_far = train_md.triplet_terms(same_dir, two_tiles, torch.tensor([[0., 1.]]), 0.3)
l_near, in_near = train_md.triplet_terms(same_dir, two_tiles, torch.tensor([[1., 0.]]), 0.3)
check(l_far.item() == 0 and in_far == 0 and abs(l_near.item() - 0.3) <= 1e-6 and in_near == 1,
      'other dataset clearly apart: loss 0; not apart at all: loss = the margin')

tm.train()
tm.zero_grad(set_to_none=True)
_, aux_g = tm(x1, x2, 'LEVIR', return_aux=True)   # features still attached to the encoder
before = {k: v.clone() for k, v in tm.state_dict().items()}
rng_t = torch.get_rng_state()
# Margin 3 is more than any distance, so every triplet counts and the gradient cannot be zero by chance.
loss_g, inside_g = train_md.triplet_loss(tm, aux_g['adapter_in'], 'LEVIR', bank, 3.0)
check(torch.equal(rng_t, torch.get_rng_state())
      and all(torch.equal(before[k], v) for k, v in tm.state_dict().items()),
      "computing the loss in training mode updates no BatchNorm statistic (other datasets' features leave no "
      'trace) and draws no random number')
loss_g.backward()
reached = [n for n, q in tm.named_parameters() if q.grad is not None]
check(inside_g == 1 and has_grad(tm.enc_adapters[-1].per_dataset['LEVIR'])
      and all(n.startswith('enc_adapters.4.per_dataset.LEVIR.') for n in reached),
      "a LEVIR step's triplet loss trains LEVIR's deepest encoder adapter only: not the shared encoder, not WHU's "
      "or SYSU's adapters (%d tensors reached)" % len(reached))
check(train_md.triplet_loss(tm, aux_g['adapter_in'], 'LEVIR', {'LEVIR': bank['LEVIR']}, 0.3) is None,
      "no triplet loss until another dataset's features are stored")

torch.manual_seed(9)
shift = torch.zeros(1, 320, 1, 1)
shift[:, ::2] = 0.5
own_f = tuple(torch.randn(8, 320, 2, 2) + shift for _ in range(2))
bank_f = {'WHU': torch.randn(16, 320, 2, 2) - shift}
opt = torch.optim.Adam(tm.enc_adapters[-1].per_dataset['LEVIR'].parameters(), 1e-2)
curve = []
for _ in range(60):
    l_f, _ = train_md.triplet_loss(tm, own_f, 'LEVIR', bank_f, 0.3)
    opt.zero_grad(set_to_none=True)
    l_f.backward()
    opt.step()
    curve.append(l_f.item())
check(curve[0] > 0 and curve[-1] < 0.5 * curve[0],
      'training on it separates two datasets in the adapter: loss %.3f -> %.3f in 60 steps' % (curve[0], curve[-1]))

print('\n=== 12. fusion attention (--fusion-attention) ===')
# Channel part: (change + 2 x recon) x hidden + hidden, hidden x recon + recon; spatial part 4 x 49 + 1.
ATT = {1: (192 + 512) * 16 + 16 + 16 * 256 + 256 + 197,   # 15,829
       2: (64 + 256) * 8 + 8 + 8 * 128 + 128 + 197,       # 3,917
       3: (72 + 128) * 8 + 8 + 8 * 64 + 64 + 197}         # 2,381
FUS123 = dict(recon=True, fusion_stages=(1, 2, 3))
torch.manual_seed(10)
mp = MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base), **FUS123)
rng_p = torch.get_rng_state()
torch.manual_seed(10)
ma = MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base), fusion_attention=True, **FUS123)
check(torch.equal(rng_p, torch.get_rng_state()), 'attention on or off: same random stream afterwards (same batches)')
sp, sa_ = mp.state_dict(), ma.state_dict()
check(all(torch.equal(sp[k], sa_[k]) for k in sp)
      and all(k.startswith('fusion_attention.') for k in sa_ if k not in sp),
      'attention on or off: every other weight starts the same; the only new tensors are fusion_attention.*')
check([count(ma.fusion_attention[str(k)]) for k in (1, 2, 3)] == [ATT[1], ATT[2], ATT[3]]
      and ma.fusion_attention_parameter_count() == sum(ATT.values()) == 22127
      and count(ma) == count(mp) + 22127
      and len(ma.training_only_parameters()) == len(mp.training_only_parameters()),
      'stages 1 / 2 / 3: +{:,} / {:,} / {:,} parameters, all used for the change map'.format(ATT[1], ATT[2], ATT[3]))

# The fused inputs start with zero weights, so train the plain model a little first: then the fusion matters.
opt = torch.optim.Adam(mp.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for _ in range(3):
    rec_step(mp, opt, 'LEVIR')
left = ma.load_state_dict(mp.state_dict(), strict=False)
mp.eval()
ma.eval()
with torch.no_grad():
    d = max_diff(mp(x1, x2, 'LEVIR'), ma(x1, x2, 'LEVIR'))
check(d <= 1e-6 and not left.unexpected_keys, 'untrained attention on a trained fusion model: same change map as the '
      'plain concatenation (max |difference| %.1e)' % d)

ma.train()
opt = torch.optim.Adam(ma.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
opt.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(ma(x1, x2, 'LEVIR'), target).backward()
check(all(has_grad(ma.fusion_attention[str(k)].channel[2]) and has_grad(ma.fusion_attention[str(k)].spatial)
          for k in (1, 2, 3)), 'the change loss trains the channel and the spatial weights of all three stages')
for _ in range(3):
    rec_step(ma, opt, 'LEVIR')
ma.eval()
att2 = ma.fusion_attention['2']
p_a, d_a = torch.randn(2, 64, 8, 8), torch.randn(2, 128, 8, 8)
with torch.no_grad():
    (c_0, s_0), (c_1, s_1), (c_2, s_2) = [att2.weights(p, q) for p, q in
                                          ((p_a, d_a), (p_a + 1, d_a), (p_a, 2 * d_a + 1))]
    sw = max_diff(ma(x1, x2, 'LEVIR'), ma(x2, x1, 'LEVIR'))
check(tuple(c_0.shape) == (2, 128, 1, 1) and tuple(s_0.shape) == (2, 1, 8, 8)
      and all(w.min().item() > 0 and w.max().item() < 2 for w in (c_0, s_0))
      and all(max_diff(a, b) > 0 for a, b in ((c_0, c_1), (s_0, s_1), (c_0, c_2), (s_0, s_2))),
      'after training: one weight per channel and one per pixel, between 0 and 2, that change with the change '
      "features and with the reconstruction difference")
check(sw <= 1e-6, 'with attention, trained: same change map with the dates swapped (max |difference| %.1e)' % sw)

m3a = MultiDatasetNet(DS, base=copy.deepcopy(base), fusion_attention=True, **dict(ALL_ON, **FUS123))
opt = torch.optim.Adam(m3a.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
rec_step(m3a, opt, 'LEVIR')
rec_step(m3a, opt, 'SYSU')
before = {k: v.clone() for k, v in m3a.state_dict().items()}
rec_step(m3a, opt, 'WHU')
after = m3a.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
check(not moved and any(not torch.equal(before[k], after[k]) for k in after if k.startswith('fusion_attention.'))
      and m3a.part_sizes() == m123.part_sizes(),
      'every part on: a WHU step changes no LEVIR/SYSU tensor (%d changed) and trains the shared attention'
      % len(moved))
try:
    MultiDatasetNet(['LEVIR'], recon=True, fusion_attention=True, base=copy.deepcopy(base))
    refused_at = False
except ValueError:
    refused_at = True
check(refused_at, 'attention without a fusion stage is refused')

print('\n=== 12b. residual fusion attention (--fusion-res-attention) ===')
# Channel part: (change + 2 x recon) x hidden + hidden, hidden x change + change; spatial part 4 x 49 + 1.
RES = {1: (192 + 512) * 12 + 12 + 12 * 192 + 192 + 197,   # 11,153
       2: (64 + 256) * 8 + 8 + 8 * 64 + 64 + 197,         # 3,341
       3: (72 + 128) * 8 + 8 + 8 * 72 + 72 + 197}         # 2,453
# The fused block's first conv also reads F_att: change channels x that conv's outputs x 3 x 3.
RES_W = {1: 192 * 96 * 9, 2: 64 * 32 * 9, 3: 72 * 48 * 9}   # 165,888 / 18,432 / 31,104
CHANGE_IN = {1: 192, 2: 64, 3: 72}   # channels of F (the block's own inputs) at stage 1 / 2 / 3
torch.manual_seed(10)
mp0 = MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base), **FUS123)
rng_p0 = torch.get_rng_state()
torch.manual_seed(10)
mr = MultiDatasetNet(['LEVIR'], base=copy.deepcopy(base), fusion_res_attention=True, **FUS123)
check(torch.equal(rng_p0, torch.get_rng_state()), 'residual attention on or off: same random stream afterwards')
sp0, sr = mp0.state_dict(), mr.state_dict()
same_start, widened_ok = True, []
for k, v in sp0.items():
    if sr[k].shape == v.shape:
        same_start = same_start and torch.equal(sr[k], v)
    else:   # one of the three fused blocks' first convs: [F, D_k] as before, then F_att's weights at zero
        n = v.shape[1]
        widened_ok.append(torch.equal(sr[k][:, :n], v) and sr[k][:, n:].abs().sum().item() == 0
                          and sr[k].shape[1] - n == CHANGE_IN[[s for s in (1, 2, 3) if BLOCK[s] in k][0]])
check(same_start and len(widened_ok) == 3 and all(widened_ok)
      and all(k.startswith('fusion_res_attention.') for k in sr if k not in sp0),
      'residual attention on or off: every other weight starts the same; the fused blocks keep their [F, D_k] '
      "weights and get F_att's at zero; the only new modules are fusion_res_attention.*")
check([count(mr.fusion_res_attention[str(k)]) for k in (1, 2, 3)] == [RES[1], RES[2], RES[3]]
      and dict(mr.res_attention_widened) == RES_W
      and mr.res_attention_parameter_count() == sum(RES.values()) + sum(RES_W.values()) == 232371
      and count(mr) == count(mp0) + 232371
      and len(mr.training_only_parameters()) == len(mp0.training_only_parameters()),
      'stages 1 / 2 / 3: attention +{:,} / {:,} / {:,}, block weights for F_att +{:,} / {:,} / {:,}; '
      '232,371 in all, all used for the change map'.format(RES[1], RES[2], RES[3], RES_W[1], RES_W[2], RES_W[3]))

# Train the plain fusion model a little, then put its weights into the residual model: same change map.
opt = torch.optim.Adam(mp0.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for _ in range(3):
    rec_step(mp0, opt, 'LEVIR')
moved_in = mr.state_dict()
for k, v in mp0.state_dict().items():
    if moved_in[k].shape == v.shape:
        moved_in[k] = v.clone()
    else:
        moved_in[k][:, :v.shape[1]] = v
mr.load_state_dict(moved_in)
mp0.eval()
mr.eval()
with torch.no_grad():
    d = max_diff(mp0(x1, x2, 'LEVIR'), mr(x1, x2, 'LEVIR'))
check(d <= 1e-6, 'untrained residual attention on a trained fusion model: same change map as the plain fusion '
      '(max |difference| %.1e)' % d)

mr.train()
opt = torch.optim.Adam(mr.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
opt.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(mr(x1, x2, 'LEVIR'), target).backward()
f_att_grad = [getattr(mr.swa, BLOCK[k]).double_conv[0].weight.grad[:, -CHANGE_IN[k]:].abs().sum().item()
              for k in (1, 2, 3)]
check(all(g > 0 for g in f_att_grad), "the change loss trains the blocks' weights for F_att at all three stages")
start_att = {k: v.clone() for k, v in mr.state_dict().items() if k.startswith('fusion_res_attention.')}
for _ in range(3):
    rec_step(mr, opt, 'LEVIR')
opt.zero_grad(set_to_none=True)
train_md.BCEDiceLoss(mr(x1, x2, 'LEVIR'), target).backward()
check(all(has_grad(mr.fusion_res_attention[str(k)].channel[2]) and has_grad(mr.fusion_res_attention[str(k)].spatial)
          for k in (1, 2, 3))
      and any(not torch.equal(start_att[k], mr.state_dict()[k]) for k in start_att),
      'once those weights move, the change loss trains the channel and spatial weights of all three stages')
mr.eval()
att_r = mr.fusion_res_attention['2']
f_r, d_r = torch.randn(2, 64, 8, 8), torch.randn(2, 128, 8, 8)
with torch.no_grad():
    (c_0, s_0), (c_1, s_1) = att_r.weights(f_r, d_r), att_r.weights(f_r, 2 * d_r + 1)
    out_r = att_r(f_r, d_r)
    sw = max_diff(mr(x1, x2, 'LEVIR'), mr(x2, x1, 'LEVIR'))
check(tuple(c_0.shape) == (2, 64, 1, 1) and tuple(s_0.shape) == (2, 1, 8, 8)
      and all(w.min().item() > 0 and w.max().item() < 1 for w in (c_0, s_0))
      and max_diff(c_0, c_1) > 0 and max_diff(s_0, s_1) > 0
      and max_diff(out_r, f_r + f_r * c_0 * s_0) <= 1e-6,
      'one weight per change channel and one per pixel, between 0 and 1, that change with the reconstruction '
      'difference; output = F + weights x F')
check(sw <= 1e-6, 'with residual attention, trained: same change map with the dates swapped (max |difference| %.1e)'
      % sw)

m3r = MultiDatasetNet(DS, base=copy.deepcopy(base), fusion_res_attention=True, **dict(ALL_ON, **FUS123))
opt = torch.optim.Adam(m3r.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for d_ in ('LEVIR', 'SYSU', 'WHU', 'LEVIR', 'SYSU'):
    rec_step(m3r, opt, d_)
before = {k: v.clone() for k, v in m3r.state_dict().items()}
rec_step(m3r, opt, 'WHU')
after = m3r.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
check(not moved and any(not torch.equal(before[k], after[k]) for k in after if k.startswith('fusion_res_attention.'))
      and m3r.part_sizes() == m123.part_sizes(),
      'every part on: a WHU step changes no LEVIR/SYSU tensor (%d changed) and trains the shared residual attention'
      % len(moved))
for kw, why in ((dict(recon=True), 'residual attention without a fusion stage'),
                (dict(fusion_attention=True, **FUS123), 'residual attention together with --fusion-attention')):
    try:
        MultiDatasetNet(['LEVIR'], fusion_res_attention=True, base=copy.deepcopy(base), **kw)
        refused_r = False
    except ValueError:
        refused_r = True
    check(refused_r, '%s is refused' % why)

print('\n=== 12c. domain-aware fusion attention (--att-domain) ===')
DOM = 2 * (256 + 128 + 64) + 3   # per dataset: gamma and beta per channel of D_k, one pixel bias per stage: 899
torch.manual_seed(10)
ms = MultiDatasetNet(DS, base=copy.deepcopy(base), fusion_attention=True, **dict(ALL_ON, **FUS123))
rng_s = torch.get_rng_state()
torch.manual_seed(10)
md = MultiDatasetNet(DS, base=copy.deepcopy(base), fusion_attention=True, att_domain=True, **dict(ALL_ON, **FUS123))
check(torch.equal(rng_s, torch.get_rng_state()), 'domain-aware on or off: same random stream afterwards')
ss, sd_ = ms.state_dict(), md.state_dict()
new_keys = [k for k in sd_ if k not in ss]
check(all(torch.equal(ss[k], sd_[k]) for k in ss)
      and new_keys and all('.domain.per_dataset.' in k and sd_[k].abs().sum().item() == 0 for k in new_keys),
      'domain-aware on or off: every other weight starts the same; the only new tensors are the per-dataset '
      'shifts, all zero')
check(md.part_sizes()['att_domain'] == DOM and count(md) == count(ms) + len(DS) * DOM
      and md.fusion_attention_parameter_count() == 22127 + len(DS) * DOM,
      '{:,} parameters per dataset (stages 1-3), used for the change map'.format(DOM))
opt = torch.optim.Adam(ms.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for d_ in DS:
    rec_step(ms, opt, d_)
left = md.load_state_dict(ms.state_dict(), strict=False)
ms.eval()
md.eval()
with torch.no_grad():
    d = max(max_diff(ms(x1, x2, d_), md(x1, x2, d_)) for d_ in DS)
check(d <= 1e-6 and not left.unexpected_keys and all('.domain.' in k for k in left.missing_keys),
      'zero shifts on a trained attention model: same change map for every dataset (max |difference| %.1e)' % d)
opt = torch.optim.Adam(md.parameters(), 5e-4, (0.9, 0.99), eps=1e-08, weight_decay=1e-4)
for d_ in ('LEVIR', 'SYSU', 'WHU', 'LEVIR', 'SYSU'):
    rec_step(md, opt, d_)
before = {k: v.clone() for k, v in md.state_dict().items()}
rec_step(md, opt, 'WHU')
after = md.state_dict()
moved = [k for k in before if ('.per_dataset.LEVIR.' in k or '.per_dataset.SYSU.' in k)
         and not torch.equal(before[k], after[k])]
check(not moved and any(not torch.equal(before[k], after[k]) for k in after if '.domain.per_dataset.WHU.' in k),
      "a WHU step trains WHU's shifts and changes no LEVIR/SYSU tensor (%d changed)" % len(moved))
md.eval()
att_d = md.fusion_attention['2']
p_d, q_d = torch.randn(2, 64, 8, 8), torch.randn(2, 128, 8, 8)
with torch.no_grad():
    for d_ in DS:
        att_d.domain.per_dataset[d_].gamma.normal_(0, 0.5)
        att_d.domain.per_dataset[d_].beta.normal_(0, 0.5)
        att_d.domain.per_dataset[d_].bias.normal_(0, 0.5)
    w_d = {}
    for d_ in DS:
        md.set_dataset(d_)
        w_d[d_] = att_d.weights(p_d, q_d)
    sw = max_diff(md(x1, x2, 'SYSU'), md(x2, x1, 'SYSU'))
check(all(max_diff(w_d['LEVIR'][i], w_d[o][i]) > 0 for o in ('WHU', 'SYSU') for i in (0, 1))
      and all(w.min().item() > 0 and w.max().item() < 2 for v in w_d.values() for w in v),
      'with non-zero shifts each dataset gets its own channel and pixel weights, still between 0 and 2')
check(sw <= 1e-6, 'domain-aware: same change map with the dates swapped (max |difference| %.1e)' % sw)
try:
    MultiDatasetNet(['LEVIR'], att_domain=True, base=copy.deepcopy(base), **FUS123)
    refused_dom = False
except ValueError:
    refused_dom = True
check(refused_dom, 'domain-aware attention without --fusion-attention is refused')

print('\n=== 12d. adapter orthogonality (--adapter-orth) ===')
mo = MultiDatasetNet(DS, base=copy.deepcopy(base), **ALL_ON)
check(mo.adapter_orthogonality('LEVIR').item() == 0, 'untrained (adapters at zero): overlap 0')
torch.manual_seed(11)
common_dir = torch.randn(320, 1)
with torch.no_grad():
    for d_ in DS:   # every dataset's 20 directions share one common direction plus noise
        up = mo.enc_adapters[-1].per_dataset[d_].up.weight
        up.copy_((0.3 * torch.randn(320, up.shape[1]) + common_dir).view_as(up))


def overlap_by_hand(model, dataset):
    ups = {d_: model.enc_adapters[-1].per_dataset[d_].up.weight.detach().flatten(1) for d_ in model.datasets}
    u = {d_: v / v.norm(dim=0, keepdim=True) for d_, v in ups.items()}
    return sum(((u[dataset].t() @ u[o]) ** 2).mean().item()
               for o in model.datasets if o != dataset) / (len(model.datasets) - 1)


ov = mo.adapter_orthogonality('LEVIR')
check(abs(ov.item() - overlap_by_hand(mo, 'LEVIR')) <= 1e-5 and 0.5 < ov.item() <= 1,
      'overlap = mean squared cosine between the datasets\' directions (%.3f here, where they share one '
      'direction)' % ov.item())
mo.zero_grad(set_to_none=True)
ov.backward()
got = {name for name, q in mo.named_parameters() if q.grad is not None and q.grad.abs().sum().item() > 0}
check(got == {'enc_adapters.4.per_dataset.LEVIR.up.weight'},
      "its gradient reaches LEVIR's deepest encoder adapter only (up-projection)")
opt = torch.optim.Adam([mo.enc_adapters[-1].per_dataset['LEVIR'].up.weight], 1e-2)
curve = []
for _ in range(60):
    l_o = mo.adapter_orthogonality('LEVIR')
    opt.zero_grad(set_to_none=True)
    l_o.backward()
    opt.step()
    curve.append(l_o.item())
check(curve[-1] < 0.75 * curve[0], 'training on it makes the adapter more orthogonal to the others: overlap %.3f -> '
      '%.3f in 60 steps (needs at least a 25%% drop)' % (curve[0], curve[-1]))

print('\n=== 13. tools/train_md.py end to end (synthetic data, CPU) ===')
tmp = tempfile.mkdtemp(prefix='check_md_')
rng = np.random.RandomState(0)


def make_dataset(root, n_train):
    for split, n in (('train', n_train), ('val', 4), ('test', 4)):
        for sub in ('A', 'B', 'label', 'list'):
            os.makedirs(os.path.join(root, split, sub))
        names = []
        for i in range(n):
            name = '%s_%d.png' % (split, i)
            for sub in ('A', 'B'):
                cv2.imwrite(os.path.join(root, split, sub, name),
                            rng.randint(0, 256, (64, 64, 3)).astype(np.uint8))
            label = np.zeros((64, 64), np.uint8)
            y, x = rng.randint(0, 40, 2)
            label[y:y + 20, x:x + 20] = 255
            cv2.imwrite(os.path.join(root, split, 'label', name), label)
            names.append(name)
        with open(os.path.join(root, split, 'list', split + '.txt'), 'w') as f:
            f.write('\n'.join(names))


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        train_md.main(argv)
    return buf.getvalue()


try:
    make_dataset(os.path.join(tmp, 'LEVIR'), 12)   # 6 batches of 2
    make_dataset(os.path.join(tmp, 'WHU'), 8)      # 4 batches of 2
    common = ['--data_root', tmp, '--inWidth', '64', '--inHeight', '64', '--batch_size', '2',
              '--num_workers', '0', '--device', 'cpu', '--max_steps', '8',
              '--savedir', os.path.join(tmp, 'results_md')]
    two = ['--datasets', 'LEVIR', 'WHU', '--domain-bn', '--enc-adapters', '--diff-adapters',
           '--dec-adapters'] + common
    log = run(two)
    check('Schedule: 4 rounds/epoch x 2 epochs = 8 rounds = 16 optimizer steps (8 per dataset)' in log,
          'two datasets: epoch = pass over the smaller set (4 rounds), 8 rounds = 8 steps per dataset')
    check('Per-dataset parameters: 74,160' in log, 'header: 74,160 parameters per dataset')
    check('Checkpoint selection: best mean val F1 over LEVIR, WHU' in log, 'header: selection on mean val F1')
    rows_on = re.findall(r'^  \[ON\] ', log, re.M)
    check('EXPERIMENT: LEVIR-WHU | bn-enc-diff-dec' in log and len(rows_on) == 4
          and '[off]' not in log, 'header: experiment name, all 4 parts shown [ON]')
    check(all(re.search(r'\[%s\] Test :\t Kappa \(te\) = ' % d, log) for d in ('LEVIR', 'WHU'))
          and 'Mean test F1 over LEVIR, WHU:' in log, 'a Test line per dataset, plus the mean')
    rdir = os.path.join(tmp, 'results_md_LEVIR-WHU_bn-enc-diff-dec_iter_8_lr_0.0005')
    check(all(os.path.isfile(os.path.join(rdir, f)) for f in
              ('best_model.pth', 'checkpoint.pth.tar', 'trainValLog.txt')),
          'run folder has best_model.pth, checkpoint.pth.tar, trainValLog.txt')
    with open(os.path.join(rdir, 'trainValLog.txt')) as f:
        check('EXPERIMENT: LEVIR-WHU | bn-enc-diff-dec' in f.read(), 'trainValLog.txt starts with the experiment header')
    try:
        run(two)
        refused = False
    except SystemExit:
        refused = True
    check(refused, 'the same command again (no --resume) refuses to overwrite the run')
    log_r = run(two + ['--resume'])
    check('=> resumed from' in log_r and '[WHU] Test :' in log_r, '--resume reloads the run and tests it')
    log1 = run(['--datasets', 'LEVIR'] + common)
    check('Schedule: 6 rounds/epoch x 2 epochs = 12 rounds = 12 optimizer steps (12 per dataset)' in log1,
          'one dataset: epochs, rounds and steps follow tools/train.py')
    tot = re.search(r'Total network parameters \(excluding idr\): (\d+)', log1)
    check(tot is not None and int(tot.group(1)) == base_total,
          'one dataset, every part off: %s parameters = BaseNet' % (tot.group(1) if tot else '?'))
    rows_off = re.findall(r'^  \[off\] ', log1, re.M)
    check('EXPERIMENT: LEVIR | shared' in log1 and len(rows_off) == 4 and '[ON]' not in log1,
          'one dataset, every part off: header shows all 4 parts [off]')
    check('Reconstruction task: off' in log1 and 'Recon(tr)' not in log1 and 'PSNR' not in log1,
          'without --recon: header says off; epoch and test lines as before')
    rec = ['--datasets', 'LEVIR', '--recon'] + common
    logr = run(rec)
    check('EXPERIMENT: LEVIR | shared | recon 0.1' in logr and 'Reconstruction task: ON' in logr
          and os.path.isdir(os.path.join(tmp, 'results_md_LEVIR_shared_rec0.1_iter_8_lr_0.0005')),
          'with --recon: header says ON (weight 0.1); run folder results_md_LEVIR_shared_rec0.1_...')
    check('Total network parameters (excluding idr): %d' % (base_total + 503622) in logr
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(base_total)
          in logr, 'with --recon: {:,} parameters in training, {:,} used for the change map'.format(
              base_total + 503622, base_total))
    check(re.search(r'Recon\(tr\) = \d+\.\d{4}\t PSNR\(val\) = -?\d+\.\d{2} dB', logr) is not None
          and re.search(r'\[LEVIR\] Test :\t Kappa \(te\) = ', logr) is not None
          and '[LEVIR] Test reconstruction: PSNR = ' in logr,
          'with --recon: epoch lines add Recon(tr) and PSNR(val); test adds a PSNR line')
    log_rr = run(rec + ['--resume'])
    check('=> resumed from' in log_rr and '[LEVIR] Test reconstruction: PSNR = ' in log_rr,
          'with --recon: --resume reloads the run and tests it')
    check('Fusion: off' in logr, 'with --recon only: header says fusion is off')
    fus = ['--datasets', 'LEVIR', '--recon', '--recon-weight', '0.5', '--fusion-stages', '2'] + common
    logf = run(fus)
    check('EXPERIMENT: LEVIR | shared | recon 0.5 | fusion stage 2 (head weight 1)' in logf
          and 'Fusion: ON' in logf
          and os.path.isdir(os.path.join(tmp, 'results_md_LEVIR_shared_rec0.5_fus2_iter_8_lr_0.0005')),
          'with --fusion-stages 2: header says so; run folder results_md_LEVIR_shared_rec0.5_fus2_...')
    check('Total network parameters (excluding idr): %d' % count(mf) in logf
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(n_change) in logf,
          'with fusion at stage 2: {:,} parameters in training, {:,} used for the change map'.format(
              count(mf), n_change))
    check(re.search(r'Recon\(tr\) = \d+\.\d{4}\t PSNR\(val\) = -?\d+\.\d{2} dB\t Head\(tr\) = \d+\.\d{4}', logf)
          is not None and '[LEVIR] Test reconstruction: PSNR = ' in logf,
          'with fusion: epoch lines add Head(tr) after Recon(tr) and PSNR(val); test as with --recon')
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            run(['--datasets', 'LEVIR', '--fusion-stages', '2'] + common)
            refused_f = False
        except SystemExit:
            refused_f = True
    check(refused_f, '--fusion-stages without --recon is refused')
    a_def = train_md.parse_args(['--datasets', 'LEVIR', '--recon'] + common)
    a_seed = train_md.parse_args(['--datasets', 'LEVIR', '--recon', '--seed', '7'] + common)
    check(train_md.run_dir(a_def) == os.path.join(tmp, 'results_md_LEVIR_shared_rec0.1_iter_8_lr_0.0005')
          and train_md.run_dir(a_seed) == os.path.join(tmp, 'results_md_LEVIR_shared_rec0.1_seed7_iter_8_lr_0.0005')
          and train_md.run_label(a_seed) == 'LEVIR | shared | recon 0.1 | seed 7',
          'run folder: the default seed keeps the name it always had; --seed 7 adds _seed7, so repeats '
          'with other seeds do not collide')
    check('Distillation: off' in logr and 'Distillation: off' in logf and 'Teacher(tr)' not in logr + logf,
          'without --distill: header says distillation is off; epoch lines as before')

    kd_cmd = ['--datasets', 'LEVIR', '--recon', '--recon-weight', '0.5', '--distill'] + common
    logk = run(kd_cmd)
    check('EXPERIMENT: LEVIR | shared | recon 0.5 | distill CE 1, MSE 1 (teacher 1)' in logk
          and 'Distillation: ON' in logk and 'Fusion: off' in logk
          and os.path.isdir(os.path.join(tmp, 'results_md_LEVIR_shared_rec0.5_kd-ce1-mse1_iter_8_lr_0.0005')),
          'with --distill: header says so (CE, MSE and teacher weights 1 by default); run folder '
          'results_md_LEVIR_shared_rec0.5_kd-ce1-mse1_...')
    check('Total network parameters (excluding idr): %d' % (base_total + 503622 + KD_PARAMS) in logk
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(base_total) in logk
          and '  parameters: {:,} (teacher head + 3 projections; training only)'.format(KD_PARAMS) in logk,
          'with --distill: {:,} parameters in training, {:,} (BaseNet) used for the change map'.format(
              base_total + 503622 + KD_PARAMS, base_total))
    check(re.search(r'Recon\(tr\) = \d+\.\d{4}\t PSNR\(val\) = -?\d+\.\d{2} dB\t Teacher\(tr\) = \d+\.\d{4}\t '
                    r'CE\(tr\) = \d+\.\d{4}\t MSE\(tr\) = \d+\.\d{4}\t F1 teacher\(val\) = \d\.\d{4}', logk)
          is not None and re.search(r'\[LEVIR\] Test teacher map .*F1 = \d\.\d{4}', logk) is not None
          and '[LEVIR] Test reconstruction: PSNR = ' in logk,
          'with --distill: epoch lines add Teacher(tr), CE(tr), MSE(tr) and F1 teacher(val); test adds a '
          'teacher-map line')
    log_kr = run(kd_cmd + ['--resume'])
    check('=> resumed from' in log_kr and '[LEVIR] Test teacher map' in log_kr,
          'with --distill: --resume reloads the run and tests it')
    a_kd = train_md.parse_args(['--datasets', 'LEVIR', '--recon', '--distill', '--ce-weight', '0.5',
                                '--teacher-weight', '2'] + common)
    check(train_md.run_dir(a_kd) == os.path.join(tmp, 'results_md_LEVIR_shared_rec0.1_kd-ce0.5-mse1-t2_iter_8_lr_0.0005')
          and a_kd.distill_weight == 1.0,
          'with --distill: other weights go into the run folder name (kd-ce0.5-mse1-t2); unset ones are 1')
    for bad, why in ((['--distill'], '--distill without --recon'),
                     (['--recon', '--distill', '--fusion-stages', '2'], '--distill together with fusion'),
                     (['--recon', '--ce-weight', '0.5'], '--ce-weight without --distill'),
                     (['--recon', '--distill', '--teacher-weight', '0'], '--ce-weight > 0 with --teacher-weight 0'),
                     (['--recon', '--distill', '--distill-weight', '-1'], 'a negative --distill-weight')):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                train_md.parse_args(['--datasets', 'LEVIR'] + bad + common)
                refused_kd = False
            except SystemExit:
                refused_kd = True
        check(refused_kd, '%s is refused' % why)

    # Base-network improvements, end to end, then tools/eval_md.py on this run and on an older-style one.
    check('Base-network improvements: off' in log1 and 'Side(tr)' not in log1,
          'without the improvements: header says off; epoch lines as before')
    bp_cmd = ['--datasets', 'LEVIR', '--fuse-sum', '--refine', '--deep-sup', '--aug-rot90', '--aug-color'] + common
    logb = run(bp_cmd)
    bdir = os.path.join(tmp, 'results_md_LEVIR_shared_sum-ref-ds0.4-rot-col_iter_8_lr_0.0005')
    check('EXPERIMENT: LEVIR | shared | base+ sum-ref-ds0.4-rot-col' in logb
          and 'Base-network improvements: ON' in logb and os.path.isdir(bdir)
          and re.search(r'Side\(tr\) = \d+\.\d{4}', logb) is not None
          and re.search(r'\[LEVIR\] Test :\t Kappa \(te\) = ', logb) is not None,
          'every improvement on: header says so, run folder results_md_LEVIR_shared_sum-ref-ds0.4-rot-col_..., '
          'epoch lines add Side(tr), test runs')
    check('Total network parameters (excluding idr): %d' % (base_total + SUM_WIDEN + REFINE_SUM + SIDE) in logb
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(
              base_total + SUM_WIDEN + REFINE_SUM) in logb,
          'every improvement on: {:,} parameters in training, {:,} used for the change map'.format(
              base_total + SUM_WIDEN + REFINE_SUM + SIDE, base_total + SUM_WIDEN + REFINE_SUM))
    log_br = run(bp_cmd + ['--resume'])
    check('=> resumed from' in log_br, 'every improvement on: --resume reloads the run')
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            train_md.parse_args(['--datasets', 'LEVIR', '--aug-rot90'] + common + ['--inHeight', '32'])
            refused_r = False
        except SystemExit:
            refused_r = True
    check(refused_r, '--aug-rot90 with a non-square input is refused')

    def eval_run(run_folder, extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eval_md.main([run_folder, '--data_root', tmp, '--device', 'cpu', '--num_workers', '0',
                          '--batch_size', '2'] + extra)
        return buf.getvalue()

    for run_folder, train_log, what in ((bdir, logb, 'the run with every improvement on'),
                                        (rdir, log, 'an older-style run (two datasets, every part on)')):
        ev = eval_run(run_folder, ['--tta'])
        same = True
        for d in re.findall(r'^\[(\w+)\] Test :', train_log, re.M):
            want = re.search(r'\[%s\] Test :.*F1 \(te\) = (\d\.\d{4})' % d, train_log).group(1)
            got = re.search(r'\[%s\] test\n  standard \(0\.5, no flips\)\s+F1 (\d\.\d{4})' % d, ev)
            same = same and got is not None and got.group(1) == want
        check(same and 'flips (0.5)' in ev and 'flips + val thresh.' in ev and 'Mean test F1' in ev
              and os.path.isfile(os.path.join(run_folder, 'eval_md.txt')),
              "eval_md.py on %s: its 'standard' F1 equals train_md.py's test F1 for every dataset; flips and a "
              "val-chosen threshold are reported; eval_md.txt written" % what)
    ev0 = eval_run(bdir, [])
    check('Test-time flips: off' in ev0 and 'flips (0.5)' not in ev0 and 'flips + val' not in ev0
          and 'val thresh. (' in ev0, 'eval_md.py without --tta: no flips lines, val threshold only')
    check('one thresh.' not in ev0 and 'test P   test R' not in ev0, 'eval_md.py without --curve: no threshold table')
    evc = eval_run(rdir, ['--tta', '--curve'])
    one = re.search(r'one thresh\.\s+(\d\.\d{4})\s+\(threshold (0\.\d{2}) for every dataset', evc)
    curve_ok, one_f1 = one is not None, {}
    for ds_ in ('LEVIR', 'WHU'):
        blk = re.search(r'\[%s\] test\n(.*?)(?=\n\[|\nMean test F1)' % ds_, evc, re.S)
        text = blk.group(1) if blk else ''
        rows_c = re.findall(r'^\s+(0\.\d{2})( \*|  )\s+(\d\.\d{4})\s+(\d\.\d{4})\s+\d\.\d{4}\s+\d\.\d{4}$',
                            text, re.M)
        chosen = re.search(r'flips \+ val thresh\. \((0\.\d{2})\)\s+F1 (\d\.\d{4})', text)
        star = [r for r in rows_c if r[1] == ' *']
        curve_ok = (curve_ok and len(rows_c) == 19 and len(star) == 1 and chosen is not None
                    and star[0][0] == chosen.group(1) and star[0][3] == chosen.group(2))
        if curve_ok:
            one_f1[ds_] = float([r[3] for r in rows_c if r[0] == one.group(2)][0])
    check(curve_ok and abs(float(np.mean(list(one_f1.values()))) - float(one.group(1))) < 2e-4,
          'eval_md.py --curve: 19 thresholds per dataset, the starred one is the val choice with its test F1, and '
          'the one-threshold mean equals the table at that threshold')

    # Adapter triplet loss, end to end, then tools/triplet_stats.py on this run and on one without it.
    check('Adapter triplet loss: off' in log and 'Triplet(tr)' not in log,
          'without --triplet: header says off; epoch lines as before')
    logt = run(two + ['--triplet'])
    tdir = os.path.join(tmp, 'results_md_LEVIR-WHU_bn-enc-diff-dec_tri0.1_iter_8_lr_0.0005')
    check('EXPERIMENT: LEVIR-WHU | bn-enc-diff-dec | adapter triplet 0.1 (margin 0.3)' in logt
          and 'Adapter triplet loss: ON' in logt and os.path.isdir(tdir)
          and len(re.findall(r'Triplet\(tr\) = \d+\.\d{4} \(\d+\.\d% inside margin\)', logt)) == 2
          and '[WHU] Test :' in logt,
          'with --triplet: header says so, run folder ..._tri0.1_..., both epoch lines add Triplet(tr), test runs')
    tot_re = r'Total network parameters \(excluding idr\): (\d+)'
    check(re.search(tot_re, logt).group(1) == re.search(tot_re, log).group(1),
          'with --triplet: no new parameters')
    check('=> resumed from' in run(two + ['--triplet', '--resume']), 'with --triplet: --resume reloads the run')
    check('[WHU] test' in eval_run(tdir, []), 'eval_md.py works on a run trained with --triplet')

    def stats_run(run_folder):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            triplet_stats.main([run_folder, '--data_root', tmp, '--device', 'cpu', '--num_workers', '0',
                                '--batch_size', '2'])
        return buf.getvalue()

    for run_folder, want in ((tdir, 'yes (weight 0.1, margin 0.3)'), (rdir, 'no')):
        st = stats_run(run_folder)
        check('Trained with --triplet: %s' % want in st
              and all(re.search(r'\[%s adapter\] own - own -?\d\.\d{3}   own - %s -?\d\.\d{3}   loss \d\.\d{4}   '
                                r'inside margin \d+\.\d%%' % pair, st) for pair in (('LEVIR', 'WHU'), ('WHU', 'LEVIR'))),
              'triplet_stats.py, trained with --triplet %s: a line per adapter' % want)
    try:
        stats_run(bdir)
        refused_st = False
    except SystemExit:
        refused_st = True
    check(refused_st, 'triplet_stats.py refuses a run without adapters to compare')
    a_tri = train_md.parse_args(two + ['--triplet', '--triplet-weight', '0.05', '--triplet-margin', '0.5'])
    check('_tri0.05m0.5_' in train_md.run_dir(a_tri), 'other triplet weights and margins go into the run folder name')
    for bad, why in ((['--datasets', 'LEVIR', 'WHU', '--triplet'], '--triplet without --enc-adapters'),
                     (['--datasets', 'LEVIR', '--enc-adapters', '--triplet'], '--triplet with one dataset'),
                     (['--datasets', 'LEVIR', 'WHU', '--enc-adapters', '--triplet', '--triplet-margin', '0'],
                      '--triplet-margin 0')):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                train_md.parse_args(bad + common)
                refused_t = False
            except SystemExit:
                refused_t = True
        check(refused_t, '%s is refused' % why)

    # Fusion attention, end to end.
    check('  fusion attention: off (plain concatenation)' in logf, 'without --fusion-attention: header says off')
    att_cmd = fus + ['--fusion-attention']
    loga = run(att_cmd)
    adir = os.path.join(tmp, 'results_md_LEVIR_shared_rec0.5_fus2-att_iter_8_lr_0.0005')
    check('EXPERIMENT: LEVIR | shared | recon 0.5 | fusion stage 2 (head weight 1) with attention' in loga
          and '  fusion attention: ON' in loga and os.path.isdir(adir)
          and 'Total network parameters (excluding idr): %d' % (count(mf) + ATT[2]) in loga
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(n_change + ATT[2]) in loga,
          'with --fusion-attention: header says so, run folder ..._fus2-att_..., {:,} more parameters, all used for '
          'the change map'.format(ATT[2]))
    check('=> resumed from' in run(att_cmd + ['--resume']), 'with --fusion-attention: --resume reloads the run')
    want = re.search(r'\[LEVIR\] Test :.*F1 \(te\) = (\d\.\d{4})', loga).group(1)
    got = re.search(r'standard \(0\.5, no flips\)\s+F1 (\d\.\d{4})', eval_run(adir, []))
    check(got is not None and got.group(1) == want,
          "eval_md.py on a run with --fusion-attention: its 'standard' F1 equals train_md.py's test F1")
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            train_md.parse_args(['--datasets', 'LEVIR', '--recon', '--fusion-attention'] + common)
            refused_fa = False
        except SystemExit:
            refused_fa = True
    check(refused_fa, '--fusion-attention without --fusion-stages is refused')

    # Residual fusion attention, end to end.
    res_cmd = fus + ['--fusion-res-attention']
    logr = run(res_cmd)
    rdir = os.path.join(tmp, 'results_md_LEVIR_shared_rec0.5_fus2-resatt_iter_8_lr_0.0005')
    extra_r = RES[2] + RES_W[2]
    check('EXPERIMENT: LEVIR | shared | recon 0.5 | fusion stage 2 (head weight 1) with residual attention' in logr
          and '  fusion attention: RESIDUAL' in logr and os.path.isdir(rdir)
          and 'Total network parameters (excluding idr): %d' % (count(mf) + extra_r) in logr
          and 'Parameters the change map uses (training-only parts left out): {:,}'.format(n_change + extra_r) in logr,
          'with --fusion-res-attention: header says so, run folder ..._fus2-resatt_..., {:,} more parameters, all '
          'used for the change map'.format(extra_r))
    check('=> resumed from' in run(res_cmd + ['--resume']), 'with --fusion-res-attention: --resume reloads the run')
    want = re.search(r'\[LEVIR\] Test :.*F1 \(te\) = (\d\.\d{4})', logr).group(1)
    got = re.search(r'standard \(0\.5, no flips\)\s+F1 (\d\.\d{4})', eval_run(rdir, []))
    check(got is not None and got.group(1) == want,
          "eval_md.py on a run with --fusion-res-attention: its 'standard' F1 equals train_md.py's test F1")
    for bad, why in ((['--datasets', 'LEVIR', '--recon', '--fusion-res-attention'],
                      '--fusion-res-attention without --fusion-stages'),
                     (['--datasets', 'LEVIR', '--recon', '--fusion-stages', '2', '--fusion-attention',
                       '--fusion-res-attention'], '--fusion-res-attention with --fusion-attention')):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                train_md.parse_args(bad + common)
                refused_ra = False
            except SystemExit:
                refused_ra = True
        check(refused_ra, '%s is refused' % why)

    # Domain-aware attention and adapter orthogonality together, end to end (two datasets, stage 2).
    check('Adapter orthogonality: off' in log and 'Orth(tr)' not in log,
          'without --adapter-orth: header says off; epoch lines as before')
    dom_cmd = two + ['--recon', '--recon-weight', '0.5', '--fusion-stages', '2', '--fusion-attention', '--att-domain',
                     '--adapter-orth', '1']
    logd = run(dom_cmd)
    ddir = os.path.join(tmp, 'results_md_LEVIR-WHU_bn-enc-diff-dec_rec0.5_fus2-att-dom_orth1_iter_8_lr_0.0005')
    check('EXPERIMENT: LEVIR-WHU | bn-enc-diff-dec | recon 0.5 | fusion stage 2 (head weight 1) with domain-aware '
          'attention | adapter orthogonality 1' in logd
          and '  domain-aware: each dataset scales and shifts' in logd and 'att_domain {:,}'.format(2 * 128 + 1) in logd
          and 'Adapter orthogonality: ON' in logd and os.path.isdir(ddir)
          and len(re.findall(r'Orth\(tr\) = \d+\.\d{4}', logd)) >= 2 and '[WHU] Test :' in logd,
          'with --att-domain --adapter-orth: header says so ({:,} per-dataset attention parameters at stage 2), run '
          'folder ..._fus2-att-dom_orth1_..., epoch lines add Orth(tr), test runs'.format(2 * 128 + 1))
    check('=> resumed from' in run(dom_cmd + ['--resume']), 'with --att-domain --adapter-orth: --resume reloads the run')
    for ds_ in ('LEVIR', 'WHU'):
        want = re.search(r'\[%s\] Test :.*F1 \(te\) = (\d\.\d{4})' % ds_, logd).group(1)
        got = re.search(r'\[%s\][^\[]*?standard \(0\.5, no flips\)\s+F1 (\d\.\d{4})' % ds_, eval_run(ddir, []))
        check(got is not None and got.group(1) == want,
              "eval_md.py rebuilds the domain-aware run: %s's 'standard' F1 equals train_md.py's test F1" % ds_)
    for bad, why in ((['--datasets', 'LEVIR', '--recon', '--fusion-stages', '2', '--att-domain'],
                      '--att-domain without --fusion-attention'),
                     (['--datasets', 'LEVIR', 'WHU', '--adapter-orth', '1'], '--adapter-orth without --enc-adapters'),
                     (['--datasets', 'LEVIR', '--enc-adapters', '--adapter-orth', '1'], '--adapter-orth with one dataset'),
                     (['--datasets', 'LEVIR', 'WHU', '--enc-adapters', '--adapter-orth', '-1'], '--adapter-orth -1')):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                train_md.parse_args(bad + common)
                refused_d = False
            except SystemExit:
                refused_d = True
        check(refused_d, '%s is refused' % why)

    # Less training data (--train-fraction), end to end (two datasets).
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    picks = {n: train_md.train_subset(n, 0.45, 2333) for n in (6096, 7120, 12000)}
    check(all(np.array_equal(a, b) for a, b in zip(np_state[1:3], np.random.get_state()[1:3]))
          and torch.equal(torch_state, torch.get_rng_state()),
          'train_subset uses its own random generator (numpy and torch random streams untouched)')
    check({n: len(p) for n, p in picks.items()} == {6096: 2743, 7120: 3204, 12000: 5400}
          and all(p == sorted(set(p)) and 0 <= p[0] and p[-1] < n for n, p in picks.items())
          and picks[7120] == train_md.train_subset(7120, 0.45, 2333)
          and picks[7120] != train_md.train_subset(7120, 0.45, 7),
          'train_subset at 0.45: WHU 2743 / LEVIR 3204 / SYSU 5400 tiles, sorted, no repeats, the same every '
          'time for one seed and different for another')
    check('Training tiles:' not in log, 'without --train-fraction: no training-tiles line in the header')
    frac_cmd = two + ['--train-fraction', '0.5']
    logt = run(frac_cmd)
    tdir = os.path.join(tmp, 'results_md_LEVIR-WHU_bn-enc-diff-dec_train0.5_iter_8_lr_0.0005')
    check('EXPERIMENT: LEVIR-WHU | bn-enc-diff-dec | 50% of training tiles' in logt
          and 'Training tiles: 50% of each train split (fixed random subset from seed 2333' in logt
          and '  LEVIR train 6 of 12 tiles (3 batches per pass), val 4, test 4' in logt
          and '  WHU   train 4 of 8 tiles (2 batches per pass), val 4, test 4' in logt
          and 'Schedule: 2 rounds/epoch x 4 epochs = 8 rounds = 16 optimizer steps (8 per dataset)' in logt
          and os.path.isdir(tdir) and '[WHU] Test :' in logt,
          'with --train-fraction 0.5: header says so, LEVIR keeps 6 of 12 tiles and WHU 4 of 8 (val and test '
          'whole), same 8 steps per dataset over more epochs, run folder ..._train0.5_...')
    kept = {}
    for ds_, n_all, n_keep in (('LEVIR', 12, 6), ('WHU', 8, 4)):
        with open(os.path.join(tdir, 'train_subset_%s.txt' % ds_)) as f:
            kept[ds_] = f.read().split()
        check(kept[ds_] == ['train_%d.png' % i for i in train_md.train_subset(n_all, 0.5, 2333)]
              and len(kept[ds_]) == n_keep,
              'train_subset_%s.txt lists the %d tiles kept' % (ds_, n_keep))
    check('=> resumed from' in run(frac_cmd + ['--resume']), 'with --train-fraction: --resume reloads the run')
    with open(os.path.join(tdir, 'train_subset_LEVIR.txt')) as f:
        check(f.read().split() == kept['LEVIR'], 'with --train-fraction: --resume keeps the same subset')
    want = re.search(r'\[LEVIR\] Test :.*F1 \(te\) = (\d\.\d{4})', logt).group(1)
    got = re.search(r'\[LEVIR\][^\[]*?standard \(0\.5, no flips\)\s+F1 (\d\.\d{4})', eval_run(tdir, []))
    check(got is not None and got.group(1) == want,
          "eval_md.py on a --train-fraction run: LEVIR's 'standard' F1 equals train_md.py's test F1")
    for bad in ('0', '1.5', '-0.2'):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                train_md.parse_args(two + ['--train-fraction', bad])
                refused_t = False
            except SystemExit:
                refused_t = True
        check(refused_t, '--train-fraction %s is refused' % bad)
    small, mid = train_md.train_subset(6096, 0.1, 2333), train_md.train_subset(6096, 0.2, 2333)
    check(len(small) == 610 and len(mid) == 1219 and set(small) <= set(mid) <= set(picks[6096]),
          'subsets are nested for one seed: the 10% tiles (610 of WHU) are among the 20% (1219), those among the 45%')
    epochs_of = lambda text: re.findall(r'^Epoch No\. (\d+):', text, re.M)  # noqa: E731
    check(epochs_of(logt) == ['1', '2', '3'], 'without --val-every: validated after epochs 1, 2, 3')
    ve_cmd = frac_cmd + ['--val-every', '2']
    logv = run(ve_cmd)
    vdir = os.path.join(tmp, 'results_md_LEVIR-WHU_bn-enc-diff-dec_train0.5_val2_iter_8_lr_0.0005')
    check(epochs_of(logv) == ['2', '3'] and os.path.isdir(vdir)
          and 'Checkpoint selection: best mean val F1 over LEVIR, WHU, checked every 2 epochs (and after the last)'
          in logv and '[WHU] Test :' in logv,
          'with --val-every 2: validated after epochs 2 and 3 (the last) only; header says so; run folder '
          '..._train0.5_val2_...')
    check('=> resumed from' in run(ve_cmd + ['--resume']), 'with --val-every: --resume reloads the run')
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            train_md.parse_args(two + ['--val-every', '0'])
            refused_v = False
        except SystemExit:
            refused_v = True
    check(refused_v, '--val-every 0 is refused')

    # A new run that stops before its first checkpoint removes its run folder; later stops keep it.
    real_epoch = train_md.train_epoch

    def run_failing(argv, fake_epoch):
        """train_md.main with train_epoch replaced; returns (exception type or None, stderr text)."""
        train_md.train_epoch = fake_epoch
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                run(argv)
            raised = None
        except BaseException as e:  # KeyboardInterrupt and SystemExit included
            raised = type(e)
        finally:
            train_md.train_epoch = real_epoch
        return raised, err.getvalue()

    def oom(*a):
        raise RuntimeError('CUDA out of memory (simulated by check_md)')

    def ctrl_c(*a):
        raise KeyboardInterrupt

    def oom_at_epoch_2(args_, model_, optimizer_, cycles_, epoch, *rest):
        if epoch == 2:
            raise RuntimeError('CUDA out of memory (simulated by check_md)')
        return real_epoch(args_, model_, optimizer_, cycles_, epoch, *rest)

    def other_file_then_oom(args_, *rest):
        open(os.path.join(train_md.run_dir(args_), 'notes.txt'), 'w').close()
        raise RuntimeError('CUDA out of memory (simulated by check_md)')

    whu = ['--datasets', 'WHU'] + common
    wdir = os.path.join(tmp, 'results_md_WHU_shared_iter_8_lr_0.0005')
    raised, err = run_failing(whu, oom)
    check(raised is RuntimeError and not os.path.exists(wdir) and ('removed %s' % wdir) in err,
          'out of GPU memory in epoch 0 (simulated): the error still stops the run, and its run folder '
          'is removed')
    check('[WHU] Test :' in run(whu), '... so the same command then simply runs (no "already exists")')
    raised, err = run_failing(whu + ['--max_steps', '4'], ctrl_c)
    check(raised is KeyboardInterrupt
          and not os.path.exists(os.path.join(tmp, 'results_md_WHU_shared_iter_4_lr_0.0005')),
          'Ctrl+C in epoch 0: the run folder is removed too')
    w12 = whu + ['--max_steps', '12']
    w12dir = os.path.join(tmp, 'results_md_WHU_shared_iter_12_lr_0.0005')
    raised, err = run_failing(w12, oom_at_epoch_2)
    stopped_msg = 'This run stopped before its first checkpoint'
    check(raised is RuntimeError and os.path.isfile(os.path.join(w12dir, 'checkpoint.pth.tar'))
          and stopped_msg not in err,
          'out of GPU memory in epoch 2, after the first checkpoint: the run folder is kept')
    raised, err = run_failing(w12 + ['--resume'], oom_at_epoch_2)
    check(raised is RuntimeError and os.path.isfile(os.path.join(w12dir, 'checkpoint.pth.tar'))
          and stopped_msg not in err, 'a resumed run that stops again keeps its folder')
    log_w12 = run(w12 + ['--resume'])
    check('=> resumed from' in log_w12 and 'next epoch 2' in log_w12 and '[WHU] Test :' in log_w12,
          '... and --resume then continues it from epoch 2 and tests it')
    w16dir = os.path.join(tmp, 'results_md_WHU_shared_iter_16_lr_0.0005')
    raised, err = run_failing(whu + ['--max_steps', '16'], other_file_then_oom)
    check(raised is RuntimeError and os.path.isdir(w16dir) and os.listdir(w16dir) == ['notes.txt']
          and ('left %s in place' % w16dir) in err,
          'stopped in epoch 0 with a file in the run folder the script did not write: only the '
          "script's own files are deleted, the folder and that file stay")
    print('\n  Start of a run (two datasets, every part on; one dataset, every part off; one dataset with '
          '--recon; one with --recon and fusion at stage 2; one with --recon and --distill; one with every '
          'base-network improvement), and its epoch and test lines:')
    for line in (log + log1 + logr + logf + logk + logb).splitlines():
        if re.search(r'^=+$|EXPERIMENT|^Datasets|Per-dataset|part  |\[ON\]|\[off\]|Shared by|Adapter:|'
                     r'Reconstruction task|  decoder:|  loss:|  parameters:|Fusion:|  new input|'
                     r'  fusion change head|change map uses|Distillation:|  teacher map:|  CE:|  MSE:|'
                     r'Base-network|  decoder reads|  1/2-size|  deep supervision|  augmentation:|'
                     r'Parameters:|Total network|Training:|Schedule|Checkpoint selection|Recon\(tr\)|Side\(tr\)|'
                     r'Test :|Test reconstruction|Test teacher|Mean test', line):
            print('  | ' + line.rstrip())
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
