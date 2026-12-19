"""Re-score a finished tools/train_md.py run with two test-time options, no
retraining.  Works on any run folder (older runs too).  Run on the DGX
(MobileCDNet env) from the repository root, e.g.

    CUDA_VISIBLE_DEVICES=3 python tools/eval_md.py \\
        ./results_md_LEVIR-WHU-SYSU_bn-enc-diff-dec_iter_40000_lr_0.0005 --tta

It rebuilds the network from the run's checkpoint.pth.tar settings, loads its
best_model.pth, and for each dataset prints the test scores:

  standard      threshold 0.5, no flips -- the same as train_md.py's Test line
                (printed as a check that the run was rebuilt correctly);
  flips         (--tta) the mean probability over 4 flips of both dates
                (none, left-right, up-down, both), threshold 0.5;
  val thresh.   the threshold that gives the best F1 on that dataset's VAL
                split (searched over 0.05, 0.10, ..., 0.95), applied to test;
                with --tta the threshold is chosen and applied with flips.

With --curve it also prints, per dataset, val and test F1 at every threshold
(* marks the val choice), and the scores with ONE threshold for every dataset,
chosen on the mean val F1 ('one thresh.').

The threshold is chosen on val only, never on test, so the test score stays
honest.  If you report these numbers, use the same option for every row of a
comparison and say so in the paper.  The lines are also appended to
<run folder>/eval_md.txt.
"""
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import dataset as myDataLoader  # noqa: E402
import Transforms as myTransforms  # noqa: E402
from metric_tool import cm2score  # noqa: E402
from models.model_md import MultiDatasetNet  # noqa: E402

MEAN = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]   # as tools/train_md.py
STD = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 ... 0.95 (0.5 included)


def build_model(config):
    """The network a train_md.py run trained, from its checkpoint settings."""
    return MultiDatasetNet(
        config['datasets'], domain_bn=config['domain_bn'], enc_adapters=config['enc_adapters'],
        diff_adapters=config['diff_adapters'], dec_adapters=config['dec_adapters'],
        adapter_reduction=config['adapter_reduction'], adapter_dropout=config['adapter_dropout'],
        recon='recon_weight' in config, fusion_stages=config.get('fusion_stages', ()),
        fusion_heads=config.get('fusion_head_weight', 1.0) > 0, distill='distill' in config,
        fuse_sum=config.get('fuse_sum', False), refine=config.get('refine', False),
        deep_sup='deep_sup_weight' in config, fusion_attention=config.get('fusion_attention', False),
        fusion_res_attention=config.get('fusion_res_attention', False),
        att_domain=config.get('att_domain', False))


@torch.no_grad()
def predict(model, pre, post, dataset, tta):
    """Change probability map; with ``tta`` the mean over 4 flips of both dates (flipped back)."""
    if not tta:
        return model(pre, post, dataset)
    total = 0
    for dims in ((), (-1,), (-2,), (-2, -1)):
        if dims:
            out = model(torch.flip(pre, dims), torch.flip(post, dims), dataset)
            total = total + torch.flip(out, dims)
        else:
            total = total + model(pre, post, dataset)
    return total / 4.0


@torch.no_grad()
def counts(model, loader, dataset, device, tta, thresholds):
    """{threshold: 2x2 confusion matrix [[TN, FP], [FN, TP]]} pooled over the split (as metric_tool.py)."""
    model.eval()
    cms = {t: np.zeros((2, 2)) for t in thresholds}
    for img, target in loader:
        pre = img[:, 0:3].to(device).float()
        post = img[:, 3:6].to(device).float()
        gt = target.to(device).bool()
        prob = predict(model, pre, post, dataset, tta)
        for t in thresholds:
            pred = prob > t                     # as train_md.binarize at 0.5
            tp = (pred & gt).sum().item()
            fp = (pred & ~gt).sum().item()
            fn = (~pred & gt).sum().item()
            tn = (~pred & ~gt).sum().item()
            cms[t] += np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    return cms


def fmt(name, s, extra=''):
    return '  %-28s F1 %.4f   IoU %.4f   P %.4f   R %.4f   OA %.4f   Kappa %.4f%s' % (
        name, s['F1'], s['IoU'], s['precision'], s['recall'], s['OA'], s['Kappa'], extra)


def main(argv=None):
    p = ArgumentParser(description='Re-score a train_md.py run: test-time flips and a val-chosen threshold')
    p.add_argument('run_dir', help='the run folder (holds checkpoint.pth.tar and best_model.pth)')
    p.add_argument('--data_root', default='~/mcd_data')
    p.add_argument('--tta', action='store_true', help='average the predictions over 4 flips')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--curve', action='store_true',
                   help='also print val and test F1 at every threshold (* = the val choice), and the scores '
                        'with ONE threshold for every dataset, chosen on the mean val F1')
    args = p.parse_args(argv)
    data_root = os.path.expanduser(args.data_root)
    ckpt_path = os.path.join(args.run_dir, 'checkpoint.pth.tar')
    best_path = os.path.join(args.run_dir, 'best_model.pth')
    for path in (ckpt_path, best_path):
        if not os.path.isfile(path):
            raise SystemExit('missing %s' % path)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is not available (use --device cpu only for tests)')

    config = torch.load(ckpt_path, map_location='cpu')['config']
    model = build_model(config)
    model.load_state_dict(torch.load(best_path, map_location='cpu'))
    model = model.to(device).eval()

    eval_tf = myTransforms.Compose([
        myTransforms.Normalize(mean=MEAN, std=STD),
        myTransforms.Scale(config['inWidth'], config['inHeight']),
        myTransforms.ToTensor()])

    lines = ['Run: %s' % os.path.abspath(args.run_dir),
             'Test-time flips: %s; threshold chosen on val from %.2f to %.2f in steps of 0.05'
             % ('ON (4 flips)' if args.tta else 'off', THRESHOLDS[0], THRESHOLDS[-1])]
    print('\n'.join(lines))
    summary = {'standard': [], 'flips': [], 'val thresh.': []}
    per_val, per_test = {}, {}   # for --curve's one-threshold line
    for d in config['datasets']:
        root = os.path.join(data_root, d)
        loaders = {s: torch.utils.data.DataLoader(
            myDataLoader.Dataset(s, file_root=root, transform=eval_tf), batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=False) for s in ('val', 'test')}

        plain = cm2score(counts(model, loaders['test'], d, device, False, [0.5])[0.5])
        rows = [fmt('standard (0.5, no flips)', plain)]
        summary['standard'].append(plain['F1'])
        if args.tta:
            test_cms = counts(model, loaders['test'], d, device, True, THRESHOLDS)
            flips = cm2score(test_cms[0.5])
            rows.append(fmt('flips (0.5)', flips))
            summary['flips'].append(flips['F1'])
        else:
            test_cms = counts(model, loaders['test'], d, device, False, THRESHOLDS)
        val_cms = counts(model, loaders['val'], d, device, args.tta, THRESHOLDS)
        val_f1 = {t: cm2score(val_cms[t])['F1'] for t in THRESHOLDS}
        best_t = max(THRESHOLDS, key=lambda t: (val_f1[t], -abs(t - 0.5)))   # ties: closer to 0.5
        chosen = cm2score(test_cms[best_t])
        rows.append(fmt('%sval thresh. (%.2f)' % ('flips + ' if args.tta else '', best_t), chosen,
                        '   (val F1 %.4f at %.2f, %.4f at 0.50)' % (val_f1[best_t], best_t, val_f1[0.5])))
        summary['val thresh.'].append(chosen['F1'])
        per_val[d], per_test[d] = val_f1, test_cms
        if args.curve:
            rows.append('  %sthreshold   val F1   test F1   test P   test R'
                        % ('flips, ' if args.tta else ''))
            for t in THRESHOLDS:
                s = cm2score(test_cms[t])
                rows.append('  %s%.2f%s        %.4f   %.4f    %.4f   %.4f'
                            % ('       ' if args.tta else '', t, ' *' if t == best_t else '  ',
                               val_f1[t], s['F1'], s['precision'], s['recall']))
        block = ['[%s] test' % d] + rows
        print('\n'.join(block))
        lines += block
    tail = ['Mean test F1 over %s:' % ', '.join(config['datasets'])]
    for name, vals in summary.items():
        if vals:
            tail.append('  %-12s %.4f' % (name, float(np.mean(vals))))
    if args.curve:
        one_t = max(THRESHOLDS, key=lambda t: (np.mean([per_val[d][t] for d in per_val]), -abs(t - 0.5)))
        one = [(d, cm2score(per_test[d][one_t])['F1']) for d in per_test]
        tail.append('  %-12s %.4f   (threshold %.2f for every dataset, chosen on the mean val F1; %s)'
                    % ('one thresh.', float(np.mean([f for _, f in one])), one_t,
                       ', '.join('%s %.4f' % (d, f) for d, f in one)))
    print('\n'.join(tail))
    lines += tail
    with open(os.path.join(args.run_dir, 'eval_md.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n\n')


if __name__ == '__main__':
    main()
