"""How specific is each dataset's adapter?  Measures the --triplet loss of
tools/train_md.py on a finished multi-dataset run, without training.  Works on
runs trained with or without --triplet.  Run on the DGX (MobileCDNet env) from
the repository root, e.g.

    CUDA_VISIBLE_DEVICES=3 python tools/triplet_stats.py \\
        ./results_md_WHU-LEVIR-SYSU_bn-enc-diff-dec_rec0.5_fus123_iter_40000_lr_0.0005

It takes evenly spaced VAL tiles of every dataset (both dates), encodes each
with its own dataset's parts, and puts all of them through each dataset's
deepest encoder adapter in turn.  For every adapter it prints

  own - own      mean distance between its own dataset's images (other tiles);
  own - <other>  mean distance from its own images to that dataset's images;
  loss, inside   the triplet loss, and the share of triplets still inside the
                 margin.

Distances are 1 - cosine similarity of what the adapter adds (0 = same
direction, 1 = unrelated, 2 = opposite).

Reading it: 'inside' near 0% means the adapters already keep the datasets
apart, so --triplet would have nothing to train.  A clearly larger share means
it has something to do -- not that the change F1 will improve.
"""
import os
import sys
from argparse import ArgumentParser

import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
for path in (TOOLS, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import dataset as myDataLoader  # noqa: E402
import Transforms as myTransforms  # noqa: E402
from eval_md import MEAN, STD, build_model  # noqa: E402
from train_md import DEFAULT_MARGIN, triplet_terms  # noqa: E402


@torch.no_grad()
def adapter_inputs(model, dataset, root, config, n_tiles, batch_size, num_workers, device):
    """(features entering the deepest encoder adapter, tile numbers) for evenly spaced val tiles."""
    tf = myTransforms.Compose([
        myTransforms.Normalize(mean=MEAN, std=STD),
        myTransforms.Scale(config['inWidth'], config['inHeight']),
        myTransforms.ToTensor()])
    val = myDataLoader.Dataset('val', file_root=root, transform=tf)
    n = min(n_tiles, len(val))
    picked = torch.utils.data.Subset(val, [i * len(val) // n for i in range(n)])
    loader = torch.utils.data.DataLoader(picked, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.set_dataset(dataset)
    dates = ([], [])
    for img, _ in loader:
        for k in (0, 1):
            taken = []
            model.encode(img[:, 3 * k:3 * k + 3].to(device).float(), taken)
            dates[k].append(taken[0])
    return torch.cat(dates[0] + dates[1]), torch.arange(n, device=device).repeat(2)


@torch.no_grad()
def measure(model, feats, dataset, margin):
    """{'own': ..., 'other': {name: ...}, 'loss': ..., 'inside': ...} for ``dataset``'s adapter.

    feats: {dataset: (features entering the adapter, tile numbers)}."""
    x, tile = feats[dataset]
    own = model.adapter_embedding(x, dataset)
    foreign = {d: model.adapter_embedding(f[0], dataset) for d, f in feats.items() if d != dataset}
    other_tile = tile[:, None] != tile[None, :]
    loss, inside = triplet_terms(own, tile, torch.cat(list(foreign.values())), margin)
    return {'own': (1 - own @ own.t())[other_tile].mean().item(),
            'other': {d: (1 - own @ z.t()).mean().item() for d, z in foreign.items()},
            'loss': loss.item(), 'inside': inside}


def main(argv=None):
    p = ArgumentParser(description="Measure how specific each dataset's deepest encoder adapter is")
    p.add_argument('run_dir', help='the run folder (holds checkpoint.pth.tar and best_model.pth)')
    p.add_argument('--data_root', default='~/mcd_data')
    p.add_argument('--margin', type=float, default=DEFAULT_MARGIN)
    p.add_argument('--tiles', type=int, default=100, help='val tiles per dataset (default 100)')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if args.tiles < 2:
        p.error('--tiles must be >= 2')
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
    if not config['enc_adapters'] or len(config['datasets']) < 2:
        raise SystemExit('%s has no encoder adapters or only one dataset: there are no adapters to compare'
                         % args.run_dir)
    model = build_model(config)
    model.load_state_dict(torch.load(best_path, map_location='cpu'))
    model = model.to(device).eval()

    feats = {d: adapter_inputs(model, d, os.path.join(data_root, d), config, args.tiles, args.batch_size,
                               args.num_workers, device) for d in config['datasets']}
    trained = config.get('triplet')
    print('Run: %s' % os.path.abspath(args.run_dir))
    print('Trained with --triplet: %s' % ('yes (weight %g, margin %g)' % (trained['weight'], trained['margin'])
                                          if trained else 'no'))
    print('Deepest encoder adapter, %s val tiles x 2 dates, margin %g'
          % (' / '.join('%s %d' % (d, len(f[1]) // 2) for d, f in feats.items()), args.margin))
    for d in config['datasets']:
        m = measure(model, feats, d, args.margin)
        print('[%s adapter] own - own %.3f   %s   loss %.4f   inside margin %.1f%%' % (
            d, m['own'], '   '.join('own - %s %.3f' % kv for kv in m['other'].items()),
            m['loss'], 100 * m['inside']))


if __name__ == '__main__':
    main()
