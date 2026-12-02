"""Single-device training and evaluation runner for four-stage ablation models."""
import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

try:
    from src.models.ablation_model import TissueDrugModel
except ImportError:
    from src.models.ablation_model import TissueDrugModel


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError('Non-finite target or prediction')
    corr = float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 0 and np.std(y) > 0 else None
    return {'n': len(y), 'R2': float(r2_score(y, pred)),
            'MSE': float(mean_squared_error(y, pred)), 'Pearson_r': corr}


def encode_smiles(smiles, vocab, mode):
    vocabulary = dict(vocab.dict)
    if mode == 'atom_aware':
        # Map common two-character chemical symbols into unused IDs 5..9 without
        # changing vocabulary size (53).
        vocabulary.update({'Cl': 5, 'Br': 6, 'Pt': 7, 'Si': 8, 'Na': 9})
        pieces = re.findall(r'Cl|Br|Pt|Si|Na|.', smiles)
    else:
        pieces = list(smiles)
    return [vocabulary.get(piece, vocab.unk_index) for piece in pieces]


def prepare(args, out):
    root = args.repo.resolve()
    data_dir = args.data_dir.resolve() if args.data_dir else root / 'data'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.data.dataset import Vocab
    vocab = Vocab()
    pancancer_path = data_dir / 'pancacer.csv' if (data_dir / 'pancacer.csv').exists() else root / 'pancacer.csv'
    mut_path = data_dir / 'ccle_mut_beforeROKU.csv' if (data_dir / 'ccle_mut_beforeROKU.csv').exists() else root / 'ccle_mut_beforeROKU.csv'
    smiles_path = root / args.smiles
    paths = [pancancer_path, args.expression.resolve(), mut_path, smiles_path]
    if args.mapping == 'cid':
        gdsc_smiles = data_dir / 'GDSC_drug_smiles.csv' if (data_dir / 'GDSC_drug_smiles.csv').exists() else root / 'smiles/GDSC_drug_smiles.csv'
        paths.append(gdsc_smiles)
    if args.split_reference:
        paths.append(args.split_reference.resolve())
    provenance = {str(p): sha256(p) for p in paths}
    exp = pd.read_csv(paths[1])
    mut = pd.read_csv(paths[2])
    if exp.iloc[:, 1].duplicated().any() or mut.iloc[:, 1].duplicated().any():
        raise ValueError('Duplicate cell identifiers in genomic source tables')
    if exp.columns[3:].tolist() != mut.columns[3:].tolist():
        raise ValueError('Expression/mutation gene order differs')
    cells = sorted(set(exp.iloc[:, 1]) & set(mut.iloc[:, 1]))
    features = np.concatenate([
        exp.set_index(exp.columns[1]).loc[cells, exp.columns[3:]].to_numpy(np.float32),
        mut.set_index(mut.columns[1]).loc[cells, mut.columns[3:]].to_numpy(np.float32)
    ], axis=1)
    if features.shape[1] != 35830 or not np.isfinite(features).all():
        raise ValueError('Expected 35,830 finite genomic features')
    mapping = pd.read_csv(paths[3]).dropna(subset=['cmpdname', 'canonicalsmiles'])
    mapping = mapping[mapping.canonicalsmiles.str.strip().ne('')]
    if args.mapping == 'cid':
        chemical = mapping.copy()
        chemical['cid_key'] = pd.to_numeric(chemical.cid, errors='coerce')
        gdsc = pd.read_csv(gdsc_smiles)
        gdsc['cid_key'] = pd.to_numeric(gdsc.pubchem, errors='coerce')
        mapping = gdsc[['drug_name', 'cid_key']].dropna().merge(
            chemical[['cid_key', 'canonicalsmiles']].dropna(), on='cid_key', how='inner')
        mapping = mapping.rename(columns={'drug_name': 'cmpdname'})
    if (mapping.groupby('cmpdname').canonicalsmiles.nunique() > 1).any():
        raise ValueError('Conflicting SMILES for the same drug name')
    mapping = mapping.drop_duplicates('cmpdname')
    ref = pd.read_csv(paths[0])
    ref['source_row'] = np.arange(len(ref))
    frame = ref[ref['Dataset Version'].eq('GDSC1') &
                ref['Cell Line Name'].isin(cells)].copy()
    frame = frame.merge(mapping[['cmpdname', 'canonicalsmiles']],
                        left_on='Drug Name', right_on='cmpdname', how='inner',
                        validate='many_to_one').sort_values('source_row').reset_index(drop=True)
    if not np.isfinite(frame.IC50).all():
        raise ValueError('Non-finite IC50')
    # Source IC50 labels are already in ln(IC50) scale.
    frame['pair_id'] = pd.factorize(list(zip(frame['Drug Name'], frame['Cell Line Name'])))[0]
    groups = frame.groupby('pair_id').IC50.mean()
    previous = None
    if args.split_reference:
        prior = pd.read_csv(args.split_reference)
        keys = ['Drug Name', 'Cell Line Name']
        if prior.groupby(keys).split.nunique().max() != 1:
            raise ValueError('Reference manifest has pairs crossing splits')
        if not set(prior.split).issubset({'train', 'valid', 'test'}):
            raise ValueError('Invalid split names in reference')
        lookup = prior.drop_duplicates(keys).set_index(keys).split
        previous = lookup.reindex(pd.MultiIndex.from_frame(frame[keys])).to_numpy()
        known_groups = frame.loc[pd.notna(previous), 'pair_id'].unique()
        groups = groups.drop(known_groups)
    frame['split'] = 'train'
    if len(groups):
        bins = pd.qcut(groups, q=min(10, max(1, len(groups) // 20)), labels=False, duplicates='drop')
        train_ids, rest_ids = train_test_split(groups.index, test_size=0.2,
                                              random_state=args.seed, stratify=bins)
        valid_ids, test_ids = train_test_split(rest_ids, test_size=0.5,
                                             random_state=args.seed, stratify=bins.loc[rest_ids])
        frame.loc[frame.pair_id.isin(valid_ids), 'split'] = 'valid'
        frame.loc[frame.pair_id.isin(test_ids), 'split'] = 'test'
    if previous is not None:
        known = pd.notna(previous)
        frame.loc[known, 'split'] = previous[known]
        assert (frame.loc[known, 'split'].to_numpy() == previous[known]).all()
    assert frame.groupby('pair_id').split.nunique().max() == 1
    drug_names = sorted(frame['Drug Name'].unique())
    smiles = mapping.set_index('cmpdname').canonicalsmiles
    token_matrix = np.zeros((len(drug_names), 188), dtype=np.int64)
    truncated = unknown = 0
    for i, drug in enumerate(drug_names):
        raw = encode_smiles(smiles[drug], vocab, args.tokenizer)
        unknown += raw.count(vocab.unk_index)
        truncated += len(raw) + 2 > 188
        ids = [vocab.start_index] + raw[:186] + [vocab.end_index]
        token_matrix[i, :len(ids)] = ids
    frame['cell_index'] = frame['Cell Line Name'].map({c: i for i, c in enumerate(cells)})
    frame['drug_index'] = frame['Drug Name'].map({d: i for i, d in enumerate(drug_names)})
    frame.to_csv(out / 'split_manifest.csv', index=False)
    gene_columns = exp.columns[3:].tolist()
    write_json(out / 'features.json', {'expression': gene_columns, 'mutation': gene_columns,
                                       'cell_order': cells, 'drug_order': drug_names})
    report = {'source_sha256': provenance, 'rows': len(frame), 'drugs': len(drug_names),
              'cells': frame['Cell Line Name'].nunique(), 'tissues': frame.Tissue.nunique(),
              'unique_pairs': frame.pair_id.nunique(), 'input_dim': features.shape[1],
              'split_counts': frame.split.value_counts().to_dict(),
              'split_policy': '80/10/10 unique drug-cell groups, target-decile stratified; repeated measurements retained together',
              'target': 'source IC50 used directly as ln(IC50)',
              'vocabulary_size': len(vocab), 'unknown_characters': unknown,
              'truncated_drugs': int(truncated), 'tokenizer': args.tokenizer}
    write_json(out / 'data_summary.json', report)
    print(json.dumps(report), flush=True)
    return frame, torch.from_numpy(features), torch.from_numpy(token_matrix), len(vocab)


class Pairs(Dataset):
    def __init__(self, frame, features, tokens):
        self.cells = frame.cell_index.to_numpy()
        self.drugs = frame.drug_index.to_numpy()
        self.y = frame.IC50.to_numpy(np.float32)
        self.features, self.tokens = features, tokens

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.features[self.cells[i]], self.tokens[self.drugs[i]], self.y[i]


def trim_collate(batch):
    x, t, y = default_collate(batch)
    length = int(t.ne(0).sum(1).max())
    return x, t[:, :length].contiguous(), y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, predictions = [], []
    for x, t, y in loader:
        predictions.append(model(x.to(device), t.to(device)).cpu().numpy())
        ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(predictions)
    return metrics(y, p), y, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data-dir', type=Path, default=None, help='Optional directory containing GDSC/CCLE CSV files')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=['baseline', 'tissue_weighting', 'gene_tokens', 'cross_attention'], required=True)
    parser.add_argument('--expression', type=Path, required=True, help='Expression matrix CSV (tissue-weighted or raw)')
    parser.add_argument('--raw-expression', type=Path, help='Aligned raw expression CSV for the baseline stage')
    parser.add_argument('--smiles', default='src/smiles/classification_input.csv')
    parser.add_argument('--mapping', choices=['legacy_name', 'cid'], default='legacy_name')
    parser.add_argument('--tokenizer', choices=['legacy', 'atom_aware'], default='atom_aware')
    parser.add_argument('--split-reference', type=Path,
                        help='Preserve existing pair splits when supplied')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--variant', choices=['paper'], default='paper')
    parser.add_argument('--epochs', type=int, default=256)
    parser.add_argument('--stop-after-epochs', type=int, default=None,
                        help='Optional epoch cap without altering scheduler horizon')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--trim-padding', action='store_true', help='Crop trailing batch padding')
    parser.add_argument('--tf32', action='store_true', help='Allow TensorFloat-32 on supported CUDA GPUs')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.stage == 'baseline' and args.raw_expression is None:
        parser.error('Baseline stage requires --raw-expression')
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error('epochs, batch-size, patience must be positive')
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        parser.error('stop-after-epochs must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out
    (out / 'source').mkdir()
    for source in [Path(__file__), Path(__file__).resolve().parents[1] / 'src/models/ablation_model.py']:
        shutil.copy2(source, out / 'source' / source.name)
    torch.set_num_threads(args.threads)
    if args.tf32:
        torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
                   'cuda': torch.version.cuda,
                   'implementation_sha256': {p.name: sha256(p) for p in [Path(__file__), Path(__file__).resolve().parents[1] / 'src/models/ablation_model.py']}})
    write_json(out / 'config.json', config)
    frame, features, tokens, vocab_size = prepare(args, out)
    if args.split_reference:
        reference = pd.read_csv(args.split_reference)
        expected = reference[reference['Cell Line Name'].isin(frame['Cell Line Name'].unique())].sort_values('source_row')
        actual = frame.sort_values('source_row')
        keys = ['source_row', 'Drug Name', 'Cell Line Name', 'split']
        assert actual[keys].reset_index(drop=True).equals(expected[keys].reset_index(drop=True)), 'Rows or splits changed'
        assert np.allclose(actual.IC50, expected.IC50, atol=1e-12, rtol=0), 'Target values changed'

    if args.stage == 'baseline':
        raw = pd.read_csv(args.raw_expression)
        ordering = json.loads((out / 'features.json').read_text())
        if raw.columns[3:].tolist() != ordering['expression']:
            raise ValueError('Raw gene order differs')
        if raw.iloc[:, 1].duplicated().any():
            raise ValueError('Duplicate raw cell names')
        raw = raw.set_index(raw.columns[1]).reindex(ordering['cell_order'])
        raw_values = raw[ordering['expression']].to_numpy(np.float32)
        if not np.isfinite(raw_values).all():
            raise ValueError('Raw expression lacks complete matching cells/genes')
        features[:, :len(ordering['expression'])] = torch.from_numpy(raw_values)
        write_json(out / 'raw_expression_provenance.json', {'path': str(args.raw_expression), 'sha256': sha256(args.raw_expression)})
    write_json(out / 'ablation_spec.json', {
        'stage': args.stage,
        'paired_split_reference': str(args.split_reference) if args.split_reference else None,
        'expression': 'raw_unweighted' if args.stage == 'baseline' else 'roku_tissue_weighted',
    })
    if args.prepare_only:
        return
    train, valid = frame[frame.split.eq('train')], frame[frame.split.eq('valid')]
    mean_by_drug = train.groupby('Drug Name').IC50.mean()
    baseline = valid['Drug Name'].map(mean_by_drug).fillna(train.IC50.mean()).to_numpy()
    write_json(out/'drug_mean_validation.json', metrics(valid.IC50.to_numpy(), baseline))
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.30)
    model = TissueDrugModel(vocab_size=vocab_size, variant=args.variant, stage=args.stage).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    def loader(part, shuffle=False):
        return DataLoader(Pairs(part, features, tokens), batch_size=args.batch_size,
                          shuffle=shuffle, generator=generator if shuffle else None,
                          collate_fn=trim_collate if args.trim_padding else None,
                          pin_memory=device.type=='cuda')
    tr_loader, va_loader = loader(train, True), loader(valid)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = torch.nn.SmoothL1Loss(beta=1.0)
    best, stale = -float('inf'), 0
    completed = False
    limit = min(args.epochs, args.stop_after_epochs or args.epochs)
    for epoch in range(1, limit+1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        for x,t,y in tr_loader:
            x,t,y = x.to(device),t.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x,t)
            loss = loss_fn(pred,y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(y)
        scores, _, _ = evaluate(model, va_loader, device)
        record = {'epoch':epoch, 'train_huber':total_loss/len(train), 'validation':scores,
                  'lr':optimizer.param_groups[0]['lr'], 'seconds':time.monotonic()-start}
        with open(out/'history.jsonl','a') as stream:
            stream.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        scheduler.step()
        if scores['R2'] > best:
            best, stale = scores['R2'], 0
            torch.save({'model':model.state_dict(), 'epoch':epoch, 'validation':scores,
                        'config':config}, out/'best.pt')
        else:
            stale += 1
        if stale >= args.patience or epoch == args.epochs:
            completed = True
            break
    checkpoint = torch.load(out/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    result = {'best_epoch':checkpoint['epoch'], 'validation':checkpoint['validation'],
              'completed_training':completed,
              'test_evaluated':False, 'note':'Diagnostic cap reached; test remains untouched'}
    scores, y, predictions = evaluate(model, va_loader, device)
    table = valid[['source_row','Drug Name','Cell Line Name','Tissue']].copy()
    table['target_ln_ic50'], table['prediction_ln_ic50'] = y, predictions
    table.to_csv(out/'validation_predictions.csv',index=False)
    result.update({'validation':scores,'test_evaluated':False,
                   'note':'Convergence comparison; test remains held out for a locked final protocol'})
    write_json(out/'result.json',result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
