"""Paired depth-block validation on a single CSV well."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from reconstruct import reconstruct, validate_depth


def compare(df, md, target, density, gamma, rt, caliper, start, stop, width, buffer):
    if not (np.isfinite([start, stop, width, buffer]).all() and start < stop and width > 0):
        raise ValueError("Check the depth range and block width.")
    depth = pd.to_numeric(df[md], errors='raise').to_numpy(float)
    validate_depth(depth)
    diameter = pd.to_numeric(df[caliper], errors='raise').to_numpy(float)
    common = df.loc[(depth >= start) & (depth < stop)
                    & np.isfinite(diameter) & (diameter > 0)]
    blocks = []
    edges = np.r_[np.arange(start, stop, width), stop]
    for top, base in zip(edges[:-1], edges[1:]):
        runs = []
        for feature in (None, caliper):
            _, _, audit = reconstruct(common, md, target, density, gamma, rt,
                                      (top, base), buffer, feature, refit=False)
            runs.append(audit)
        plain, augmented = runs
        if not plain.MD.equals(augmented.MD):
            raise RuntimeError("Mismatched test depths")
        blocks.append(plain.rename(columns={'predicted': 'without_DS'}).assign(
            with_DS=augmented.predicted, top=top, base=base))
    predictions = pd.concat(blocks, ignore_index=True)
    scores = []
    for frame in blocks + [predictions]:
        for model in ['without_DS', 'with_DS']:
            y, p = frame.measured, frame[model]
            scores.append(dict(scope='pooled' if frame is predictions else 'block',
                               top=frame.top.min(), base=frame.base.max(), model=model,
                               n=len(y), MAE=mean_absolute_error(y, p),
                               RMSE=np.sqrt(mean_squared_error(y, p)),
                               R2=r2_score(y, p) if y.nunique() > 1 else np.nan))
    return predictions, pd.DataFrame(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    for key, default in [('md','MD'), ('target','NK'), ('density','RHOB'),
                         ('gamma','GR'), ('caliper','DS')]:
        parser.add_argument('--'+key, default=default)
    parser.add_argument('--rt', nargs='+', default=['BK'])
    parser.add_argument('--interval', nargs=2, type=float, required=True)
    parser.add_argument('--width', type=float, default=30)
    parser.add_argument('--buffer', type=float, default=5)
    parser.add_argument('--null', nargs='+', type=float, default=[-999.25,-999,-9999])
    parser.add_argument('--out', default='comparison')
    args = parser.parse_args()
    data = pd.read_csv(args.csv, na_values=args.null)
    pred, scores = compare(data, args.md, args.target, args.density, args.gamma,
                           args.rt, args.caliper, *args.interval, args.width, args.buffer)
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder/'predictions.csv', folder/'comparison.csv']
    if Path(args.csv).resolve() in [p.resolve() for p in paths]:
        parser.error('Choose an output directory separate from the input.')
    pred.to_csv(paths[0], index=False)
    scores.to_csv(paths[1], index=False)
    print(scores.to_string(index=False))
