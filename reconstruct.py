"""Reconstruct missing neutron log samples in one depth-aligned well."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def demo():
    """Synthetic correlated logs for a software smoke test only."""
    rng = np.random.default_rng(42)
    z = np.arange(15000, 18000) / 10
    n = len(z)
    def layers():
        return np.interp(z, z[::35], rng.random(len(z[::35])))
    clay, pore, water = layers(), .06 + .21*layers(), .4 + .6*layers()
    noise = lambda s: rng.normal(0, s, n)
    nk = pore + .24*clay - .13*(1-water)**2 + noise(.01)
    nk[(z >= 1720) & (z < 1740)] = np.nan
    return pd.DataFrame(dict(MD=z.round(2), GR=20+110*clay+noise(3),
        RHOB=2.65-1.65*pore-.12*clay+noise(.02),
        BK=.12/(pore*water)**2 * np.exp(noise(.1)), NK=nk, DS=216+12*clay+noise(2)))


def validate_depth(depth):
    """Reject unusable depth axes before selecting any depth intervals."""
    if not np.isfinite(depth).all() or not (np.diff(depth) > 0).all():
        raise ValueError("MD must be finite and strictly increasing.")


def reconstruct(df, md, target, density, gamma, resistivity, interval, buffer, caliper=None, *, refit=True):
    cols = [md, target, density, gamma, *resistivity]
    if caliper is not None:
        cols.append(caliper)
    if len(set(cols)) != len(cols) or not resistivity:
        raise ValueError("Select distinct columns including at least one resistivity.")
    reserved = ['NK_MODEL', 'NK_FILLED', 'NK_SOURCE', 'NK_OOD']
    if set(reserved).intersection(df):
        raise ValueError("Output columns already exist.")
    a = df[cols].apply(pd.to_numeric, errors='raise').to_numpy(float)
    z, y = a[:, 0], a[:, 1]
    validate_depth(z)
    if np.isinf(y).any():
        raise ValueError("Replace infinite target values with blanks.")
    x = a[:, 2:].copy()
    valid = np.isfinite(x).all(axis=1) & (x[:, 2:] > 0).all(axis=1)
    # Only the resistivity channels use a log transform. Diameter stays linear.
    rt = slice(2, 2 + len(resistivity))
    x[valid, rt] = np.log10(x[valid, rt])
    known = valid & np.isfinite(y)
    lo, hi = interval
    if not (lo < hi and buffer >= 0):
        raise ValueError("Check holdout limits and buffer.")
    test = known & (z >= lo) & (z < hi)
    train = known & ((z < lo-buffer) | (z >= hi+buffer))
    if train.sum() < 50 or test.sum() < 10 or np.std(y[train]) == 0:
        raise ValueError("Need >=50 variable training rows and >=10 measured test rows.")

    def fit(mask, predict, baseline=False):
        scale = StandardScaler().fit(x[mask])
        mean, std = y[mask].mean(), y[mask].std()
        model = Ridge(alpha=1) if baseline else MLPRegressor(
            hidden_layer_sizes=(32, 16), activation='tanh', solver='adam',
            max_iter=500, random_state=42, learning_rate_init=.003,
            n_iter_no_change=25)
        model.fit(scale.transform(x[mask]), (y[mask]-mean)/std)
        return mean + std*model.predict(scale.transform(x[predict]))

    scores = []
    for name, pred in [('Mean', np.full(test.sum(), y[train].mean())),
                       ('Ridge', fit(train, test, True)), ('MLP', fit(train, test))]:
        scores.append(dict(model=name, train=train.sum(), test=test.sum(),
            MAE=mean_absolute_error(y[test], pred),
            RMSE=np.sqrt(mean_squared_error(y[test], pred)),
            R2=r2_score(y[test], pred) if np.ptp(y[test]) else np.nan))
        if name == 'MLP':
            audit = pd.DataFrame(dict(MD=z[test], measured=y[test], predicted=pred))
    if not refit:
        return None, pd.DataFrame(scores), audit
    # Refit on all complete rows only after blind scoring.
    p = np.full(len(z), np.nan)
    p[valid] = fit(known, valid)
    out = df.copy()
    out['NK_MODEL'] = p
    out['NK_FILLED'] = np.where(np.isnan(y), p, y)
    out['NK_SOURCE'] = np.select([np.isfinite(y), valid],
                                 ['measured', 'predicted'], default='missing')
    out['NK_OOD'] = valid & ((x < x[known].min(0)) | (x > x[known].max(0))).any(1)
    return out, pd.DataFrame(scores), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', help='Omit for synthetic demo')
    for key, default in [('md','MD'), ('target','NK'), ('density','RHOB'), ('gamma','GR')]:
        parser.add_argument('--'+key, default=default)
    parser.add_argument('--rt', nargs='+', default=['BK'])
    parser.add_argument('--caliper', help='Optional positive borehole diameter column')
    parser.add_argument('--holdout', nargs=2, type=float)
    parser.add_argument('--buffer', type=float, default=5)
    parser.add_argument('--null', nargs='+', type=float, default=[-999.25, -999, -9999])
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    if args.csv and not args.holdout:
        parser.error('Choose a measured interval with --holdout TOP BASE')
    df = pd.read_csv(args.csv, na_values=args.null) if args.csv else demo()
    out, scores, audit = reconstruct(df, args.md, args.target, args.density,
        args.gamma, args.rt, args.holdout or [1600, 1630], args.buffer, args.caliper)
    folder = Path(args.out)
    folder.mkdir(exist_ok=True, parents=True)
    for name, frame in [('logs',out), ('metrics',scores), ('blind',audit)]:
        path = folder / (name+'.csv')
        if args.csv and path.resolve() == Path(args.csv).resolve():
            parser.error('Choose an output directory separate from the input.')
        frame.to_csv(path, index=False)
    print(scores.to_string(index=False))
    print(out.NK_SOURCE.value_counts())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 8), layout='constrained')
    ax.plot(audit.measured, audit.MD, color='#24384a', label='Measured')
    ax.plot(audit.predicted, audit.MD, color='#dc652e', label='MLP', lw=1.3)
    ax.set(title=('Synthetic demo • ' if not args.csv else '')+'Blind interval',
           xlabel=args.target+' (input units)', ylabel=args.md+' (m)')
    ax.invert_yaxis()
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(folder/'blind.png', dpi=140)


if __name__ == '__main__':
    main()
