# numinflationpbh

Code and configs for *Reassessing primordial black hole dark matter from critical Higgs
inflation* (D. M. Navia Rojas, V. H. Cárdenas).

## Install

```bash
conda env create -f environment.yml
conda activate chi-pbh
pip install -e .
make -C fortran
```

## Run

```bash
python scripts/plot_potential.py        # Fig. 1
python scripts/plot_mass_function.py    # Figs. 2-4, Tables I and II
python scripts/plot_ns_mass.py          # Fig. 5
```

Output goes to `outputs/`.

## Configs

- `stellar.json`, `subsolar.json`, `asteroid.json`: the Table I runs.
- `ns_mass_points.jsonl`: the points of Fig. 5, one per line.
- `printed_couplings.json`: the couplings as printed in Ezquiaga et al. (2018), with which
  inflation does not end.

Main fields: `inflection.x_c` and `model_params.c` set the potential shape,
`inflection.beta` the detuning from the exact inflection point, `pipeline.N_star` the
e-folds from pivot exit to the end of inflation, `zeta_c` the collapse threshold.

## Credits

- Background and Mukhanov–Sasaki solvers adapted from
  [NumDynInflation](https://github.com/bhattsiddharth/NumDynInflation) (Bhatt et al.,
  arXiv:2212.00529), CC BY 4.0.
- Bounds in `data/PBHbounds/` from [PBHbounds](https://github.com/bradkav/PBHbounds)
  (B. J. Kavanagh), MIT.

Everything else is MIT (`LICENSE`).
