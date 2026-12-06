"""Runs on the Windows PC under ADS's bundled Python (ADS 2025: tools\\python\\python.exe).

    python.exe ds2csv.py sim  board.net    -> runs hpeesofsim via keysight.edatoolbox (it sets HPEESOF_DIR, SIMARCH,
                                              PATH incl. tools\\python), writes board.ds + board.log, then the CSVs
    python.exe ds2csv.py csv  board.ds     -> board_<block>.csv, one per variable block (complex as .re/.im columns)
"""
import re
import sys
from pathlib import Path


def to_csv(path):
    from keysight.ads import dataset
    path = Path(path).resolve()
    ds = dataset.open(path)
    for name in ds.varblock_names:
        df = ds[name].to_dataframe().reset_index()
        for col in list(df.columns):
            if df[col].dtype.kind == 'c':
                v = df[col].to_numpy()
                i = df.columns.get_loc(col)
                df[col] = v.real
                df.insert(i + 1, f'{col}.im', v.imag)
                df = df.rename(columns={col: f'{col}.re'})
        out = path.with_name(f"{path.stem}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}.csv")
        df.to_csv(out, index=False)
        print('wrote', out.name, df.shape)


def sim(netlist):
    from keysight.edatoolbox import ads
    netlist = Path(netlist).resolve()
    wd = netlist.parent
    try:
        ads.CircuitSimulator().run_netlist(netlist.read_text(), output_dir=str(wd), working_dir=str(wd),
                                           netlist_file=str(wd / f'{netlist.stem}.ckt'),
                                           output_file=str(wd / f'{netlist.stem}.log'), dataset_name=netlist.stem)
    except Exception as e:
        print(f'SIMULATION FAILED: {type(e).__name__}: {e}')
        sys.exit(2)
    ds = wd / f'{netlist.stem}.ds'
    if not ds.exists():
        print('SIMULATION FAILED: no dataset written; files:', [p.name for p in wd.iterdir()])
        sys.exit(3)
    to_csv(ds)


if __name__ == '__main__':
    {'sim': sim, 'csv': to_csv}[sys.argv[1]](sys.argv[2])
