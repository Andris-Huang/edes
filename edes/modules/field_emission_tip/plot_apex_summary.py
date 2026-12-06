"""Apex radius vs etch recipe for the 0.1 mm W tip batch (SEM 11/03/2026).

Radius = half the diameter of the circle drawn on each SEM image (Zeiss "Da" measurement). Error bar =
+-2 px of that image (pixel size from the tif metadata): the circle is placed by hand on an edge that is
blurred over a few pixels, so its radius is uncertain by about one edge width.
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from edes.utils.plotting import big_plt_font, plot_ax_errbar

FOLDER = '/home/electron/data/tip_11032026'
ERR_PX = 2

# label: (category index, drawn diameter Da in nm, pixel size in nm)
TIPS = {
    'B4': (0, 67.91, 1.997), 'B3': (0, 177.6, 8.878), 'A7': (0, 61.21, 1.530), 'A6': (0, 90.40, 4.109),
    'A5': (0, 36.22, 1.132),
    'B8': (1, 190.9, 5.614), 'B7': (1, 119.5, 3.516), 'B6': (1, 75.71, 5.408), 'B5': (1, 117.2, 2.791),
    'A4': (2, 129.4, 5.880), 'A3': (2, 160.0, 3.479), 'A2': (2, 121.8, 3.807),  # A2: sharper prong (Da2)
    'A1': (3, 204.9, 11.38), 'B2': (3, 2869., 19.65), 'B1': (3, 188.5, 7.251), 'A8': (3, 115.4, 2.886),
}
CATS = ['DC\n(wire positively\nbiased)', '1 kHz sine\n4.1-5 Vpp constant',
        '1 kHz sine\n6.15 Vpp start,\nramping down', '60 Hz sine\n2.3-3.5 Vpp start,\nramping down']

rows = []
big_plt_font()
fig, ax = plt.subplots(figsize=(11, 7))
for c in range(len(CATS)):
    names = [k for k, v in TIPS.items() if v[0] == c]
    r = np.array([TIPS[k][1] / 2 for k in names])
    err = np.array([ERR_PX * TIPS[k][2] for k in names])
    x = c + np.linspace(-0.22, 0.22, len(names))
    plot_ax_errbar(ax, x, r, err, fmt='o', color=f'C{c}', ms=9, capsize=3)
    for xi, ri, k in zip(x, r, names):
        ax.annotate(k, (xi, ri), xytext=(6, 0), textcoords='offset points', fontsize=12, va='center')
    rows += [[k, TIPS[k][1], TIPS[k][2], f'{ri:.1f}', f'{e:.1f}'] for k, ri, e in zip(names, r, err)]
    med = np.median(r)
    ax.hlines(med, c - 0.35, c + 0.35, color=f'C{c}', lw=2)
    ax.annotate(f'median\n{med:.0f} nm', (c - 0.35, med), xytext=(-4, 0), textcoords='offset points',
                ha='right', va='center', fontsize=11, color=f'C{c}')
ax.axhline(100, color='k', ls='--', lw=1)
ax.text(3.45, 105, 'target 100 nm', ha='right', va='bottom', fontsize=12)
ax.set_yscale('log')
ax.set_ylim(10, 2000)
ax.set_xlim(-0.75, 3.5)
ax.set_xticks(range(len(CATS)))
ax.set_xticklabels(CATS, fontsize=13)
ax.set_ylabel('apex radius (nm)')
ax.set_title('Less H$_2$ bubbling on the wire, sharper tip:\n'
             'DC (wire positively biased) gives the smallest apex radius', fontsize=16)
ax.text(0.02, 0.98, 'swept: waveform / recipe\nfixed: 0.1 mm W, ~2 mm immersed, 15 mm tube,\n'
        'output off at drop; dropped piece (A8 = upper stub)\n'
        f'r = drawn circle / 2; bars = $\\pm${ERR_PX} px of each image',
        transform=ax.transAxes, va='top', fontsize=11, bbox=dict(fc='white', ec='0.7'))
plt.tight_layout()
plt.savefig(f'{FOLDER}/apex_radius_vs_recipe.png', dpi=150)

with open(f'{FOLDER}/apex_radius.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['label', 'drawn_diameter_nm', 'pixel_nm', 'r_nm', f'r_err_nm_{ERR_PX}px'])
    w.writerows(rows)
print(f'{FOLDER}/apex_radius_vs_recipe.png')
