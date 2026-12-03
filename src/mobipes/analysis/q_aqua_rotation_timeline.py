from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('results/vpm/figure_reproduction')
OUT = ROOT / 'q_aqua_2b_to_3b_examples'


def draw_scan(fig, distance=False, letter=None, title=None):
    coordinates = pd.read_csv(ROOT / 'representative_structure.csv')[['x', 'y', 'z']].to_numpy().reshape(3, 3, 3)
    scan = pd.read_csv(ROOT / 'representative_scan.csv')
    if distance:
        scan = scan.query('angle_deg == 0').rename(columns={'angle_deg': 'rotation_deg', 'shift_A': 'angle_deg'})
    else:
        scan = scan.query('shift_A == 0 and -150 <= angle_deg <= 150')
        reference = ROOT / 'official_reference_curve.csv'
        if reference.is_file():
            scan = scan.merge(pd.read_csv(reference), on='angle_deg', validate='one_to_one')
    original = pd.read_csv(ROOT / 'mechanistic_test_points.csv').set_index('id').loc[21319, 'reference']
    center = coordinates[:, 0].mean(0)
    _, _, basis = np.linalg.svd(coordinates[:, 0] - center)
    axis = coordinates[2, 0] - coordinates[:2, 0].mean(0)
    axis /= np.linalg.norm(axis)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 18 if letter else 13, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': 'black', 'pdf.fonttype': 42})
    energy = fig.add_axes([.085, .16, .905, .66] if letter else [.125, .12, .85, .75])
    angles = tuple(scan.angle_deg.iloc[np.linspace(0, len(scan)-1, 7).round().astype(int)]) if distance else (-120, -80, -40, 0, 40, 80, 120)
    limits = (-.5, 4.5) if distance else (-150, 150)
    distances = []
    for angle in angles:
        radians = np.deg2rad(angle)
        frame = coordinates.copy()
        offset = frame[2, 1:] - frame[2, 0]
        frame[2, 1:] = (frame[2, 0] + offset*np.cos(radians) + np.cross(axis, offset)*np.sin(radians)
                        + (offset @ axis)[:, None]*axis*(1-np.cos(radians)))
        if distance:
            frame = coordinates.copy()
            frame[2] += angle * axis
            distances.append(np.linalg.norm(frame[2, 0]-frame[:2, 0], axis=1))
        xy = (frame-center) @ basis[:2].T
        left, width = (.085, .905) if letter else (.125, .85)
        x = left + width*(angle-limits[0])/(limits[1]-limits[0])
        shape = fig.add_axes([x-.053, .65 if letter else .69, .106, .115])
        for left, right in ((0,1),(0,2),(1,2)):
            shape.plot(*xy[[left,right],0].T, ':', color='#ABACB8', lw=1)
        for i, molecule in enumerate(xy):
            color = '#00786F' if i == 2 else '#4B4D58'
            for hydrogen in molecule[1:]:
                shape.plot(*np.stack((molecule[0], hydrogen)).T, color=color, lw=1.7)
            shape.scatter(*molecule[1:].T, s=18 if letter else 22, color='white', edgecolor=color, zorder=3)
            shape.scatter(*molecule[0], s=43 if letter else 51, color='#A44973', edgecolor=color, zorder=4)
        shape.set(xlim=(-3.2,3.2), ylim=(-2.5,2.5), aspect='equal', title=f'{angle:+.0f}°' if angle else '0°')
        if distance:
            shape.set(xlim=(-4.1, 6.0), ylim=(-4.2, 4.2),
                      title=f'{angle:.2f} Å shift')
            ac, bc = distances[-1]
            shape.text(.5, -.025, f'A–C {ac:.2f} Å\nB–C {bc:.2f} Å',
                       transform=shape.transAxes, ha='center', va='top', fontsize=14 if letter else 11)
        shape.title.set_fontsize(14 if letter else 10)
        shape.axis('off')
    energy.set(xlim=limits, xticks=angles, xlabel='Displacement of water C (Å)' if distance else 'Rotation angle of water C (°)',
               ylabel='3B energy (kcal/mol)' if letter else 'Nonadditive 3B energy (kcal/mol)')
    energy.grid(axis='y', color='#E9E8EE')
    for angle in angles:
        energy.axvline(angle, color='#E9E8EE', lw=.8, zorder=0)
    for key,label,color,style in [('official_fitted_3b','q-AQUA fitted 3B','#41434F',':'),
                                 ('direct','EquiformerV2','#535594','--'),('full','MobiPES','#00786F','-')]:
        if key not in scan:
            continue
        energy.plot(scan.angle_deg, scan[key], style, color=color, lw=1.8, label=label)
        frames = scan[scan.angle_deg.isin(angles)]
        energy.scatter(scan.angle_deg, scan[key], s=8, color=color, alpha=.55, zorder=3)
        energy.scatter(frames.angle_deg, frames[key], s=20, color=color, zorder=4)
    energy.scatter(0,original,marker='D',s=27,c='black',label='CCSD(T) label',zorder=5)
    energy.legend(frameon=False, loc='lower right' if distance and letter else 'upper right', bbox_to_anchor=(.995, .06 if distance and letter else (.61 if distance else .71)), ncol=2, fontsize=14 if letter else 11)
    fig.text(.002 if letter else .025, .965, letter or ('b' if distance else 'a'), fontsize=16, weight='bold', va='top')
    fig.suptitle(title or ('Water trimer along a separation scan' if distance else 'Water trimer along a rotation scan'), weight='bold', fontsize=19 if letter else 13, y=.975)
    fig.text(.535,.865 if letter else .901,'A and B fixed · C moves outward at fixed orientation' if distance else 'A and B fixed · C rotates about its oxygen',ha='center',color='#41434F')
    name = 'distance' if distance else 'rotation'
    frames = scan[scan.angle_deg.isin(angles)].copy()
    if distance:
        frames = frames.rename(columns={'angle_deg': 'shift_A'})
        frames[['AC_OO_A', 'BC_OO_A']] = distances
        frames['AB_OO_A'] = np.linalg.norm(coordinates[0, 0]-coordinates[1, 0])
    OUT.mkdir(parents=True, exist_ok=True)
    frames.to_csv(OUT/f'{name}_keyframes.csv',index=False)
    return energy


def main():
    fig = plt.figure(figsize=(9.2, 10.2))
    panels = fig.subfigures(2, 1, hspace=.02)
    axes = [draw_scan(panels[0]), draw_scan(panels[1], distance=True)]
    limits = [ax.get_ylim() for ax in axes]
    low = min(bottom for bottom, _ in limits)
    high = max(top for _, top in limits)
    for ax in axes:
        ax.set_ylim(low, high + .55 * (high - low))
    for extension in ('pdf', 'png'):
        fig.savefig(OUT / f'q_AQUA_angle_distance_timeline.{extension}',
                    dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
