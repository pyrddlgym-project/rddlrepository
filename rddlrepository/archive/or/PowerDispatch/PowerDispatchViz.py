import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from pyRDDLGym.core.compiler.model import RDDLPlanningModel
from pyRDDLGym.core.visualizer.viz import BaseViz

BACKGROUND = '#f2f4f6'
GROUND = '#e9edf0'
TEXT = '#37474f'
NOTE = '#78909c'
BUS = '#546e7a'
LOAD = '#5c6bc0'
GEN = '#fb8c00'
GEN_EMPTY = '#fff3e0'
GEN_EDGE = '#e65100'
OVERLOAD = '#8e0000'
PROFILE = '#cfd8dc'

# the color of a line by its flow as a fraction of its rating; overloaded lines are darker still
LOADING = LinearSegmentedColormap.from_list(
    'loading', [(0.0, '#c8e6c9'), (0.5, '#66bb6a'), (0.8, '#fdd835'), (1.0, '#e53935')])


def _layout(n, edges, iterations=300):
    '''Positions of the buses in the unit square: classical scaling of the hop distances between
    buses, then stress majorization (SMACOF) weighted by distance^-2, so that near buses keep their
    distances best. Deterministic, and needs nothing but numpy.'''
    if n == 1:
        return np.full((1, 2), 0.5)
    adj = [[] for _ in range(n)]
    for (i, j) in edges:
        if i != j:
            adj[i].append(j)
            adj[j].append(i)
    d = np.full((n, n), np.inf)
    for s in range(n):
        d[s, s], frontier = 0, [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if d[s, v] == np.inf:
                        d[s, v] = d[s, u] + 1
                        nxt.append(v)
            frontier = nxt
    d[d == np.inf] = d[d < np.inf].max() + 1             # parts of a split network sit apart

    # classical scaling to start
    J = np.eye(n) - 1.0 / n
    vals, vecs = np.linalg.eigh(-0.5 * J @ (d ** 2) @ J)
    X = vecs[:, -2:] * np.sqrt(np.maximum(vals[-2:], 1e-9))

    # SMACOF
    w = np.zeros_like(d)
    off = ~np.eye(n, dtype=bool)
    w[off] = d[off] ** -2.0
    V = np.diag(w.sum(axis=1)) - w
    Vinv = np.linalg.pinv(V)
    for _ in range(iterations):
        dist = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        ratio = np.zeros_like(d)
        ratio[off] = w[off] * d[off] / np.maximum(dist[off], 1e-12)
        B = np.diag(ratio.sum(axis=1)) - ratio
        X = Vinv @ B @ X

    # landscape, in the unit square
    X -= X.mean(axis=0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    X = X @ vt.T
    X -= X.min(axis=0)
    return X / max(X.max(), 1e-12)


class PowerDispatchVisualizer(BaseViz):
    '''Draws the network, with the lines colored by their flow as a fraction of their rating, the
    generators as gauges of their output, and the loads as circles of their size.

    A state holds the output of each generator in the previous hour, and the hour and load errors of
    the next. The picture shows the grid at the start of the hour: the loads of this hour, met by the
    generators at the outputs they held, so that the flows are those this hour would have if the
    generators kept their outputs (with any mismatch taken up at the slack bus, as in the domain).
    '''

    def __init__(self, model: RDDLPlanningModel, figure_size=(10.5, 6.6), wait_time=100) -> None:
        self._model = model
        self._wait_time = wait_time
        self._buses = model.type_to_objects['bus']
        self._gens = model.type_to_objects['gen']
        self._lines = model.type_to_objects['line']
        self._hours = model.type_to_objects['hour']
        nf = model.ground_vars_with_values(model.non_fluents)
        g1 = lambda name, a: float(nf[RDDLPlanningModel.ground_var(name, [a])])
        g2 = lambda name, a, b: nf[RDDLPlanningModel.ground_var(name, [a, b])]

        B, L = len(self._buses), len(self._lines)
        index = {b: k for (k, b) in enumerate(self._buses)}
        self._ends = []
        for l in self._lines:
            ends = [index[b] for b in self._buses if g2('FROM', l, b)] + \
                   [index[b] for b in self._buses if g2('TO', l, b)]
            self._ends.append(ends[:2] if len(ends) >= 2 else [0, 0])
        self._ends = np.array(self._ends, dtype=int).reshape(L, 2)
        self._gen_bus = np.array([next((index[b] for b in self._buses if g2('GEN-BUS', g, b)), 0)
                                  for g in self._gens], dtype=int)
        self._ptdf = np.array([[float(g2('PTDF', l, b)) for b in self._buses] for l in self._lines]).reshape(L, B)
        self._offset = np.array([g1('FLOW-OFFSET', l) for l in self._lines])
        self._rating = np.array([g1('RATING', l) for l in self._lines])
        self._pmin = np.array([g1('PMIN', g) for g in self._gens])
        self._pmax = np.array([g1('PMAX', g) for g in self._gens])
        self._cost = np.array([[g1(c, g) for c in ('COST-QUAD', 'COST-LIN', 'COST-FIXED')] for g in self._gens])
        self._peak = np.array([g1('PEAK-LOAD', b) for b in self._buses])
        self._shunt = np.array([g1('SHUNT-LOAD', b) for b in self._buses])
        self._factor = np.array([g1('LOAD-FACTOR', h) for h in self._hours])
        self._cap = np.bincount(self._gen_bus, weights=self._pmax, minlength=B)

        # sizes in the scene: by the distance between neighbouring buses
        self._pos = _layout(B, self._ends)
        span = self._pos.max(axis=0)
        lengths = np.linalg.norm(self._pos[self._ends[:, 0]] - self._pos[self._ends[:, 1]], axis=1)
        unit = min(0.09, 0.45 * float(np.median(lengths[lengths > 0])) if np.any(lengths > 0) else 0.09)
        self._gen_side = unit * np.sqrt(self._cap / max(self._cap.max(), 1e-12))
        peak = self._peak * self._factor.max() + self._shunt
        self._load_unit = unit * 0.5 / np.sqrt(max(peak.max(), 1e-12))
        r = self._rating[np.isfinite(self._rating)]
        rmax = r.max() if len(r) else 1.0
        self._width = (0.6 + 2.6 * np.sqrt(np.minimum(self._rating, rmax) / rmax)) * min(1.0, 3.0 / np.sqrt(max(L / 10, 1)))

        # the layout
        self.fig = plt.figure(figsize=figure_size)
        self.fig.patch.set_facecolor(BACKGROUND)
        w, h = figure_size
        box_w, box_h = 0.70, 0.94
        aspect = (box_h * h) / (box_w * w)
        pad = 1.5 * unit
        half_w = max(span[0] / 2 + pad, (span[1] / 2 + pad) / aspect)
        cx, cy = span / 2
        self.ax = self.fig.add_axes([0.01, 0.03, box_w, box_h])
        self.ax.set_xlim(cx - half_w, cx + half_w)
        self.ax.set_ylim(cy - half_w * aspect, cy + half_w * aspect)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self.ax.add_patch(patches.FancyBboxPatch(
            (cx - half_w, cy - half_w * aspect), 2 * half_w, 2 * half_w * aspect,
            boxstyle=f'round,pad=0,rounding_size={0.04 * half_w}', facecolor=GROUND, edgecolor='none', zorder=0))
        self.ax.scatter(self._pos[:, 0], self._pos[:, 1], s=max(2.0, 18.0 / np.sqrt(B)), color=BUS, zorder=3,
                        linewidths=0)

        pw = 0.27
        self.panel = self.fig.add_axes([0.725, 0.03, pw, 0.94])
        self._ph = 0.94 * h / (pw * w)
        self.panel.set_xlim(0, 1)
        self.panel.set_ylim(0, self._ph)
        self.panel.set_aspect('equal')
        self.panel.axis('off')
        self._draw_panel()

    # ===== pictures =====

    def _gauge(self, ax, x, y, side, fraction, zorder=5):
        '''A square of the capacity, filled from the bottom to the output.'''
        return [ax.add_patch(patches.Rectangle((x - side / 2, y - side / 2), side, side, facecolor=GEN_EMPTY,
                                               edgecolor=GEN_EDGE, linewidth=0.8, zorder=zorder)),
                ax.add_patch(patches.Rectangle((x - side / 2, y - side / 2), side, side * fraction,
                                               facecolor=GEN, edgecolor='none', zorder=zorder + 0.1))]

    def _draw_panel(self):
        p, top = self.panel, self._ph
        p.text(0.0, top - 0.02, 'Power dispatch', fontsize=15, fontweight='bold', color=TEXT, va='top')
        p.text(0.0, top - 0.24, 'Meet the load at least cost\nwithin the ratings of the lines',
               fontsize=9.5, color=TEXT, va='top')

        # the legend
        y = top - 1.35
        self._gauge(p, 0.13, y, 0.12, 0.6)
        p.text(0.3, y, 'Generator: capacity,\nfilled to its output', fontsize=9.5, color=TEXT, va='center')
        y -= 0.22
        p.add_patch(patches.Circle((0.13, y), 0.055, facecolor=LOAD, edgecolor='none', alpha=0.55))
        p.text(0.3, y, 'Load', fontsize=9.5, color=TEXT, va='center')
        y -= 0.22
        for (k, f) in enumerate(np.linspace(0, 1, 30)):
            p.add_patch(patches.Rectangle((0.03 + 0.2 * k / 30, y - 0.03), 0.2 / 30 + 0.001, 0.06,
                                          facecolor=LOADING(f), edgecolor='none'))
        p.add_patch(patches.Rectangle((0.235, y - 0.03), 0.03, 0.06, facecolor=OVERLOAD, edgecolor='none'))
        p.text(0.3, y, 'Line flow, 0 to 100%\nof its rating, and over', fontsize=9.5, color=TEXT, va='center')
        p.text(0.0, y - 0.15, 'Flows if the generators kept\ntheir outputs of the last hour',
               fontsize=8.5, color=NOTE, va='top', style='italic')

    # ===== each frame =====

    def convert2img(self, fig):
        data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        return Image.fromarray(data[:, :, :3])

    def render(self, state):
        get = lambda name, obj: float(state[RDDLPlanningModel.ground_var(name, [obj])])
        output = np.array([get('output', g) for g in self._gens])
        error = np.array([get('error', b) for b in self._buses])
        now = np.array([get('now', h) for h in self._hours])
        hour = int(np.argmax(now)) if now.any() else 0
        load = self._peak * float(now @ self._factor) * np.maximum(0.0, 1.0 + error) + self._shunt
        gen = np.bincount(self._gen_bus, weights=output, minlength=len(self._buses))
        flow = self._ptdf @ (gen - load) + self._offset
        loading = np.abs(flow) / np.maximum(self._rating, 1e-12)
        cost = float(np.sum(self._cost[:, 0] * output ** 2 + self._cost[:, 1] * output + self._cost[:, 2]))

        artists = []
        colors = [OVERLOAD if f > 1 + 1e-9 else LOADING(f) for f in loading]
        segments = self._pos[self._ends]
        order = np.argsort(loading)                      # the most loaded lines on top
        artists.append(self.ax.add_collection(LineCollection(
            segments[order], colors=[colors[k] for k in order], linewidths=self._width[order],
            capstyle='round', zorder=2)))
        circles = [patches.Circle(self._pos[k], self._load_unit * np.sqrt(v))
                   for (k, v) in enumerate(load) if v > 0]
        artists.append(self.ax.add_collection(PatchCollection(circles, facecolor=LOAD, edgecolor='none',
                                                              alpha=0.45, zorder=4)))
        for k in np.flatnonzero(self._cap > 0):
            artists.extend(self._gauge(self.ax, *self._pos[k], self._gen_side[k],
                                       min(max(gen[k] / self._cap[k], 0.0), 1.0)))

        # the hour, on the daily profile, and the totals
        p, top = self.panel, self._ph
        H = len(self._factor)
        x0, w, y0, hgt = 0.03, 0.9, top - 0.98, 0.32
        bars = [patches.Rectangle((x0 + w * t / H, y0), w / H * 0.8, hgt * self._factor[t] / self._factor.max())
                for t in range(H)]
        artists.append(p.add_collection(PatchCollection(
            bars, facecolor=[GEN if t == hour else PROFILE for t in range(H)], edgecolor='none')))
        artists.append(p.text(0.0, top - 0.55, f'Hour {hour % 24}:00 to {(hour + 1) % 24}:00', fontsize=11,
                              color=TEXT, va='top', fontweight='bold'))
        artists.append(p.text(0.0, y0 - 0.06, f'Load {load.sum():,.0f} MW\nGeneration {output.sum():,.0f} MW\n'
                                              f'Cost ${cost:,.0f}/h', fontsize=9.5, color=TEXT, va='top'))

        self.fig.canvas.draw()
        img = self.convert2img(self.fig)
        for artist in artists:
            artist.remove()
        return img
