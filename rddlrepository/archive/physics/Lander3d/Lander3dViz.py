import math

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull, QhullError

from pyRDDLGym.core.compiler.model import RDDLPlanningModel
from pyRDDLGym.core.visualizer.viz import BaseViz

# the gauges and text around the scene, on white as in the other domains
LANDER_COLOR = '#1565c0'
GOOD_COLOR = '#2e7d32'
WARNING_COLOR = '#ff8f00'
BAD_COLOR = '#c62828'
TRACK_COLOR = '#eceff1'
TEXT_COLOR = '#37474f'

# the scene is in space, so its colors must stand out on black
SPACE_COLOR = '#000000'
HULL_COLOR = '#42a5f5'
HULL_LANDED_COLOR = '#66bb6a'
HULL_OFF_PAD_COLOR = '#ffb300'
HULL_CRASHED_COLOR = '#ef5350'
LEG_COLOR = '#eceff1'
FLAME_COLOR = '#ff8f00'
PAD_COLOR = '#66bb6a'
GROUND_COLOR = '#78909c'
GROUND_EDGE_COLOR = '#b0bec5'
PATH_COLOR = '#90a4ae'
SCENE_TEXT_COLOR = '#eceff1'

BOTTOM_MARGIN = 0.62
TOP_MARGIN = 0.45
SIDE_MARGIN = 0.15
PANEL_WIDTH = 2.2
PANEL_GAP = 0.2
MIN_SCENE_SIZE = 3.6

# the camera, and how much of the scene the box of the terrain fills
ELEVATION = 28.0
AZIMUTH = -60.0
ZOOM = 1.05

# toward the camera from the scene
CAMERA = np.array([math.cos(math.radians(ELEVATION)) * math.cos(math.radians(AZIMUTH)),
                   math.cos(math.radians(ELEVATION)) * math.sin(math.radians(AZIMUTH)),
                   math.sin(math.radians(ELEVATION))])

# light from above and behind the camera, and how much of the color a face in shadow keeps
LIGHT = np.array([-0.4, -0.6, 1.0]) / np.linalg.norm([-0.4, -0.6, 1.0])
AMBIENT = 0.45

# each cell of the terrain is drawn as this many strips each way, to show how it bends
CELL_STEPS = 4

# the ground is drawn as a block this deep, as a fraction of the width of the terrain
BLOCK_DEPTH = 0.08

# the lander is drawn larger if it would be smaller than this fraction of the width of the terrain
MIN_BODY_FRACTION = 0.05

# the gauges show the descent and drift up to this many times the break speed
SPEED_GAUGE_RANGE = 1.5
WARNING_FRACTION = 0.75
MAX_TILT_GAUGE = 90.0

# an engine below this level is shown as off
VISIBLE_LEVEL = 0.005

# the faces of a flame around its axis
FLAME_SIDES = 8


def _shade(color, normal):
    '''A color lit by LIGHT on a face with the given unit normal, seen from either side.'''
    light = AMBIENT + (1 - AMBIENT) * abs(float(np.dot(normal, LIGHT)))
    return tuple(min(c * light, 1.0) for c in to_rgb(color))


def _unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class Lander3dVisualizer(BaseViz):
    '''Draws the lander over the terrain in three dimensions, with the pads, the path flown, the
    flames of the engines and the shadow of the lander straight below it, and gauges of the descent
    against the break speed, the drift, the tilt against where the legs would tip over, and each
    engine.

    The terrain, pads, body and engines are all read from the instance, and the view holds the
    whole terrain. It grows upward as the lander climbs. Legs that compress on contact go into the
    ground.

    The engines are drawn from the levels in the state, which are those of the last step. The path
    and time are built from the states seen so far, so they require render to be called on every
    step. The state does not hold the time, so it is the number of different states seen multiplied
    by the time step. The tipping angle is for level ground, toward where the lander leans.
    '''

    def __init__(self, model: RDDLPlanningModel,
                 max_size=(9.0, 6.0),
                 wait_time=100) -> None:
        self._model = model
        self._wait_time = wait_time

        nonfluents = model.ground_vars_with_values(model.non_fluents)
        self._nonfluents = nonfluents
        self._axes = model.type_to_objects['axis']
        self._dt = nonfluents['DT']
        self._break_speed = nonfluents['BREAK-SPEED']
        self._duration = model.horizon * self._dt

        self._load_terrain(model)
        self._load_body(model)
        self._load_engines(model)
        self._load_pads(model)

        self._init_state = self._get_state(model.ground_vars_with_values(model.state_fluents))
        self._last_state = None
        self._path = []
        self._top = None

        self._scene_size = max(min(max_size[0] - PANEL_WIDTH - PANEL_GAP - 2 * SIDE_MARGIN,
                                   max_size[1] - BOTTOM_MARGIN - TOP_MARGIN), MIN_SCENE_SIZE)
        self._draw_figure()

    def _value(self, name, objects):
        return float(self._nonfluents[RDDLPlanningModel.ground_var(name, objects)])

    def _vector(self, name, obj):
        return np.array([self._value(name, [obj, a]) for a in self._axes])

    # ==========================================================================
    # READING THE INSTANCE
    # ==========================================================================

    def _load_terrain(self, model):
        nonfluents = self._nonfluents

        def cells(kind, coord):
            lines = model.type_to_objects[kind]
            pairs = [(i, j) for i in lines for j in lines
                     if nonfluents[RDDLPlanningModel.ground_var(f'NEXT-{coord}', [i, j])]]
            return [(i, j, self._value(f'G{coord}', [i]), self._value(f'G{coord}', [j]))
                    for (i, j) in pairs]

        self._xcells = cells('xline', 'X')
        self._ycells = cells('yline', 'Y')
        xs = [x for c in self._xcells for x in c[2:]]
        ys = [y for c in self._ycells for y in c[2:]]
        self._x_range = (min(xs), max(xs)) if xs else (-1.0, 1.0)
        self._y_range = (min(ys), max(ys)) if ys else (-1.0, 1.0)
        heights = [self._value('Z', [i, j])
                   for (a, b, _, _) in self._xcells for i in (a, b)
                   for (c, d, _, _) in self._ycells for j in (c, d)]
        self._z_range = (min(heights), max(heights)) if heights else (0.0, 0.0)
        width = max(self._x_range[1] - self._x_range[0], self._y_range[1] - self._y_range[0])
        self._width = width
        self._base = self._z_range[0] - BLOCK_DEPTH * width

    def _cell_at(self, x, y):
        xcell = next((c for c in self._xcells if c[2] <= x < c[3]), None)
        ycell = next((c for c in self._ycells if c[2] <= y < c[3]), None)
        return xcell, ycell

    def _bilinear(self, xcell, ycell, x, y):
        (i0, i1, x0, x1), (j0, j1, y0, y1) = xcell, ycell
        fx, fy = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
        return ((1 - fx) * (1 - fy) * self._value('Z', [i0, j0]) + fx * (1 - fy) * self._value('Z', [i1, j0])
                + (1 - fx) * fy * self._value('Z', [i0, j1]) + fx * fy * self._value('Z', [i1, j1]))

    def _ground_under(self, x, y):
        xcell, ycell = self._cell_at(x, y)
        if xcell is None or ycell is None:
            return None
        return self._bilinear(xcell, ycell, x, y)

    def _load_body(self, model):
        hull, legs = [], []
        for r in model.type_to_objects['probe']:
            point = self._vector('OFFSET', r)
            is_leg = self._nonfluents[RDDLPlanningModel.ground_var('IS-LEG', [r])]
            (legs if is_leg else hull).append(point)
        self._legs = legs
        self._hull = hull

        # the size of the body, from which everything else that is drawn on it is scaled
        extent = [abs(c) for p in hull + legs for c in p]
        self._body = 2 * max(extent) if extent and max(extent) > 0 else 1.0

        # the hull is drawn as the solid that its probes span, or as a small box if they span none
        try:
            solid = ConvexHull(np.array(hull))
            outline = np.array(hull)
        except (QhullError, ValueError, IndexError):
            outline = 0.3 * self._body * np.array(
                [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
            solid = ConvexHull(outline)
        self._outline = outline
        self._faces = [tuple(s) for s in solid.simplices]
        self._face_normals = [solid.equations[k][:3] for k in range(len(solid.simplices))]

        # the edges between faces that are not flat with each other, so that a box shows its edges
        # and not the triangles that its sides are cut into
        # and not the triangles that its sides are cut into, each with the two faces that it joins
        edges = {}
        for (k, simplex) in enumerate(solid.simplices):
            for m in range(3):
                other = solid.neighbors[k][m]
                if np.dot(solid.equations[k][:3], solid.equations[other][:3]) < 1 - 1e-6:
                    edges[tuple(sorted(np.delete(simplex, m)))] = (k, other)
        self._edges = sorted(edges.items())
        self._hull_low = outline.min(axis=0)
        self._hull_high = outline.max(axis=0)

        # each leg joins the hull at the nearest corner of its outline
        self._leg_roots = [outline[int(np.argmin(((outline - leg) ** 2).sum(axis=1)))] for leg in legs]

        # the body tips over once the center of mass passes over the edge of the polygon of the
        # legs, which is at a distance that depends on the direction of the lean
        self._support = []
        self._leg_depth = -np.mean([leg[2] for leg in legs]) if legs else 0.0
        if len(legs) >= 3 and self._leg_depth > 0:
            try:
                flat = np.array([leg[:2] for leg in legs])
                polygon = flat[ConvexHull(flat).vertices]
                for (p, q) in zip(polygon, np.roll(polygon, -1, axis=0)):
                    normal = _unit(np.array([q[1] - p[1], p[0] - q[0]]))
                    offset = float(np.dot(normal, p))
                    if offset > 0:
                        self._support.append((normal, offset))
            except (QhullError, ValueError):
                self._support = []

    def _tip_angle(self, direction):
        '''The tilt in degrees at which the body tips over when leaning toward the given direction
        in its own frame, or None if it has no polygon of legs to stand on.'''
        reach = [offset / float(np.dot(normal, direction))
                 for (normal, offset) in self._support if np.dot(normal, direction) > 1e-9]
        if not reach:
            return None
        return math.degrees(math.atan2(min(reach), self._leg_depth))

    def _load_engines(self, model):
        self._engines = []
        for e in model.type_to_objects['engine']:
            reversible = bool(self._nonfluents[RDDLPlanningModel.ground_var('REVERSIBLE', [e])])
            self._engines.append({
                'name': e, 'label': e.replace('_', ' ').replace('-', ' ').capitalize(),
                'dir': _unit(self._vector('DIR', e)), 'arm': self._vector('ARM', e),
                'thrust': abs(self._value('THRUST', [e])), 'reversible': reversible})
        strongest = max([e['thrust'] for e in self._engines] + [1e-9])
        for engine in self._engines:
            engine['size'] = math.sqrt(engine['thrust'] / strongest)

    def _load_pads(self, model):
        self._pads = [(self._value('PAD-X', [d]), self._value('PAD-Y', [d]), self._value('PAD-Z', [d]),
                       self._value('PAD-RADIUS', [d])) for d in model.type_to_objects.get('pad', [])]

    def _get_state(self, state):
        def get(name, objects=()):
            return float(state[RDDLPlanningModel.ground_var(name, list(objects))])
        return (tuple(get('pos', [a]) for a in self._axes) + tuple(get('vel', [a]) for a in self._axes)
                + (get('qw'),) + tuple(get('qv', [a]) for a in self._axes)
                + (get('crashed'), get('settled'), get('on-pad'))
                + tuple(get('engine-level', [e['name']]) for e in self._engines))

    @staticmethod
    def _unpack(state):
        pos, vel = np.array(state[0:3]), np.array(state[3:6])
        qw, qv = state[6], np.array(state[7:10])
        skew = np.array([[0, -qv[2], qv[1]], [qv[2], 0, -qv[0]], [-qv[1], qv[0], 0]])
        rotation = (qw ** 2 - qv @ qv) * np.eye(3) + 2 * np.outer(qv, qv) + 2 * qw * skew
        return pos, vel, rotation, state[10], state[11], state[12], state[13:]

    # ==========================================================================
    # DRAWING THE PARTS THAT DO NOT CHANGE
    # ==========================================================================

    def _draw_figure(self):
        size = self._scene_size
        fig_width = size + PANEL_GAP + PANEL_WIDTH + 2 * SIDE_MARGIN
        fig_height = size + BOTTOM_MARGIN + TOP_MARGIN
        self.fig = plt.figure(figsize=(fig_width, fig_height))
        rect = [SIDE_MARGIN / fig_width, BOTTOM_MARGIN / fig_height, size / fig_width, size / fig_height]

        # the frame and the black of space are a flat axes behind the scene
        frame = self.fig.add_axes(rect)
        frame.set_facecolor(SPACE_COLOR)
        frame.set_xticks([])
        frame.set_yticks([])
        for spine in frame.spines.values():
            spine.set_color('#b0bec5')

        self.ax = self.fig.add_axes(rect, projection='3d', computed_zorder=False)
        self.ax.set_axis_off()
        self.ax.set_facecolor(SPACE_COLOR)
        self.ax.view_init(elev=ELEVATION, azim=AZIMUTH)
        self.ax.set_xlim(*self._x_range)
        self.ax.set_ylim(*self._y_range)
        self._update_view(self._init_state[2])

        self._draw_terrain()
        self._draw_pads()
        self._draw_lander()
        self._draw_panel(fig_width, fig_height)

        self.fig.legend(handles=[
            Patch(facecolor=HULL_COLOR, label='Lander'),
            Patch(facecolor=FLAME_COLOR, label='Engine'),
            Line2D([], [], color=PATH_COLOR, linewidth=1.2, label='Path'),
            Patch(facecolor=PAD_COLOR, label='Pad'),
            Patch(facecolor=GROUND_COLOR, edgecolor=GROUND_EDGE_COLOR, label='Ground')
        ], loc='lower center', bbox_to_anchor=(0.5, 0.25 / fig_height), ncol=5, frameon=False,
           fontsize=8.5, columnspacing=1.0, handlelength=1.4)
        self.fig.text(0.5, 0.1 / fig_height,
                      f'A leg arriving faster than {self._break_speed:g}, the hull touching '
                      f'the ground or leaving the terrain is a crash',
                      ha='center', va='bottom', fontsize=9, color=TEXT_COLOR)
        self._title = self.fig.text(0.5, 1 - 0.12 / fig_height, '', ha='center', va='top',
                                    fontsize=13, fontweight='bold')

    def _update_view(self, height):
        '''Raises the top of the view to hold the given height, keeping one scale on all axes.'''
        top = max(self._z_range[1], height) + self._body
        if self._top is not None and top <= self._top:
            return
        self._top = top
        self.ax.set_zlim(self._base, top)
        self.ax.set_box_aspect((self._x_range[1] - self._x_range[0], self._y_range[1] - self._y_range[0],
                                top - self._base), zoom=ZOOM)

    def _draw_terrain(self):
        faces, colors, lines = [], [], []
        for xcell in self._xcells:
            for ycell in self._ycells:
                x0, x1, y0, y1 = xcell[2], xcell[3], ycell[2], ycell[3]
                xs, ys = np.linspace(x0, x1, CELL_STEPS + 1), np.linspace(y0, y1, CELL_STEPS + 1)
                z = [[self._bilinear(xcell, ycell, x, y) for y in ys] for x in xs]
                for a in range(CELL_STEPS):
                    for b in range(CELL_STEPS):
                        quad = np.array([(xs[a], ys[b], z[a][b]), (xs[a + 1], ys[b], z[a + 1][b]),
                                         (xs[a + 1], ys[b + 1], z[a + 1][b + 1]), (xs[a], ys[b + 1], z[a][b + 1])])
                        faces.append(quad)
                        colors.append(_shade(GROUND_COLOR, _unit(np.cross(quad[2] - quad[0], quad[3] - quad[1]))))

                # the lines of the grid run straight along the sides of each cell
                lines += [[(x0, y0, z[0][0]), (x1, y0, z[-1][0])], [(x0, y0, z[0][0]), (x0, y1, z[0][-1])],
                          [(x1, y0, z[-1][0]), (x1, y1, z[-1][-1])], [(x0, y1, z[0][-1]), (x1, y1, z[-1][-1])]]

        # the sides of the block below the edges of the terrain that face the camera, since the
        # others would show through the ground
        camera = CAMERA[:2]
        (left, right), (front, back) = self._x_range, self._y_range
        for (y, outward) in ((front, -1.0), (back, 1.0)):
            ycell = self._ycells_at(y)
            if ycell is None or outward * camera[1] <= 0:
                continue
            for xcell in self._xcells:
                za, zb = self._bilinear(xcell, ycell, xcell[2], y), self._bilinear(xcell, ycell, xcell[3], y)
                faces.append(np.array([(xcell[2], y, za), (xcell[3], y, zb),
                                       (xcell[3], y, self._base), (xcell[2], y, self._base)]))
                colors.append(_shade(GROUND_COLOR, np.array([0.0, outward, 0.0])))
        for (x, outward) in ((left, -1.0), (right, 1.0)):
            xcell = self._xcells_at(x)
            if xcell is None or outward * camera[0] <= 0:
                continue
            for ycell in self._ycells:
                za, zb = self._bilinear(xcell, ycell, x, ycell[2]), self._bilinear(xcell, ycell, x, ycell[3])
                faces.append(np.array([(x, ycell[2], za), (x, ycell[3], zb),
                                       (x, ycell[3], self._base), (x, ycell[2], self._base)]))
                colors.append(_shade(GROUND_COLOR, np.array([outward, 0.0, 0.0])))

        # each face is edged in its own color, which hides the seams between them
        self.ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, edgecolors=colors,
                                                  linewidths=0.3, zorder=1))
        self.ax.add_collection3d(Line3DCollection(lines, colors=GROUND_EDGE_COLOR, linewidths=0.8, zorder=2))

    def _xcells_at(self, x):
        '''The cell across X that holds the given edge of the terrain.'''
        return next((c for c in self._xcells if c[2] <= x <= c[3] and (c[2] == x or c[3] == x)), None)

    def _ycells_at(self, y):
        return next((c for c in self._ycells if c[2] <= y <= c[3] and (c[2] == y or c[3] == y)), None)

    def _draw_pads(self):
        lift = 0.01 * self._body
        angles = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        discs, poles, flags = [], [], []
        pole = 1.5 * self._body
        for (x, y, z, radius) in self._pads:
            discs.append([(x + radius * math.cos(a), y + radius * math.sin(a), z + lift) for a in angles])

            # a flag at the far side of the pad, about as tall as the lander
            fx, fy = x + radius * math.cos(math.radians(AZIMUTH + 180)), y + radius * math.sin(math.radians(AZIMUTH + 180))
            poles.append([(fx, fy, z), (fx, fy, z + pole)])
            flags.append([(fx, fy, z + pole), (fx, fy, z + 0.6 * pole),
                          (fx + 0.5 * pole * math.cos(math.radians(AZIMUTH + 90)),
                           fy + 0.5 * pole * math.sin(math.radians(AZIMUTH + 90)), z + 0.8 * pole)])
        self.ax.add_collection3d(Poly3DCollection(discs, facecolors=PAD_COLOR, edgecolors='none', zorder=3))
        self.ax.add_collection3d(Line3DCollection(poles, colors=LEG_COLOR, linewidths=1, zorder=3))
        self.ax.add_collection3d(Poly3DCollection(flags, facecolors=PAD_COLOR, edgecolors='none', zorder=3))

    def _draw_lander(self):
        self._shadow = Poly3DCollection([], facecolors=(0, 0, 0, 0.45), edgecolors='none', zorder=4)
        self._drop = Line3DCollection([], colors=PATH_COLOR, linewidths=0.8, linestyles=(0, (3, 3)), zorder=4)
        self._path_line, = self.ax.plot([], [], [], color=PATH_COLOR, linewidth=1.2, zorder=5)
        self._flames = Poly3DCollection([], facecolors=FLAME_COLOR, edgecolors='none', zorder=6)
        self._leg_lines = Line3DCollection([], colors=LEG_COLOR, linewidths=2, capstyle='round', zorder=7)
        self._hull_faces = Poly3DCollection([], edgecolors='none', zorder=8)
        self._hull_edges = Line3DCollection([], colors='white', linewidths=0.8, zorder=9)
        for artist in (self._shadow, self._drop, self._flames, self._leg_lines,
                       self._hull_faces, self._hull_edges):
            self.ax.add_collection3d(artist, autolim=False)
        self._scale_note = self.ax.text2D(
            0.01, 0.99, '', transform=self.ax.transAxes, ha='left', va='top', fontsize=8,
            color=SCENE_TEXT_COLOR, zorder=10)

        # which way is which, at the corner of the terrain nearest to the camera
        left, front = self._x_range[0], self._y_range[0]
        arrow = 0.12 * self._width
        z = self._ground_under(left, front)
        z = self._z_range[0] if z is None else z
        self.ax.add_collection3d(Line3DCollection(
            [[(left, front, z), (left + arrow, front, z)], [(left, front, z), (left, front + arrow, z)]],
            colors=SCENE_TEXT_COLOR, linewidths=1, zorder=2))
        self.ax.text(left + 1.25 * arrow, front, z, 'x', color=SCENE_TEXT_COLOR, fontsize=8, zorder=2)
        self.ax.text(left, front + 1.25 * arrow, z, 'y', color=SCENE_TEXT_COLOR, fontsize=8, zorder=2)

    def _draw_panel(self, fig_width, fig_height):
        size = self._scene_size
        panel = self.fig.add_axes([
            (SIDE_MARGIN + size + PANEL_GAP) / fig_width, BOTTOM_MARGIN / fig_height,
            PANEL_WIDTH / fig_width, size / fig_height])
        panel.set_xlim(0, PANEL_WIDTH)
        panel.set_ylim(0, size)
        panel.axis('off')
        self._panel = panel

        # the rows spread out with the height of the scene, within reason
        rows = 3 + len(self._engines)
        pitch = min(size / (rows + 0.5), 0.72)
        top = size
        limit = self._break_speed if self._break_speed > 0 else None
        self._speed_range = SPEED_GAUGE_RANGE * limit if limit else 1.0
        self._descent = self._draw_gauge('Descent', top, [limit / self._speed_range] if limit else [])
        self._drift = self._draw_gauge('Drift', top - pitch, [])
        self._tilt = self._draw_gauge('Tilt', top - 2 * pitch, [])
        bar_y = top - 2 * pitch - 0.36
        self._tip_mark, = panel.plot([], [], color=BAD_COLOR, linewidth=1.5, zorder=3)
        self._tip_mark_y = [bar_y - 0.04, bar_y + 0.18]
        for (k, engine) in enumerate(self._engines):
            engine['gauge'] = self._draw_gauge(engine['label'], top - (3 + k) * pitch, [],
                                               centered=engine['reversible'])
        self._time = panel.text(0, top - rows * pitch, '', ha='left', va='top', fontsize=9, color=TEXT_COLOR)

    def _draw_gauge(self, label, top, marks, centered=False):
        panel = self._panel
        panel.text(0, top, label, ha='left', va='top', fontsize=9, color=TEXT_COLOR)
        value = panel.text(PANEL_WIDTH, top, '', ha='right', va='top', fontsize=9, color=TEXT_COLOR)
        bar_y = top - 0.36
        panel.add_patch(Rectangle((0, bar_y), PANEL_WIDTH, 0.14, facecolor=TRACK_COLOR, edgecolor='none', zorder=1))
        fill = Rectangle((0, bar_y), 0, 0.14, facecolor=LANDER_COLOR, edgecolor='none', zorder=2)
        panel.add_patch(fill)
        if centered:
            panel.plot([PANEL_WIDTH / 2] * 2, [bar_y - 0.03, bar_y + 0.17], color='#b0bec5', linewidth=1, zorder=3)
        for mark in marks:
            panel.plot([mark * PANEL_WIDTH] * 2, [bar_y - 0.04, bar_y + 0.18], color=BAD_COLOR, linewidth=1.5, zorder=3)
        return {'value': value, 'fill': fill, 'centered': centered}

    # ==========================================================================
    # UPDATING
    # ==========================================================================

    def _update_history(self, state):

        # rendering the same state again must not change the path or view
        if state == self._last_state:
            return
        last_state, self._last_state = self._last_state, state

        # an episode ends with a crash or by settling, and can be restarted at any time
        if last_state is None or state == self._init_state or last_state[10] or last_state[11]:
            self._path = []
        self._path.append(state[:3])
        self._update_view(state[2])

    def _set_gauge(self, gauge, fraction, text, color=LANDER_COLOR):
        fraction = max(min(fraction, 1.0), -1.0)
        if gauge['centered']:
            middle = PANEL_WIDTH / 2
            gauge['fill'].set_x(middle + min(fraction, 0.0) * middle)
            gauge['fill'].set_width(abs(fraction) * middle)
        else:
            gauge['fill'].set_width(max(fraction, 0.0) * PANEL_WIDTH)
        gauge['fill'].set_facecolor(color)
        gauge['value'].set_text(text)

    @staticmethod
    def _heading(vx, vy):
        '''Where a horizontal motion goes along the axes of the world, such as +x -y.'''
        speed = math.hypot(vx, vy)
        parts = [f'{"+" if v > 0 else "-"}{axis}' for (axis, v) in (('x', vx), ('y', vy))
                 if abs(v) > 0.38 * speed]
        return ' '.join(parts)

    def _update_gauges(self, state):
        _, vel, rotation, _, _, _, levels = self._unpack(state)

        descent = -vel[2] if vel[2] < 0 else 0.0
        color = LANDER_COLOR
        if self._break_speed > 0:
            if descent > self._break_speed:
                color = BAD_COLOR
            elif descent > WARNING_FRACTION * self._break_speed:
                color = WARNING_COLOR
        text = f'{self._number(descent)}' if vel[2] <= 0 else f'climbing {self._number(vel[2])}'
        self._set_gauge(self._descent, descent / self._speed_range, text, color)

        drift = math.hypot(vel[0], vel[1])
        text = f'{self._number(drift)} toward {self._heading(vel[0], vel[1])}' if drift >= 0.005 else '0.00'
        self._set_gauge(self._drift, drift / self._speed_range, text)

        # the lean is where the vertical points in the frame of the body, turned to the ground
        down = rotation.T @ np.array([0.0, 0.0, -1.0])
        tilt = math.degrees(math.acos(max(min(-down[2], 1.0), -1.0)))
        lean = math.hypot(down[0], down[1])
        limit = self._tip_angle(down[:2] / lean) if lean > 1e-9 else None
        if limit is None:
            limit = min((a for a in (self._tip_angle(np.array([math.cos(t), math.sin(t)]))
                                     for t in np.linspace(0, 2 * math.pi, 16, endpoint=False))
                         if a is not None), default=None)
        color = BAD_COLOR if limit is not None and tilt > limit else LANDER_COLOR
        self._set_gauge(self._tilt, tilt / MAX_TILT_GAUGE, f'{tilt:.0f} deg', color)
        if limit is not None:
            mark = min(limit / MAX_TILT_GAUGE, 1.0) * PANEL_WIDTH
            self._tip_mark.set_data([mark, mark], self._tip_mark_y)

        for (engine, level) in zip(self._engines, levels):
            if abs(level) < VISIBLE_LEVEL:
                text = 'off'
            elif engine['reversible']:
                text = f'{"forward" if level >= 0 else "reverse"} {abs(level):.0%}'
            else:
                text = f'{level:.0%}'
            self._set_gauge(engine['gauge'], level, text, FLAME_COLOR)

        time = (len(self._path) - 1) * self._dt
        self._time.set_text(f'Time {time:.2f} of {self._duration:g}')

    def _update_lander(self, state):
        pos, _, rotation, crashed, settled, on_pad, levels = self._unpack(state)

        # the lander keeps a size that can be seen on wide terrain
        scale = max(MIN_BODY_FRACTION * self._width / self._body, 1.0)

        def world(points):
            return pos + scale * np.asarray(points) @ rotation.T

        color = HULL_COLOR
        if crashed:
            color = HULL_CRASHED_COLOR
        elif settled:
            color = HULL_LANDED_COLOR if on_pad or not self._pads else HULL_OFF_PAD_COLOR
        # only the faces toward the camera, and their edges, so that the hull is seen as a solid
        corners = world(self._outline)
        facing = [float(np.dot(rotation @ n, CAMERA)) > 0 for n in self._face_normals]
        shown = [k for k in range(len(self._faces)) if facing[k]]
        self._hull_faces.set_verts([corners[list(self._faces[k])] for k in shown])
        self._hull_faces.set_facecolor([_shade(color, rotation @ self._face_normals[k]) for k in shown])
        self._hull_edges.set_segments([corners[list(edge)] for (edge, (a, b)) in self._edges
                                       if facing[a] or facing[b]])

        # a leg runs from the hull to its tip, which has a small cross for a foot
        foot = 0.05 * self._body
        segments = []
        for (root, leg) in zip(self._leg_roots, self._legs):
            segments.append(world([root, leg]))
            segments.append(world([leg - (foot, 0, 0), leg + (foot, 0, 0)]))
            segments.append(world([leg - (0, foot, 0), leg + (0, foot, 0)]))
        self._leg_lines.set_segments(segments)

        # the exhaust of an engine leaves the hull against the way that it pushes, as a cone
        flames = []
        for (engine, level) in zip(self._engines, levels):
            if abs(level) < VISIBLE_LEVEL:
                continue
            exhaust = -engine['dir'] if level >= 0 else engine['dir']
            if not exhaust.any():
                continue
            arm = engine['arm']
            reach = [((self._hull_high[k] if exhaust[k] > 0 else self._hull_low[k]) - arm[k]) / exhaust[k]
                     for k in range(3) if exhaust[k] != 0]
            start = arm + max(min(reach), 0.0) * exhaust
            length = abs(level) * 0.8 * self._body * engine['size']
            radius = 0.2 * self._body * engine['size']
            side = _unit(np.cross(exhaust, (1, 0, 0) if abs(exhaust[0]) < 0.9 else (0, 1, 0)))
            other = np.cross(exhaust, side)
            rim = [start + radius * (math.cos(a) * side + math.sin(a) * other)
                   for a in np.linspace(0, 2 * math.pi, FLAME_SIDES + 1)]
            tip = start + length * exhaust
            flames += [world([rim[k], rim[k + 1], tip]) for k in range(FLAME_SIDES)]
        self._flames.set_verts(flames)

        # the shadow straight below the lander, and a line down to it
        lift = 0.02 * self._body
        flat = world(list(self._outline) + list(self._legs))[:, :2]
        shadow = []
        try:
            outline = flat[ConvexHull(flat).vertices]
            heights = [self._ground_under(x, y) for (x, y) in outline]
            if all(h is not None for h in heights):
                shadow = [[(x, y, h + lift) for ((x, y), h) in zip(outline, heights)]]
        except (QhullError, ValueError):
            pass
        self._shadow.set_verts(shadow)
        ground = self._ground_under(pos[0], pos[1])
        self._drop.set_segments([[tuple(pos), (pos[0], pos[1], ground + lift)]] if ground is not None else [])

        path = np.array(self._path)
        self._path_line.set_data_3d(path[:, 0], path[:, 1], path[:, 2])
        self._scale_note.set_text(f'Lander drawn {scale:.0f}x larger' if scale >= 1.5 else '')

    def _clearance(self, state):
        '''How far the lowest point of the body is above the terrain under it.'''
        pos, _, rotation, *_ = self._unpack(state)
        gaps = []
        for point in self._legs + self._hull:
            x, y, z = pos + rotation @ point
            ground = self._ground_under(x, y)
            if ground is not None:
                gaps.append(z - ground)
        return min(gaps) if gaps else None

    def _update_title(self, state):
        pos, _, _, crashed, settled, on_pad, _ = self._unpack(state)
        time = (len(self._path) - 1) * self._dt
        if crashed:
            text, color = f'Crashed at time {time:.2f}', BAD_COLOR
        elif settled and not self._pads:
            text, color = f'Landed at time {time:.2f}', GOOD_COLOR
        elif settled and on_pad:
            text, color = f'Landed on the pad at time {time:.2f}', GOOD_COLOR
        elif settled:
            text, color = f'Landed off the pad at time {time:.2f}', WARNING_COLOR
        else:
            parts = []
            clearance = self._clearance(state)
            if clearance is not None:
                parts.append('touching down' if clearance <= 0 else f'{self._number(clearance)} above ground')
            if self._pads:
                distance = min(math.dist(pos, pad[:3]) for pad in self._pads)
                parts.append(f'{self._number(distance)} from the pad')
            text, color = ', '.join(['Flying'] + parts), 'black'
        self._title.set_text(text)
        self._title.set_color(color)

    @staticmethod
    def _number(value):
        return f'{value:.2f}' if abs(value) < 100 else f'{value:.0f}'

    def convert2img(self, fig):
        data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        data = data[:, :, :3]
        return Image.fromarray(data)

    def render(self, state):
        state = self._get_state(state)
        self._update_history(state)
        self._update_lander(state)
        self._update_gauges(state)
        self._update_title(state)

        self.fig.canvas.draw()
        return self.convert2img(self.fig)
