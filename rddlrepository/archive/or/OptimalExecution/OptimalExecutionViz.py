import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from pyRDDLGym.core.compiler.model import RDDLPlanningModel
from pyRDDLGym.core.visualizer.viz import BaseViz

OPTIMAL_COLOR = '#9e9e9e'
ZERO_COLOR = '#cfd8dc'
MAX_LEGEND = 6


class OptimalExecutionVisualizer(BaseViz):
    '''The holdings left and the price changes so far, one line per asset. With one asset, the
    optimal schedule of Almgren and Chriss, (17) or (26) with drift, is drawn dashed.'''

    def __init__(self, model: RDDLPlanningModel, figure_size=(10, 4.2), wait_time=100) -> None:
        self._model = model
        self._wait_time = wait_time
        nf = model.ground_vars_with_values(model.non_fluents)
        self._assets = list(model.type_to_objects['asset'])
        value = lambda var, *args: float(nf[RDDLPlanningModel.ground_var(var, list(args))])
        self._X = np.array([value('HOLDINGS', a) for a in self._assets])
        self._eps = np.array([value('FIXED', a) for a in self._assets])
        self._H = np.array([[value('TEMP', a, b) for b in self._assets] for a in self._assets])
        self._N = int(nf['STEPS'])
        self._tau = float(nf['TAU'])
        self._scale = np.where(self._X == 0, 1.0, self._X)
        self._optimal = self._closed_form(nf, value) if len(self._assets) == 1 else None

        self.fig, (self._ax_hold, self._ax_move) = plt.subplots(1, 2, figsize=figure_size)
        self._colors = plt.cm.tab10(np.arange(len(self._assets)) % 10)
        self._history = None

    def _closed_form(self, nf, value):
        a = self._assets[0]
        s2, eta, gamma = value('COV', a, a), value('TEMP', a, a), value('PERM', a, a)
        lam, alpha, tau, T = float(nf['LAMBDA']), value('DRIFT', a), self._tau, self._N * self._tau
        eta_t = eta - 0.5 * gamma * tau
        if lam <= 0 or s2 <= 0 or eta_t <= 0:
            return None
        kappa = np.arccosh(1 + 0.5 * tau ** 2 * lam * s2 / eta_t) / tau
        t = tau * np.arange(self._N + 1)
        xbar = alpha / (2 * lam * s2)
        x = (np.sinh(kappa * (T - t)) * self._X[0] + (np.sinh(kappa * T) - np.sinh(kappa * (T - t))
             - np.sinh(kappa * t)) * xbar) / np.sinh(kappa * T)
        return x / self._scale[0]

    def _get(self, state, var):
        return np.array([float(state[RDDLPlanningModel.ground_var(var, [a])]) for a in self._assets])

    def convert2img(self, fig):
        data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        return Image.fromarray(data[:, :, :3])

    def render(self, state):
        period = int(state['period'])
        sold, move = self._get(state, 'sold'), self._get(state, 'move')

        # the shortfall of the last trade, from the state before it
        if self._history is None or period <= self._history['period'][-1]:
            self._history = dict(period=[], hold=[], move=[], shortfall=0.0)
        else:
            n = sold - self._history['sold']
            received = self._history['last_move'] - self._eps * np.sign(n) - self._H @ n / self._tau
            self._history['shortfall'] -= float(n @ received)
        h = self._history
        h['period'].append(period)
        h['hold'].append((self._X - sold) / self._scale)
        h['move'].append(move)
        h['sold'], h['last_move'] = sold, move

        periods = np.array(h['period'])
        hold, moves = np.array(h['hold']), np.array(h['move'])
        legend = len(self._assets) <= MAX_LEGEND
        for ax in (self._ax_hold, self._ax_move):
            ax.clear()
            ax.set_xlim(0, self._N)
            ax.axhline(0, color=ZERO_COLOR, lw=1, zorder=0)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel(f'period ({self._tau:g} day{"" if self._tau == 1 else "s"} each)')
        if self._optimal is not None:
            self._ax_hold.plot(np.arange(self._N + 1), self._optimal, '--', color=OPTIMAL_COLOR,
                               label='optimal (Almgren-Chriss)')
        for i, a in enumerate(self._assets):
            self._ax_hold.plot(periods, hold[:, i], '-o', ms=3, color=self._colors[i], label=a)
            self._ax_move.plot(periods, moves[:, i], '-o', ms=3, color=self._colors[i], label=a)
        self._ax_hold.set_ylabel('holdings left / initial')
        self._ax_hold.set_ylim(min(0.0, hold.min()) - 0.05, max(1.0, hold.max()) + 0.05)
        self._ax_move.set_ylabel('price change ($/share)')
        if legend:
            self._ax_hold.legend(fontsize=8, loc='upper right')
        self.fig.suptitle(f'Period {period} of {self._N}: shortfall so far ${h["shortfall"]:,.0f}',
                          fontsize=12, fontweight='bold')
        self.fig.tight_layout()
        self.fig.canvas.draw()
        return self.convert2img(self.fig)
