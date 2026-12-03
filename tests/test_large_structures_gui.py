"""The desktop window with structures of 10^4 atoms (see tests/test_large_structures.py).

Each repaint of a 12,096-atom frame took most of a second, and stepping to the next frame
longer still, because a table with tens of thousands of rows was refilled every time.

The drawing loops were rewritten to do their colour arithmetic for all atoms at once. They
must paint exactly what the plain one-object-at-a-time loops paint, so that plain version
is kept here (PlainView) and the two pictures are compared pixel for pixel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pytestqt")

from PySide6 import QtCore, QtGui  # noqa: E402

from pdb_wizard import gui, gui_tools  # noqa: E402
from pdb_wizard.atom import Atom  # noqa: E402
from pdb_wizard.io import _is_mpmc_dummy_site, read_file  # noqa: E402
from pdb_wizard.molecule import Molecule  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _mix(a, b, t):
    t = float(np.clip(t, 0.0, 1.0)) if np.isfinite(t) else 0.0
    return QtGui.QColor(int(a.red() * (1 - t) + b.red() * t),
                        int(a.green() * (1 - t) + b.green() * t),
                        int(a.blue() * (1 - t) + b.blue() * t))


def _scaled(c, f):
    return QtGui.QColor(*(int(np.clip(v * f, 0, 255)) for v in (c.red(), c.green(), c.blue())))


class PlainView(gui.StructureView):
    """The view with its atom and bond loops written one object at a time, each colour
    worked out with QColor arithmetic. This is what the fast loops must reproduce."""

    def _fog(self, color, t):
        if not self.depth_cue:
            return color
        return _mix(color, self._background(), 0.55 * (1.0 - t))

    def _shaded(self, center, r, base):
        lit = _scaled(base, self.ambient + self.diffuse)
        g = QtGui.QRadialGradient(center, r, center + QtCore.QPointF(-0.35 * r, -0.4 * r))
        g.setColorAt(0.0, _mix(lit, QtGui.QColor(255, 255, 255), self.specular * 1.3))
        g.setColorAt(float(np.clip(0.9 / np.sqrt(self.shininess / 8.0), 0.08, 0.9)), lit)
        g.setColorAt(1.0, _scaled(base, self.ambient * 1.08))
        return g

    def _paint_atoms(self, painter, mol, screen, depth, zmin, span, colors, visible):
        outline = QtGui.QPen(QtGui.QColor(0, 0, 0, 90), 0.8)
        for i in np.argsort(depth):
            if not visible[i]:
                continue
            r = float(self._radii_px[i])
            c = QtCore.QPointF(screen[i, 0], screen[i, 1])
            base = self._fog(colors[i], (depth[i] - zmin) / span)
            if _is_mpmc_dummy_site(mol.atoms[i]):
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(base.red(), base.green(), base.blue(), 150))
                painter.drawEllipse(c, max(r, 1.5), max(r, 1.5))
                continue
            painter.setBrush(self._shaded(c, r, base))
            painter.setPen(outline if r > 4 else QtCore.Qt.NoPen)
            painter.drawEllipse(c, r, r)

    def _paint_bonds(self, painter, pos, screen, depth, persp, zmin, span, colors, visible):
        segments = []
        for k, (i, j) in enumerate(self._bonds):
            if not (visible[i] and visible[j]):
                continue
            if self._periodic[k]:
                half = self._d_min[k] / 2
                ends = self._project(np.array([pos[i] + half, pos[j] - half]))[0]
                segments.append((depth[i], screen[i], ends[0], i))
                segments.append((depth[j], screen[j], ends[1], j))
            else:
                mid = (screen[i] + screen[j]) / 2
                segments.append((depth[i], screen[i], mid, i))
                segments.append((depth[j], screen[j], mid, j))
        segments.sort(key=lambda s: s[0])
        for z, p, q, idx in segments:
            width = max(1.5, 2 * self.bond_radius * self._zoom * float(persp[idx]))
            color = self._fog(colors[idx], (z - zmin) / span).darker(115)
            painter.setPen(QtGui.QPen(color, width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            painter.drawLine(QtCore.QPointF(*p), QtCore.QPointF(*q))


def sorbates_in_a_cell() -> Molecule:
    """What the sample files lack: massless model sites (drawn as translucent discs),
    and molecules cut by the cell boundary, whose bonds are drawn as stubs."""
    from pdb_wizard.pbc import PBC
    atoms = []
    for k, (x, y, z) in enumerate([(0.2, 2.0, 2.0), (2.5, 2.5, 5.9), (4.0, 0.1, 3.0)]):
        centre = Atom(x, y, z, "H2G")
        centre.file_mass = 0.0
        left, right = Atom(x - 0.371, y, z, "H2E"), Atom(x + 0.371, y, z, "H2E")
        left.file_mass = right.file_mass = 1.008
        for a in (centre, left, right):
            a.charge = 0.3 if a is centre else -0.15
        atoms += [left, centre, right]
    atoms += [Atom(0.3, 4.0, 1.0, "C"), Atom(5.7, 4.0, 1.0, "O"),  # bonded through the wall
              Atom(3.0, 3.0, 0.2, "C"), Atom(3.0, 3.0, 5.8, "N")]
    mol = Molecule(atoms=atoms, pbc=PBC(6.0, 6.0, 6.0, 90.0, 90.0, 90.0))
    mol.detect_bonds()
    return mol


def scene(name: str) -> Molecule:
    return sorbates_in_a_cell() if name == "sorbates" else read_file(str(ROOT / name))


def picture(view_class, mol, qtbot, **options) -> np.ndarray:
    view = view_class()
    qtbot.addWidget(view)
    view.resize(520, 400)
    for name, value in options.items():
        assert hasattr(view, name), name
        setattr(view, name, value)
    view.show()
    view.set_molecule(mol)
    view.rotate(0.4, 0.25)
    QtWidgets.QApplication.processEvents()
    image = view.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(bytes(image.constBits()), dtype=np.uint8)
    view.close()
    return data.reshape(height, stride)[:, :width * 3].reshape(height, width, 3).copy()


SCENES = [
    ("HKUST-1.pdb", {}),
    ("HKUST-1.pdb", {"orthographic": True, "style_name": "licorice"}),
    ("HKUST-1.pdb", {"style_name": "vdw", "depth_cue": False, "background": "dark"}),
    ("HKUST-1_out_mpmc.pdb", {"orthographic": True, "color_mode": "charge"}),
    ("sorbates", {}),
    ("sorbates", {"orthographic": True, "style_name": "licorice", "depth_cue": False}),
    ("Ni-MOF-74.pqr", {"specular": 0.9, "shininess": 4.0, "ambient": 0.2}),
    ("Ni-MOF-74.pqr", {"hide_water": True, "atom_scale": 1.6, "bond_radius": 0.3}),
    ("WOFOUR-1-Ni.pqr", {"background": "light", "show_cell": False}),
]


@pytest.mark.parametrize("filename, options", SCENES)
def test_the_fast_drawing_loops_paint_the_same_picture(filename, options, qtbot):
    mol = scene(filename)
    fast = picture(gui.StructureView, mol, qtbot, **options)
    plain = picture(PlainView, mol, qtbot, **options)
    assert len(np.unique(plain.reshape(-1, 3), axis=0)) > 30, "the scene is not blank"
    assert fast.shape == plain.shape
    differing = int((fast != plain).any(axis=2).sum())
    assert differing == 0, "%d pixels differ" % differing


def test_the_scenes_cover_periodic_bonds_and_massless_sites(qtbot):
    """Otherwise the comparison above would not exercise those branches."""
    view = gui.StructureView()
    qtbot.addWidget(view)
    for name in ("Ni-MOF-74.pqr", "sorbates"):
        view.set_molecule(scene(name))
        through_the_wall = np.asarray(view._periodic)
        assert through_the_wall.any() and not through_the_wall.all(), name
    assert sum(_is_mpmc_dummy_site(a) for a in scene("sorbates").atoms) == 3


def test_hidden_atoms_take_their_bonds_with_them(qtbot):
    """Nothing is drawn for a structure whose every atom is hidden, and nothing fails."""
    mol = Molecule(atoms=[Atom(0, 0, 0, "O"), Atom(0.96, 0, 0, "H"), Atom(-0.24, 0.93, 0, "H")])
    mol.detect_bonds()
    shown = picture(gui.StructureView, mol, qtbot, show_cell=False)
    hidden = picture(gui.StructureView, mol, qtbot, show_cell=False, hide_water=True)
    assert (shown != hidden).any()
    assert (hidden == picture(PlainView, mol, qtbot, show_cell=False, hide_water=True)).all()


def big_molecule(n: int) -> Molecule:
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.array([(i, j, k) for i in range(side) for j in range(side)
                     for k in range(side)])[:n]
    mol = Molecule(atoms=[Atom(*(1.5 * p), "C") for p in grid.astype(float)])
    mol.detect_bonds()
    return mol


@pytest.fixture
def panel(qtbot):
    p = gui_tools.GuiGeometryPanel(lambda idx: None, lambda i, xyz: None)
    qtbot.addWidget(p)
    p.resize(400, 300)
    p.show()
    qtbot.waitExposed(p)
    return p


def test_geometry_table_of_a_small_structure_fills_at_once(panel):
    mol = big_molecule(60)
    panel.set_molecule(mol)
    table = panel.tables[panel.current_tab()]
    assert not panel.pending() and table.isEnabled()
    assert table.rowCount() == len(mol.bonds) > 0


def test_geometry_table_of_a_large_structure_waits_for_the_frames_to_stop(
        panel, qtbot, monkeypatch):
    """Stepping through a trajectory calls set_molecule once per frame. The table is
    filled once, after the last one, and is greyed out until then."""
    fills = []
    real = gui_tools.geometry_rows
    monkeypatch.setattr(gui_tools, "geometry_rows",
                        lambda *a, **k: fills.append(1) or real(*a, **k))
    frames = [big_molecule(gui_tools.GEOMETRY_DEFER_ATOMS + 1) for _ in range(3)]
    table = panel.tables[panel.current_tab()]
    for mol in frames:
        panel.set_molecule(mol)
        assert panel.pending() and not table.isEnabled()
    assert fills == []
    qtbot.waitUntil(lambda: not panel.pending(), timeout=10000)
    assert fills == [1] and table.isEnabled()
    assert panel.mol is frames[-1] and table.rowCount() == len(frames[-1].bonds)


def test_switching_tab_while_waiting_fills_that_tab_now(panel):
    mol = big_molecule(gui_tools.GEOMETRY_DEFER_ATOMS + 1)
    panel.set_molecule(mol)
    assert panel.pending()
    panel.tabs.setCurrentIndex(list(gui_tools.GEOMETRY_TABS).index("Coords"))
    coords = panel.tables["Coords"]
    assert not panel.pending() and coords.isEnabled() and coords.rowCount() == len(mol.atoms)
    panel.tabs.setCurrentIndex(0)  # the tab left greyed out is filled when it comes back
    first = panel.tables[panel.current_tab()]
    assert first.isEnabled() and first.rowCount() > 0


def test_a_small_structure_after_a_large_one_cancels_the_wait(panel):
    panel.set_molecule(big_molecule(gui_tools.GEOMETRY_DEFER_ATOMS + 1))
    assert panel.pending()
    small = big_molecule(27)
    panel.set_molecule(small)
    table = panel.tables[panel.current_tab()]
    assert not panel.pending() and table.isEnabled() and table.rowCount() == len(small.bonds)


# ---- quick drawing while a large structure moves ---------------------------------------
#
# Even the fast exact loops take 0.1 to 0.2 s for 12,000 atoms: about 5 pictures a second
# when turning the structure by hand. While it moves it is drawn a quicker way and the
# exact picture follows once it is still.


def pixels(image) -> np.ndarray:
    image = image.convertToFormat(QtGui.QImage.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(bytes(image.constBits()), dtype=np.uint8)
    return data.reshape(height, stride)[:, :width * 3].reshape(height, width, 3).copy()


def as_drawn_now(view) -> np.ndarray:
    """The view painted in its current state (grab() would ask for the exact picture)."""
    image = QtGui.QImage(view.size(), QtGui.QImage.Format_RGB888)
    view.render(image)
    return pixels(image)


def shown(view_class, mol, qtbot, **options):
    view = view_class()
    qtbot.addWidget(view)
    view.resize(520, 400)
    for name, value in options.items():
        assert hasattr(view, name), name
        setattr(view, name, value)
    view.show()
    view.set_molecule(mol)
    QtWidgets.QApplication.processEvents()
    return view


@pytest.fixture
def large():
    return big_molecule(gui.GUI_MOVING_ATOMS + 200)


def test_a_small_structure_is_always_drawn_exactly(qtbot):
    view = shown(gui.StructureView, big_molecule(200), qtbot)
    for move in (lambda: view.rotate(0.2, 0.1), lambda: view.zoom(1.2), lambda: view.roll(0.3)):
        move()
        assert not view.moving()


def test_turning_zooming_and_changing_frame_of_a_large_structure_use_the_quick_drawing(
        large, qtbot):
    view = shown(gui.StructureView, large, qtbot)
    assert not view.moving()  # a structure just opened is drawn exactly
    for move in (lambda: view.rotate(0.2, 0.1), lambda: view.zoom(1.2), lambda: view.roll(0.3),
                 lambda: view.set_molecule(large, reset_view=False, redetect=False)):
        move()
        assert view.moving()
        view._settle.stop()
        assert not view.moving()
    view.rotate(0.1, 0.1)
    view.set_molecule(large)  # another structure: exact from the start
    assert not view.moving()


def test_the_exact_picture_follows_when_the_structure_is_still(large, qtbot, monkeypatch):
    view = shown(gui.StructureView, large, qtbot)
    drawn = []
    exact, quick = view._paint_atoms, view._paint_atoms_moving
    monkeypatch.setattr(view, "_paint_atoms", lambda *a: drawn.append("exact") or exact(*a))
    monkeypatch.setattr(view, "_paint_atoms_moving",
                        lambda *a: drawn.append("quick") or quick(*a))
    view.rotate(0.3, 0.2)
    view.repaint()
    assert drawn == ["quick"]
    qtbot.waitUntil(lambda: drawn[-1] == "exact", timeout=10000)
    assert not view.moving()


def test_an_image_taken_while_moving_is_the_exact_picture(large, qtbot):
    """Export PNG and the frames of a rotation GIF go through grab()."""
    view = shown(gui.StructureView, large, qtbot)
    plain = shown(PlainView, large, qtbot)
    for v in (view, plain):
        v.rotate(0.4, 0.25)
    assert view.moving()
    taken = pixels(view.grab().toImage())
    assert not view.moving()
    plain._settle.stop()
    assert (taken == pixels(plain.grab().toImage())).all()


def test_the_quick_picture_is_close_to_the_exact_one(large, qtbot):
    view = shown(gui.StructureView, large, qtbot)
    view.rotate(0.4, 0.25)
    assert view.moving()
    quick = as_drawn_now(view).astype(int)
    view._settle.stop()
    exact = as_drawn_now(view).astype(int)
    assert (quick != exact).any(), "the quick drawing was not used"
    background = exact[2, 2]
    drawn_exact = (np.abs(exact - background).sum(axis=2) > 30)
    drawn_quick = (np.abs(quick - background).sum(axis=2) > 30)
    overlap = (drawn_exact & drawn_quick).sum() / max((drawn_exact | drawn_quick).sum(), 1)
    assert drawn_exact.sum() > 2000 and overlap > 0.9  # same shape on screen
    assert np.abs(quick - exact).mean() < 6.0  # and nearly the same colours


def test_sphere_images_are_reused_and_follow_the_lighting(large, qtbot):
    view = shown(gui.StructureView, large, qtbot)
    view.rotate(0.4, 0.25)
    as_drawn_now(view)
    count = len(view._sprites)
    assert 0 < count < len(large.atoms) / 20  # one element: a handful of shades and sizes
    view.rotate(0.01, 0.0)
    before = as_drawn_now(view)
    view.ambient, view.specular = 0.15, 0.95
    view.rotate(0.0, 0.0)
    after = as_drawn_now(view)
    assert len(view._sprites) > count and (before != after).any()


def test_quick_drawing_of_massless_sites_cut_bonds_and_hidden_atoms(qtbot, monkeypatch):
    """The branches a plain lattice does not reach."""
    monkeypatch.setattr(gui, "GUI_MOVING_ATOMS", 5)
    for options in ({}, {"orthographic": True, "style_name": "licorice", "depth_cue": False},
                    {"style_name": "vdw"}, {"hide_water": True}):
        view = shown(gui.StructureView, sorbates_in_a_cell(), qtbot, **options)
        view.rotate(0.4, 0.25)
        assert view.moving()
        quick = as_drawn_now(view).astype(int)
        view._settle.stop()
        exact = as_drawn_now(view).astype(int)
        assert np.abs(quick - exact).mean() < 6.0, options
        assert len(np.unique(quick.reshape(-1, 3), axis=0)) > 30, options
    water = Molecule(atoms=[Atom(0, 0, 0, "O"), Atom(0.96, 0, 0, "H"), Atom(-0.24, 0.93, 0, "H")])
    water.detect_bonds()
    view = shown(gui.StructureView, water, qtbot, hide_water=True, show_cell=False)
    monkeypatch.setattr(gui, "GUI_MOVING_ATOMS", 1)
    view.rotate(0.1, 0.1)
    assert view.moving()
    as_drawn_now(view)  # every atom hidden: nothing to draw, nothing fails


def test_playing_a_large_trajectory_draws_quickly_then_exactly(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "GUI_MOVING_ATOMS", 20)
    lines = []
    for shift in (0.0, 0.2, 0.4):
        lines.append("27\nframe")
        lines += ["C %.3f %.3f %.3f" % (1.5 * i + shift, 1.5 * j, 1.5 * k)
                  for i in range(3) for j in range(3) for k in range(3)]
    path = tmp_path / "film.xyz"
    path.write_text("\n".join(lines) + "\n")
    w = gui.MainWindow()
    w._warn = lambda *a, **k: None
    qtbot.addWidget(w)
    w.show()
    assert w.open_path(str(path))
    w.load_task.wait()
    QtWidgets.QApplication.processEvents()
    assert len(w.frames) == 3
    w.view._settle.stop()
    w.set_frame(1)
    assert w.view.moving() and w.view.mol is w.frames[1]
    qtbot.waitUntil(lambda: not w.view.moving(), timeout=10000)
    for d in w._live_windows():
        d.close()


def test_the_quick_picture_has_the_bonds(qtbot):
    """One flat sheet seen face on and close up, as sticks: what is on screen is bonds."""
    side = int(np.ceil(np.sqrt(gui.GUI_MOVING_ATOMS + 200)))
    sheet = Molecule(atoms=[Atom(1.5 * i, 1.5 * j, 0.0, "C")
                            for i in range(side) for j in range(side)])
    sheet.detect_bonds()
    view = shown(gui.StructureView, sheet, qtbot, style_name="licorice", orthographic=True)
    view.zoom(8.0)
    assert view.moving()
    quick = as_drawn_now(view).astype(int)
    view._settle.stop()
    exact = as_drawn_now(view).astype(int)
    background = exact[2, 2]
    drawn_exact = (np.abs(exact - background).sum(axis=2) > 30)
    drawn_quick = (np.abs(quick - background).sum(axis=2) > 30)
    overlap = (drawn_exact & drawn_quick).sum() / max((drawn_exact | drawn_quick).sum(), 1)
    assert drawn_exact.sum() > 2000 and overlap > 0.8, overlap
