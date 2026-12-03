"""The desktop window does not freeze for the garbage collector with a trajectory loaded.

Reported while turning a 250-frame, 12,096-atom trajectory: smooth for a moment, then a
stall, about once a second. Three million atom objects were in memory, drawing creates
thousands of short-lived objects per picture, and every twentieth picture or so Python's
collector did a full pass over everything (0.3 s, measured).

After a load the objects that exist are moved to the collector's permanent generation.
These tests check that this happens, and that it costs nothing in memory: what a closed
tab held is still released, and reference cycles are still collected.
"""

from __future__ import annotations

import gc
import weakref

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("pytestqt")

from pdb_wizard import gui  # noqa: E402

FRAMES, ATOMS = 20, 2000


@pytest.fixture(autouse=True)
def collector_as_found():
    enabled = gc.isenabled()
    yield
    gc.unfreeze()
    (gc.enable if enabled else gc.disable)()


@pytest.fixture
def trajectory(tmp_path):
    lines = []
    for f in range(FRAMES):
        lines.append("%d\nframe %d" % (ATOMS, f))
        lines += ["C %.3f %.3f %.3f" % (1.5 * (i % 20) + 0.01 * f, 1.5 * (i // 20 % 20),
                                         1.5 * (i // 400)) for i in range(ATOMS)]
    path = tmp_path / "film.xyz"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def window(qtbot):
    w = gui.MainWindow()
    w.warnings = []
    w._warn = w.warnings.append
    qtbot.addWidget(w)
    w.show()
    yield w
    w.frame_bar.stop(notify=False)
    for d in w._live_windows():
        d.close()


def load(w, path) -> None:
    assert w.open_path(str(path))
    w.load_task.wait()
    QtWidgets.QApplication.processEvents()


def test_a_loaded_trajectory_is_out_of_the_collectors_way(window, trajectory):
    gc.unfreeze()
    load(window, trajectory)
    assert len(window.frames) == FRAMES
    assert gc.isenabled()
    # every atom is in the permanent generation, so a full pass no longer visits them
    assert gc.get_freeze_count() > FRAMES * ATOMS
    assert len(gc.get_objects()) < FRAMES * ATOMS / 2


def test_without_it_the_collector_would_visit_every_atom(window, trajectory):
    """The premise: these objects are ones the collector tracks."""
    load(window, trajectory)
    gc.unfreeze()
    assert len(gc.get_objects()) > FRAMES * ATOMS


def test_a_single_structure_is_set_aside_too(window, tmp_path):
    gc.unfreeze()
    path = tmp_path / "one.xyz"
    path.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    assert window.open_path(str(path))
    assert gc.get_freeze_count() > 0 and gc.isenabled()


def test_a_closed_tab_gives_its_frames_back(window, trajectory):
    load(window, trajectory)
    first, last = weakref.ref(window.frames[0]), weakref.ref(window.frames[-1])
    window.close_tab(window.doc_index)
    QtWidgets.QApplication.processEvents()
    assert first() is None and last() is None


def test_reference_cycles_are_still_collected():
    """Something set aside while alive, then dropped as a cycle, goes at the next call."""
    class Node:
        pass

    a, b = Node(), Node()
    a.other, b.other = b, a
    gone = weakref.ref(a)
    gui._gui_set_loaded_objects_aside()
    del a, b
    assert gone() is not None  # frozen: not looked at yet
    gui._gui_set_loaded_objects_aside()
    assert gone() is None


def test_a_failed_load_leaves_the_collector_on(window, trajectory, monkeypatch):
    def broken(path, progress=None):
        assert not gc.isenabled()  # off while the frames are being built
        raise ValueError("cannot read this")

    monkeypatch.setattr(gui, "read_trajectory", broken)
    assert window.open_path(str(trajectory))
    window.load_task.wait()
    QtWidgets.QApplication.processEvents()
    assert gc.isenabled()
    assert any("cannot read this" in m for m in window.warnings)


def test_the_collector_is_left_off_if_it_was_off(window, trajectory):
    gc.disable()
    load(window, trajectory)
    assert not gc.isenabled()


def test_a_finished_background_task_lets_go_of_its_result(qtbot):
    """The window keeps its last load task; the task must not keep the frames it read
    (it did, so a closed trajectory stayed in memory until the next file was opened)."""
    from pdb_wizard.gui_tools import GuiTask

    class Result:
        pass

    seen = []
    task = GuiTask(Result, lambda r: seen.append(weakref.ref(r)), lambda e: seen.append(e))
    task.wait()
    assert task.finished and len(seen) == 1
    gc.collect()
    assert seen[0]() is None
    task.wait()  # still safe to wait on afterwards
    assert len(seen) == 1
