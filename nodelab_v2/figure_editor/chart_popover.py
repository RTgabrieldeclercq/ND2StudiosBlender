"""The chart popover (2026-11-07): double-click a part of a chart, edit that part in place.

A chart on the page answers a double-click by region — the **x axis** (the band of tick
labels and the axis label under the axes), the **y axis** (left of them), the **title**
(above), the **legend** (inside its box) or the **plot** (inside the axes) — with a small
frameless card beside the pointer holding only the fields that part is about:

* an axis: what the chart *reads* (a source or a data entry), the table, the column that
  axis stands for, its label, log scale, range — and for the y axis the error;
* the title: the title text, the chart kind (and a distribution's sub-kind);
* the legend: show / where, what groups the series, what colours them;
* the plot: kind, draw mode, error, fit, test, bins, colour map.

Every control is the Properties form's own (:meth:`PropertiesPanel._control`), so an edit
here commits exactly as it would there, with undo. The card rebuilds itself when the
document changes under it (a kind change shows that kind's fields), closes on Esc, on a
click elsewhere, when its item is deleted, or when the editor binds another page.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtWidgets import (QApplication, QFormLayout, QFrame, QLabel, QToolButton,
                               QVBoxLayout, QWidget)

from nodegraph.figure import schema as S
from nodelab_v2 import theme as T
from nodelab_v2.figure_editor.properties import CHART_FIELDS, CHART_FIELDS_OF, get_path

#: the fields each region edits, in order; ``x_column`` / ``y_column`` resolve per kind
REGION_FIELDS: Dict[str, Sequence[str]] = {
    "x_axis": ("chart.source", "chart.table", "x_column", "chart.axes.x_label",
               "chart.axes.log_x", "chart.axes.x_range"),
    "y_axis": ("chart.source", "chart.table", "y_column", "chart.axes.y_label",
               "chart.axes.log_y", "chart.axes.y_range", "chart.draw.error",
               "chart.error_column", "chart.draw.error_style"),
    "title": ("chart.axes.title", "chart.kind", "chart.sub_kind"),
    "legend": ("chart.legend.show", "chart.legend.loc", "chart.group_by", "chart.color_by",
               "chart.facet_by"),
    "plot": ("chart.kind", "chart.sub_kind", "chart.draw.mode", "chart.draw.error",
             "chart.draw.error_style", "chart.draw.step", "chart.draw.stacked",
             "chart.fit.model", "chart.stats.test", "chart.bins", "chart.cmap"),
}

REGION_TITLES = {"x_axis": "X axis", "y_axis": "Y axis", "title": "Title & kind",
                 "legend": "Legend & series", "plot": "Plot"}

#: which column stands for each axis, per chart kind (``None``: the axis is not a column)
_X_COLUMN = {"xy": "chart.x", "bar": "chart.x", "heatmap": "chart.x", "hexbin": "chart.x",
             "distribution": "chart.value", "rose": "chart.value", "timeseries": None,
             "msd": None, "survival": None}
_Y_COLUMN = {"xy": "chart.y", "timeseries": "chart.y", "bar": "chart.y", "hexbin": "chart.y",
             "heatmap": "chart.value", "distribution": None, "rose": None, "msd": None,
             "survival": None}

_ALWAYS = {"kind", "source", "table", "axes.title", "axes.x_label", "axes.y_label"}


class ChartPopover(QFrame):
    """See the module docstring. ``panel`` is the Figure Editor; ``item_id`` the chart."""

    def __init__(self, panel: Any, item_id: str, region: str) -> None:
        # a Tool window, not a Qt.Popup: a popup closes itself whenever focus moves, and
        # every commit rebuilds the Properties form under it (which moves focus); this
        # card closes on Esc, ✕, a click outside it (an application event filter) or
        # when its item goes
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint)
        self.setObjectName("chartPopover")
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self._filtering = False
        self._panel = panel
        self.item_id = str(item_id)
        self.region = region if region in REGION_FIELDS else "plot"
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(10, 8, 10, 10)
        self._lay.setSpacing(6)
        head = QWidget()
        from PySide6.QtWidgets import QHBoxLayout
        hl = QHBoxLayout(head)
        hl.setContentsMargins(0, 0, 0, 0)
        self._title = QLabel("")
        self._title.setProperty("role", "title")
        hl.addWidget(self._title, 1)
        close = QToolButton()
        close.setText("✕")
        close.setToolTip("close (Esc)")
        close.clicked.connect(self.close)
        hl.addWidget(close)
        self._lay.addWidget(head)
        self._body: Optional[QWidget] = None
        self._hint = QLabel("")
        self._hint.setWordWrap(True)
        self._hint.setProperty("role", "muted")
        self._lay.addWidget(self._hint)
        self.restyle()
        self.rebuild()
        try:
            panel.document_changed.connect(self.rebuild)
        except (AttributeError, RuntimeError):
            pass

    # ── building ───────────────────────────────────────────────────────────────
    def fields(self) -> List[str]:
        """The field paths this region shows for the chart as it is now."""
        try:
            it = S.item(self._panel.document, self.item_id)
        except KeyError:
            return []
        chart = it.get("chart") or {}
        kind = str(chart.get("kind") or "xy")
        shown = set(CHART_FIELDS_OF.get(kind, ())) | _ALWAYS
        out: List[str] = []
        for path in REGION_FIELDS[self.region]:
            if path == "x_column":
                path = _X_COLUMN.get(kind)
            elif path == "y_column":
                path = _Y_COLUMN.get(kind)
            if not path:
                continue
            if path[len("chart."):] in shown:
                out.append(path)
        return out

    def rebuild(self) -> None:
        try:
            it = S.item(self._panel.document, self.item_id)
        except KeyError:
            self.close()
            return
        if self._body is not None:
            self._lay.removeWidget(self._body)
            self._body.setParent(None)
            self._body.deleteLater()
        body = QWidget()
        form = QFormLayout(body)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        form.setLabelAlignment(Qt.AlignRight)
        chart = it.get("chart") or {}
        self._title.setText(f"{REGION_TITLES[self.region]}  ·  {self.item_id}")
        by_path = {p: (k, l, o) for p, k, l, o in CHART_FIELDS}
        for path in self.fields():
            if path not in by_path:
                continue
            fkind, label, opt = by_path[path]
            if self.region == "x_axis" and path in ("chart.x", "chart.value"):
                label = "X stands for"
            elif self.region == "y_axis" and path in ("chart.y", "chart.value"):
                label = "Y stands for"
            w = self._panel.props._control(
                fkind, get_path(it, path), opt,
                lambda v, p=path: self._panel.edit_item(self.item_id, p, v), ctx=it)
            form.addRow(label, w)
        kind = str(chart.get("kind") or "xy")
        if self.region in ("x_axis", "y_axis") and (
                (self.region == "x_axis" and _X_COLUMN.get(kind) is None)
                or (self.region == "y_axis" and _Y_COLUMN.get(kind) is None)):
            what = {"timeseries": "the frame clock", "msd": "the lag (x) and the MSD (y) of "
                    "the track table", "survival": "track length (x) and the surviving "
                    "fraction (y)", "distribution": "the count / density of the value column",
                    "rose": "the angle bins"}.get(kind, "fixed by the chart kind")
            self._hint.setText(f"This axis is {what} — change the kind under the title to "
                               f"pick a column.")
        else:
            self._hint.setText("Reads names the Page Output or data entry; Table the table on "
                               "it; the column is what the axis stands for." if self.region
                               in ("x_axis", "y_axis") else "")
        self._hint.setVisible(bool(self._hint.text()))
        self._lay.insertWidget(1, body)
        self._body = body
        self.adjustSize()

    def show_at(self, pos: QPoint) -> None:
        self.adjustSize()
        screen = self.screen().availableGeometry() if self.screen() else None
        x, y = pos.x() + 8, pos.y() + 8
        if screen is not None:
            x = min(x, screen.right() - self.width() - 4)
            y = min(y, screen.bottom() - self.height() - 4)
        self.move(QPoint(max(0, x), max(0, y)))
        self.show()
        app = QApplication.instance()
        if app is not None and not self._filtering:
            app.installEventFilter(self)
            self._filtering = True

    def eventFilter(self, obj, ev) -> bool:                               # noqa: N802
        """A mouse press anywhere outside this card (and outside a combo's drop-down,
        whose parent chain leads here) closes it."""
        if ev.type() == QEvent.MouseButtonPress and isinstance(obj, QWidget):
            w: Optional[QWidget] = obj
            while w is not None:
                if w is self:
                    return False
                w = w.parentWidget()
            self.close()
        return False

    def closeEvent(self, e) -> None:                                      # noqa: N802
        app = QApplication.instance()
        if app is not None and self._filtering:
            app.removeEventFilter(self)
            self._filtering = False
        try:
            self._panel.document_changed.disconnect(self.rebuild)
        except (AttributeError, RuntimeError, TypeError):
            pass
        super().closeEvent(e)

    def keyPressEvent(self, e) -> None:                                   # noqa: N802
        if e.key() == Qt.Key_Escape:
            self.close()
            return
        super().keyPressEvent(e)

    def restyle(self) -> None:
        self.setStyleSheet(f"""
        QFrame#chartPopover {{ background:{T.PANEL.name()}; border:1px solid {T.BORDER_HI.name()};
            border-radius:8px; }}
        QLabel {{ color:{T.INK.name()}; }}
        QLabel[role="title"] {{ font-weight:700; }}
        QLabel[role="muted"] {{ color:{T.MUTED.name()}; font-size:10px; }}
        QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background:{T.BODY.name()};
            color:{T.INK.name()}; border:1px solid {T.BORDER.name()}; border-radius:5px;
            padding:2px 5px; min-height:16px; min-width:150px; }}
        QCheckBox {{ color:{T.INK.name()}; }}
        QToolButton {{ background:transparent; color:{T.MUTED.name()}; border:none; padding:0 4px; }}
        QToolButton:hover {{ color:{T.INK.name()}; }}
        """)


__all__ = ["ChartPopover", "REGION_FIELDS", "REGION_TITLES"]
