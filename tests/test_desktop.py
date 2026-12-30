"""Headless smoke/behavior tests for the PySide6 desktop workbench."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from app.main import PAGES, MainWindow
from app.views.audit import AuditView


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="session")
def window(qapp):
    w = MainWindow()
    w.show()
    qapp.processEvents()
    yield w
    w.close()


def test_window_has_all_views(window, qapp):
    assert set(window._views) == {p[0] for p in PAGES}
    for key, *_ in PAGES:
        window._switch(key)
        qapp.processEvents()
        assert window.stack.currentWidget() is window._views[key]


def test_audit_initial_state(window, qapp):
    window._switch("audit")
    audit: AuditView = window._views["audit"]
    qapp.processEvents()
    assert audit.query_list.count() == 200
    assert audit.table.rowCount() == 20
    assert audit.method.currentData() == "mia_lite"
    assert audit._payload is not None
    assert audit._payload["overview"]["n_candidates"] == 20
    assert audit._payload["overview"]["n_selected"] == 4
    assert audit.m_selected.value.text().startswith("4 / 20")
    assert audit.i_id.text() != "—"
    assert audit.inspector_status.text() in {"入选", "预算不足", "相关性不足", "单条超预算", "条数上限"}


def test_audit_method_switch_and_controls(window, qapp):
    audit: AuditView = window._views["audit"]
    idx = audit.method.findData("bm25")
    audit.method.setCurrentIndex(idx)
    qapp.processEvents()
    assert audit._payload["method"] == "bm25"
    assert audit.alpha.isEnabled() is False
    assert audit.half_life.isEnabled() is False
    assert audit.table.rowCount() == 20
    idx = audit.method.findData("mia_lite")
    audit.method.setCurrentIndex(idx)
    qapp.processEvents()
    assert audit.alpha.isEnabled() is True
    assert audit.half_life.isEnabled() is True


def test_audit_budget_and_query_change(window, qapp):
    audit: AuditView = window._views["audit"]
    audit.budget.setValue(80)
    qapp.processEvents()
    assert audit._payload["overview"]["budget"] == 80
    audit.budget.setValue(200)
    qapp.processEvents()
    q = next(x for x in audit._queries if x["query_id"] == "locomo_0001")
    audit.query_list.set_filter("")
    assert audit.query_list.select_query(q["query_id"])
    qapp.processEvents()
    assert audit._current_query["query_id"] == "locomo_0001"
    assert audit._payload["query"]["query_id"] == "locomo_0001"
    assert audit.table.rowCount() == 20


def test_custom_audit_files(window, qapp, tmp_path):
    audit: AuditView = window._views["audit"]
    root = Path(__file__).resolve().parents[1]
    audit.open_files(str(root / "data" / "samples" / "demo_dialog.json"), str(root / "data" / "samples" / "demo_memory.json"))
    qapp.processEvents()
    assert audit._payload is not None
    assert audit._payload["overview"]["n_candidates"] == 16
    assert audit.table.rowCount() == 16
    assert audit.question.text().startswith("When did Caroline")


def test_compare_and_ablation_tables(window, qapp):
    window._switch("compare")
    qapp.processEvents()
    cmp = window._views["compare"]
    assert cmp.leader.rowCount() == 7
    assert cmp.dataset_table.rowCount() == 7
    window._switch("ablation")
    qapp.processEvents()
    abl = window._views["ablation"]
    assert abl.controls.rowCount() == 4
    assert abl.variants.rowCount() == 3
    assert abl.cost_table.rowCount() == 13


def test_data_and_reports(window, qapp):
    window._switch("data")
    qapp.processEvents()
    data = window._views["data"]
    assert data.query_table.rowCount() == 200
    assert data.ds_table.rowCount() == 3
    data.search.setText("adoption")
    qapp.processEvents()
    assert data.query_table.rowCount() >= 1
    data.search.clear()
    window._switch("reports")
    qapp.processEvents()
    rep = window._views["reports"]
    assert rep.doc_table.rowCount() >= 15
    assert all(rep.doc_table.item(r, 3).text() == "存在" for r in range(rep.doc_table.rowCount()))


def test_open_query_from_data(window, qapp):
    window.open_query("perltqa_0001")
    qapp.processEvents()
    audit: AuditView = window._views["audit"]
    assert audit._current_query["query_id"] == "perltqa_0001"
    assert window.stack.currentWidget() is audit


def test_audit_live_pause_freezes_and_resumes(window, qapp):
    window._switch("audit")
    audit: AuditView = window._views["audit"]
    audit.budget.setValue(200)
    original = audit._current_query["query_id"]
    try:
        audit.set_live_paused(True)
        assert audit.live_pause_btn.text() == "继续实时重算"
        before_budget = audit._payload["overview"]["budget"]
        audit.budget.setValue(80)
        qapp.processEvents()
        assert audit._payload["overview"]["budget"] == before_budget
        other = "perltqa_0001" if original != "perltqa_0001" else "locomo_0001"
        assert audit.query_list.select_query(other)
        qapp.processEvents()
        assert audit._current_query["query_id"] == original
        audit.set_live_paused(False)
        qapp.processEvents()
        assert audit.live_pause_btn.text() == "暂停实时重算"
        assert audit._current_query["query_id"] == other
        assert audit._payload["overview"]["budget"] == 80
    finally:
        audit.set_live_paused(False, apply_pending=False)
        audit.budget.setValue(200)
        audit.query_list.select_query(original)
        qapp.processEvents()


def test_help_menu_has_usage_and_contact_without_paper(window, qapp):
    help_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "帮助")
    labels = [a.text() for a in help_menu.actions() if a.text()]
    assert not any("论文" in label for label in labels)
    assert any("使用说明与联系方式" in label for label in labels)
    assert any("README" in label for label in labels)

    from app.help import CONTACT_EMAIL, HelpDialog

    dlg = HelpDialog()
    text = dlg.browser.toPlainText()
    assert "使用方法" in text
    assert "联系方式" in text
    assert CONTACT_EMAIL in text
    assert "开始实时审计" in text and "暂停" in text and "继续" in text and "停止" in text
    dlg.close()


def test_about_includes_contact_and_no_paper(window, qapp, monkeypatch):
    captured = {}

    def fake_about(parent, title, text):
        captured["title"] = title
        captured["text"] = text

    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "about", fake_about)
    window.show_about()
    assert "关于 MemAudit-Lite" in captured["title"]
    assert "chen7230zz@gmail.com" in captured["text"]
    assert "论文" not in captured["text"]


def test_open_relative_document_resolves_project_root(window, qapp, monkeypatch):
    opened: list[str] = []
    missing: list[str] = []
    monkeypatch.setattr(
        "app.main.QDesktopServices.openUrl",
        lambda url: opened.append(url.toLocalFile()) or True,
    )
    monkeypatch.setattr(
        "app.main.QMessageBox.information",
        lambda *args, **kwargs: missing.append(str(args)),
    )
    window._open_path("docs/03_标注手册.md")
    assert not missing
    assert opened and Path(opened[0]).exists()
