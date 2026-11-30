import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from PyQt6 import uic
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import QApplication, QFileDialog, QHeaderView, QMainWindow, QMessageBox, QTableWidgetItem

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Connectors.Connector import Connector
from Models.model_classes import CalibratedCreditModel, CustomerSegmenter
from Models.xai_shap_explainer import CreditScoringExplainer
from Utils.FileUtil import FileUtil


class MainWindowEx(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi(Path(__file__).resolve().parent / "MainWindow.ui", self)

        self.scoring_model = FileUtil.load_model(PROJECT_ROOT / "Models" / "credit_scoring_calibrated.pkl")
        self.segmenter = FileUtil.load_model(PROJECT_ROOT / "Models" / "kmeans_segmentation.pkl")
        self.xai = CreditScoringExplainer(self.scoring_model, self.segmenter)
        self.model_version = f"v2.0_lgbm_{self.scoring_model.method}"

        self.page_size = 20
        self.current_page = 1
        self.total_pages = 1
        self.last_input_df = None
        self.last_result = None
        self.current_page_df = pd.DataFrame()

        self._setup_widgets_and_charts()
        self._connect_signals()
        self._update_dti_ratio()

        try:
            self.load_history_from_db()
            self.render_dashboard()
        except Exception as e:
            QMessageBox.warning(self, "Canh bao CSDL", f"Khong the tai du lieu ban dau tu MySQL:\n{e}")

    def _setup_widgets_and_charts(self) -> None:
        self.homeCombo.addItems(["RENT", "MORTGAGE", "OWN", "OTHER"])
        self.defaultCombo.addItems(["N", "Y"])
        self.intentCombo.addItems([
            "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"
        ])
        self.gradeCombo.addItems(["A", "B", "C", "D", "E", "F", "G"])
        self.gradeCombo.setCurrentText("B")
        self.decisionFilterCombo.addItems(["ALL", "APPROVED", "MANUAL_REVIEW", "REJECTED"])

        self.decisionLabel.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.decisionLabel.setStyleSheet("padding: 8px; border: 1px solid #cccccc; border-radius: 6px;")

        self.shapTable.setColumnCount(4)
        self.shapTable.setHorizontalHeaderLabels(["Bien so", "Gia tri", "Tac dong SHAP", "Chieu huong"])
        self.shapTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.historyTable.setColumnCount(8)
        self.historyTable.setHorizontalHeaderLabels([
            "Scoring ID", "Loan ID", "Model", "PD", "Score", "Phan khuc", "Quyet dinh", "Thoi gian"
        ])
        self.historyTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.shap_fig, self.shap_ax = plt.subplots(figsize=(5.5, 2.7))
        self.shap_canvas = FigureCanvas(self.shap_fig)
        self.shap_toolbar = NavigationToolbar(self.shap_canvas, self)
        self.shapPlotLayout.addWidget(self.shap_toolbar)
        self.shapPlotLayout.addWidget(self.shap_canvas)

        self.dash_fig, (self.dash_ax1, self.dash_ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
        self.dash_canvas = FigureCanvas(self.dash_fig)
        self.dash_toolbar = NavigationToolbar(self.dash_canvas, self)
        self.dashPlotLayout.addWidget(self.dash_toolbar)
        self.dashPlotLayout.addWidget(self.dash_canvas)

    def _connect_signals(self) -> None:
        self.incomeSpin.valueChanged.connect(self._update_dti_ratio)
        self.loanAmntSpin.valueChanged.connect(self._update_dti_ratio)
        self.scoreBtn.clicked.connect(self.run_scoring)
        self.saveBtn.clicked.connect(self.save_to_mysql)
        self.filterBtn.clicked.connect(self._reset_and_load_history)
        self.prevPageBtn.clicked.connect(self._prev_page)
        self.nextPageBtn.clicked.connect(self._next_page)
        self.deleteBtn.clicked.connect(self.delete_selected_record)
        self.importCsvBtn.clicked.connect(self.import_and_score_csv)
        self.exportExcelBtn.clicked.connect(self.export_excel)
        self.exportJsonBtn.clicked.connect(self.export_json)
        self.exportXmlBtn.clicked.connect(self.export_xml)
        self.refreshDashBtn.clicked.connect(self.render_dashboard)

    def _update_dti_ratio(self) -> None:
        income = max(self.incomeSpin.value(), 1.0)
        self.dtiValueLabel.setText(f"{self.loanAmntSpin.value() / income:.4f}")

    def _collect_input_df(self) -> pd.DataFrame:
        income = float(self.incomeSpin.value())
        loan_amnt = float(self.loanAmntSpin.value())
        return pd.DataFrame([{
            "person_age": int(self.ageSpin.value()),
            "person_income": income,
            "person_home_ownership": self.homeCombo.currentText(),
            "person_emp_length": float(self.empSpin.value()),
            "cb_person_default_on_file": self.defaultCombo.currentText(),
            "cb_person_cred_hist_length": int(self.credHistSpin.value()),
            "loan_intent": self.intentCombo.currentText(),
            "loan_grade": self.gradeCombo.currentText(),
            "loan_amnt": loan_amnt,
            "loan_int_rate": float(self.intRateSpin.value()),
            "loan_percent_income": round(loan_amnt / max(income, 1.0), 4),
        }])

    def _plot_shap_bar(self, reasons: list[dict]) -> None:
        self.shap_ax.clear()
        top_items = list(reversed(reasons))
        labels = [f"{r['feature']} ({r['value']})" for r in top_items]
        impacts = [r["shap_impact"] for r in top_items]
        colors = ["#d9534f" if val > 0 else "#2e8b57" for val in impacts]

        bars = self.shap_ax.barh(labels, impacts, color=colors)
        self.shap_ax.axvline(0, color="#555555", linewidth=0.9)
        self.shap_ax.margins(x=0.20)
        self.shap_ax.set_title("SHAP Impact (Top 5 yeu to)", fontsize=10)
        self.shap_ax.tick_params(axis="both", labelsize=8)
        for bar, val in zip(bars, impacts):
            offset = 0.05 if val >= 0 else -0.05
            ha = "left" if val >= 0 else "right"
            self.shap_ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=8,
            )
        self.shap_fig.tight_layout()
        self.shap_canvas.draw()

    def run_scoring(self) -> None:
        input_df = self._collect_input_df()
        result = self.xai.score_and_explain(input_df, top_n=5)
        self.last_input_df = input_df
        self.last_result = result
        self.saveBtn.setEnabled(True)

        decision = result["decision"]
        color_map = {
            "APPROVED": "#d4edda; color: #155724;",
            "MANUAL_REVIEW": "#fff3cd; color: #856404;",
            "REJECTED": "#f8d7da; color: #721c24;",
        }
        style = color_map.get(decision, "#eeeeee; color: #333333;")
        self.decisionLabel.setText(f"QUYET DINH: {decision}")
        self.decisionLabel.setStyleSheet(f"padding: 8px; border-radius: 6px; background-color: {style}")
        self.metricsLabel.setText(
            f"PD: {result['predicted_pd'] * 100:.2f}%  |  "
            f"Credit Score: {result['credit_score']}  |  "
            f"Phan khuc: {result['risk_segment']}"
        )

        reasons = result["top_reasons"]
        self._plot_shap_bar(reasons)
        self.shapTable.setRowCount(len(reasons))
        for r_idx, item in enumerate(reasons):
            self.shapTable.setItem(r_idx, 0, QTableWidgetItem(str(item["feature"])))
            self.shapTable.setItem(r_idx, 1, QTableWidgetItem(str(item["value"])))
            self.shapTable.setItem(r_idx, 2, QTableWidgetItem(f"{item['shap_impact']:+.4f}"))
            dir_item = QTableWidgetItem(str(item["direction"]))
            dir_item.setForeground(QColor("#b02a37") if item["shap_impact"] > 0 else QColor("#146c43"))
            self.shapTable.setItem(r_idx, 3, dir_item)

        self.noticeTextEdit.setPlainText(result["adverse_action_notice"])

    def save_to_mysql(self) -> None:
        if self.last_input_df is None or self.last_result is None:
            return
        row = self.last_input_df.iloc[0]
        res = self.last_result
        db = Connector()
        try:
            loan_id = db.save_scoring_transaction(
                (
                    int(row["person_age"]),
                    float(row["person_income"]),
                    str(row["person_home_ownership"]),
                    float(row["person_emp_length"]),
                    str(row["cb_person_default_on_file"]),
                    int(row["cb_person_cred_hist_length"]),
                ),
                (
                    str(row["loan_intent"]),
                    str(row["loan_grade"]),
                    float(row["loan_amnt"]),
                    float(row["loan_int_rate"]),
                    float(row["loan_percent_income"]),
                    None,
                    "APP_ENTRY",
                ),
                {
                    "model_version": self.model_version,
                    "predicted_pd": float(res["predicted_pd"]),
                    "credit_score": int(res["credit_score"]),
                    "cluster_id": int(res["cluster_id"]),
                    "risk_segment": str(res["risk_segment"]),
                    "decision": str(res["decision"]),
                    "shap_top_reasons": res["top_reasons"],
                },
            )
            self.saveBtn.setEnabled(False)
            QMessageBox.information(self, "Thanh cong", f"Da luu ho so loan_id = {loan_id}.")
            self._reset_and_load_history()
        except Exception as e:
            QMessageBox.critical(self, "Loi MySQL", str(e))
        finally:
            db.disconnect()

    def _reset_and_load_history(self) -> None:
        self.current_page = 1
        self.load_history_from_db()

    def _prev_page(self) -> None:
        if self.current_page > 1:
            self.current_page -= 1
            self.load_history_from_db()

    def _next_page(self) -> None:
        if self.current_page < self.total_pages:
            self.current_page += 1
            self.load_history_from_db()

    def _build_history_where(self) -> tuple[str, list]:
        conditions = []
        params = []
        loan_kw = self.searchInput.text().strip()
        dec_val = self.decisionFilterCombo.currentText()

        if loan_kw:
            if loan_kw.isdigit():
                conditions.append("loan_id = %s")
                params.append(int(loan_kw))
            else:
                like_kw = f"%{loan_kw}%"
                conditions.append("(risk_segment LIKE %s OR decision LIKE %s OR model_version LIKE %s)")
                params.extend([like_kw, like_kw, like_kw])

        if dec_val != "ALL":
            conditions.append("decision = %s")
            params.append(dec_val)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return where_clause, params

    def load_history_from_db(self) -> None:
        db = Connector()
        try:
            where_clause, params = self._build_history_where()
            count_df = db.query_dataset(
                f"SELECT COUNT(*) AS cnt FROM scoring_results {where_clause};",
                tuple(params) if params else None,
            )
            total_rows = int(count_df.loc[0, "cnt"])
            self.total_pages = max(1, math.ceil(total_rows / self.page_size))
            self.current_page = min(self.current_page, self.total_pages)
            offset = (self.current_page - 1) * self.page_size

            sql = f"""
                SELECT scoring_id, loan_id, model_version, predicted_pd,
                       credit_score, risk_segment, decision, scored_at
                FROM scoring_results
                {where_clause}
                ORDER BY scoring_id DESC
                LIMIT %s OFFSET %s;
            """
            query_params = tuple(params + [self.page_size, offset])
            df_hist = db.query_dataset(sql, query_params)
            self.current_page_df = df_hist

            self.historyTable.setRowCount(len(df_hist))
            for r_idx, row in df_hist.iterrows():
                for c_idx, col in enumerate(df_hist.columns):
                    self.historyTable.setItem(r_idx, c_idx, QTableWidgetItem(str(row[col])))

            self.pageInfoLabel.setText(f"Trang {self.current_page} / {self.total_pages} (Tong {total_rows} ho so)")
            self.prevPageBtn.setEnabled(self.current_page > 1)
            self.nextPageBtn.setEnabled(self.current_page < self.total_pages)
        except Exception as e:
            QMessageBox.critical(self, "Loi MySQL", str(e))
        finally:
            db.disconnect()

    def _fetch_all_filtered_history(self) -> pd.DataFrame:
        db = Connector()
        try:
            where_clause, params = self._build_history_where()
            sql = f"""
                SELECT scoring_id, loan_id, model_version, predicted_pd,
                       credit_score, risk_segment, decision, scored_at
                FROM scoring_results
                {where_clause}
                ORDER BY scoring_id DESC;
            """
            return db.query_dataset(sql, tuple(params) if params else None)
        finally:
            db.disconnect()

    def delete_selected_record(self) -> None:
        selected_row = self.historyTable.currentRow()
        if selected_row < 0:
            QMessageBox.warning(self, "Thong bao", "Vui long chon 1 dong de xoa.")
            return
        loan_id = int(self.historyTable.item(selected_row, 1).text())
        if QMessageBox.question(self, "Xac nhan", f"Xoa ho so loan_id = {loan_id}?") != QMessageBox.StandardButton.Yes:
            return
        db = Connector()
        try:
            db.execute("DELETE FROM loan_applications WHERE loan_id = %s;", (loan_id,))
            self.load_history_from_db()
        except Exception as e:
            QMessageBox.critical(self, "Loi MySQL", str(e))
        finally:
            db.disconnect()

    def import_and_score_csv(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Chon file CSV ho so", "", "CSV Files (*.csv)")
        if not file_path:
            return
        db = Connector()
        saved_count = 0
        try:
            df_batch = pd.read_csv(file_path)
            if df_batch.empty:
                QMessageBox.warning(self, "Thong bao", "File CSV khong co du lieu.")
                return

            if "loan_percent_income" not in df_batch.columns:
                df_batch["loan_percent_income"] = (
                    df_batch["loan_amnt"] / df_batch["person_income"].replace(0, pd.NA)
                ).round(4)

            valid_mask = (
                df_batch["person_age"].between(18, 100)
                & (df_batch["person_income"] > 0)
                & (df_batch["loan_amnt"] > 0)
                & (df_batch["loan_int_rate"].fillna(0) >= 0)
                & df_batch["loan_percent_income"].notna()
            )
            df_batch = df_batch[valid_mask].reset_index(drop=True)
            if df_batch.empty:
                QMessageBox.warning(self, "Thong bao", "Khong co ho so hop le sau kiem tra GIGO.")
                return

            for idx in range(len(df_batch)):
                single_df = df_batch.iloc[[idx]]
                res = self.xai.score_and_explain(single_df, top_n=5)
                row = single_df.iloc[0]
                db.save_scoring_transaction(
                    (
                        int(row["person_age"]),
                        float(row["person_income"]),
                        str(row["person_home_ownership"]),
                        None if pd.isna(row["person_emp_length"]) else float(row["person_emp_length"]),
                        str(row["cb_person_default_on_file"]),
                        int(row["cb_person_cred_hist_length"]),
                    ),
                    (
                        str(row["loan_intent"]),
                        str(row["loan_grade"]),
                        float(row["loan_amnt"]),
                        None if pd.isna(row["loan_int_rate"]) else float(row["loan_int_rate"]),
                        float(row["loan_percent_income"]),
                        None,
                        "APP_ENTRY",
                    ),
                    {
                        "model_version": self.model_version,
                        "predicted_pd": float(res["predicted_pd"]),
                        "credit_score": int(res["credit_score"]),
                        "cluster_id": int(res["cluster_id"]),
                        "risk_segment": str(res["risk_segment"]),
                        "decision": str(res["decision"]),
                        "shap_top_reasons": res["top_reasons"],
                    },
                )
                saved_count += 1
            QMessageBox.information(self, "Hoan tat", f"Da cham diem va luu {saved_count} ho so.")
            self._reset_and_load_history()
        except Exception as e:
            QMessageBox.critical(self, "Loi Import CSV", str(e))
        finally:
            db.disconnect()

    def export_excel(self) -> None:
        try:
            df_export = self._fetch_all_filtered_history()
            if df_export.empty:
                QMessageBox.information(self, "Thong bao", "Khong co du lieu de xuat.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Luu Excel", "scoring_history.xlsx", "Excel Files (*.xlsx)")
            if path:
                df_export.to_excel(path, index=False)
                QMessageBox.information(self, "Thanh cong", f"Da xuat {len(df_export)} dong ra Excel: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Loi Export Excel", str(e))

    def export_json(self) -> None:
        try:
            df_export = self._fetch_all_filtered_history()
            if df_export.empty:
                QMessageBox.information(self, "Thong bao", "Khong co du lieu de xuat.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Luu JSON", "scoring_history.json", "JSON Files (*.json)")
            if path:
                df_export["scored_at"] = df_export["scored_at"].astype(str)
                df_export.to_json(path, orient="records", indent=2, force_ascii=False)
                QMessageBox.information(self, "Thanh cong", f"Da xuat {len(df_export)} dong ra JSON: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Loi Export JSON", str(e))

    def export_xml(self) -> None:
        try:
            df_export = self._fetch_all_filtered_history()
            if df_export.empty:
                QMessageBox.information(self, "Thong bao", "Khong co du lieu de xuat.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Luu XML", "scoring_history.xml", "XML Files (*.xml)")
            if path:
                root = ET.Element("ScoringResults")
                for _, row in df_export.iterrows():
                    rec = ET.SubElement(root, "Record")
                    for col in df_export.columns:
                        el = ET.SubElement(rec, col)
                        el.text = str(row[col])
                ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
                QMessageBox.information(self, "Thanh cong", f"Da xuat {len(df_export)} dong ra XML: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Loi Export XML", str(e))

    def render_dashboard(self) -> None:
        db = Connector()
        try:
            df_grade = db.query_dataset(
                """
                SELECT loan_grade, ROUND(AVG(loan_status) * 100, 2) AS default_pct
                FROM loan_applications
                WHERE data_source = 'HISTORICAL' AND loan_status IS NOT NULL
                GROUP BY loan_grade
                ORDER BY loan_grade;
                """
            )
            df_hist = db.query_dataset(
                """
                SELECT a.person_age, a.person_income, a.person_emp_length,
                       l.loan_amnt, l.loan_int_rate, l.loan_percent_income,
                       a.cb_person_cred_hist_length, l.loan_status
                FROM loan_applications l
                JOIN applicants a ON l.applicant_id = a.applicant_id
                WHERE l.data_source = 'HISTORICAL' AND l.loan_status IS NOT NULL;
                """
            )
        except Exception as e:
            QMessageBox.critical(self, "Loi Dashboard", str(e))
            return
        finally:
            db.disconnect()

        if df_grade.empty or df_hist.empty:
            return

        for col in df_hist.columns:
            df_hist[col] = pd.to_numeric(df_hist[col], errors="coerce")

        seg_pred = self.segmenter.predict(df_hist)
        df_hist["risk_segment"] = seg_pred["risk_segment"].values
        seg_summary = df_hist.groupby("risk_segment")["loan_status"].agg(
            count="count", default_pct=lambda s: round(s.mean() * 100, 2)
        ).reset_index()

        self.dash_ax1.clear()
        self.dash_ax1.bar(df_grade["loan_grade"], df_grade["default_pct"], color="#2b6cb0")
        self.dash_ax1.set_title("Ty le vo no (%) theo Loan Grade")
        self.dash_ax1.set_ylabel("Ty le vo no (%)")

        self.dash_ax2.clear()
        self.dash_ax2.bar(seg_summary["risk_segment"], seg_summary["default_pct"], color="#dd6b20")
        self.dash_ax2.set_title("Ty le vo no lich su (%) theo Phan khuc K-Means")
        self.dash_ax2.tick_params(axis="x", labelsize=8, rotation=12)

        self.dash_fig.tight_layout()
        self.dash_canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindowEx()
    window.show()
    sys.exit(app.exec())