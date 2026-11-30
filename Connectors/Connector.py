import json
import os
import mysql.connector
import pandas as pd


class Connector:
    def __init__(
        self,
        server: str = "localhost",
        port: int = 3306,
        database: str = "credit_scoring_db",
        username: str = "root",
        password: str | None = None,
    ):
        self.server = server
        self.port = port
        self.database = database
        self.username = username
        self.password = password if password is not None else os.getenv("MYSQL_PASSWORD", "@Obama123")
        self.conn = None

    def connect(self):
        if self.conn is None or not self.conn.is_connected():
            self.conn = mysql.connector.connect(
                host=self.server,
                port=self.port,
                database=self.database,
                user=self.username,
                password=self.password,
            )
        return self.conn

    def disconnect(self) -> None:
        if self.conn is not None and self.conn.is_connected():
            self.conn.close()
            self.conn = None

    def query_dataset(self, sql: str, params: tuple | None = None) -> pd.DataFrame:
        conn = self.connect()
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params or ())
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return pd.DataFrame(rows, columns=columns)
        finally:
            cursor.close()

    def execute(self, sql: str, params: tuple | None = None) -> int:
        conn = self.connect()
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params or ())
            conn.commit()
            return cursor.lastrowid
        finally:
            cursor.close()

    def execute_many(self, sql: str, data: list[tuple]) -> int:
        conn = self.connect()
        cursor = conn.cursor()
        try:
            cursor.executemany(sql, data)
            conn.commit()
            return cursor.rowcount
        finally:
            cursor.close()

    def save_scoring_transaction(self, applicant_data: tuple, loan_data: tuple, scoring_data: dict) -> int:
        conn = self.connect()
        cursor = conn.cursor()
        try:
            conn.start_transaction()
            cursor.execute(
                """
                INSERT INTO applicants (
                    person_age, person_income, person_home_ownership,
                    person_emp_length, cb_person_default_on_file, cb_person_cred_hist_length
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                applicant_data,
            )
            applicant_id = cursor.lastrowid

            cursor.execute(
                """
                INSERT INTO loan_applications (
                    applicant_id, loan_intent, loan_grade, loan_amnt,
                    loan_int_rate, loan_percent_income, loan_status, data_source
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (applicant_id, *loan_data),
            )
            loan_id = cursor.lastrowid

            cursor.execute(
                """
                INSERT INTO scoring_results (
                    loan_id, model_version, predicted_pd, credit_score,
                    cluster_id, risk_segment, decision, shap_top_reasons
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    loan_id,
                    scoring_data["model_version"],
                    scoring_data["predicted_pd"],
                    scoring_data["credit_score"],
                    scoring_data["cluster_id"],
                    scoring_data["risk_segment"],
                    scoring_data["decision"],
                    json.dumps(scoring_data["shap_top_reasons"], ensure_ascii=False),
                ),
            )
            conn.commit()
            return loan_id
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()