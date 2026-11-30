USE credit_scoring_db;

INSERT INTO applicants (
    person_age,
    person_income,
    person_home_ownership,
    person_emp_length,
    cb_person_default_on_file,
    cb_person_cred_hist_length
)
VALUES (26, 60000.00, 'MORTGAGE', 4.00, 'N', 4);

SET @new_applicant_id = LAST_INSERT_ID();

INSERT INTO loan_applications (
    applicant_id,
    loan_intent,
    loan_grade,
    loan_amnt,
    loan_int_rate,
    loan_percent_income,
    loan_status,
    data_source
)
VALUES (@new_applicant_id, 'EDUCATION', 'A', 6000.00, 7.49, 0.1000, NULL, 'APP_ENTRY');

SET @new_loan_id = LAST_INSERT_ID();

INSERT INTO scoring_results (
    loan_id,
    model_version,
    predicted_pd,
    credit_score,
    cluster_id,
    risk_segment,
    decision,
    shap_top_reasons
)
VALUES (
    @new_loan_id,
    'v2.0_lgbm_isotonic',
    0.0420,
    615,
    2,
    'YOUNG_SMALL_LOAN',
    'APPROVED',
    JSON_ARRAY(
        JSON_OBJECT('feature', 'loan_grade', 'value', 'A', 'shap_impact', -0.6850, 'direction', 'Giam rui ro'),
        JSON_OBJECT('feature', 'person_home_ownership', 'value', 'MORTGAGE', 'shap_impact', -0.4120, 'direction', 'Giam rui ro')
    )
);