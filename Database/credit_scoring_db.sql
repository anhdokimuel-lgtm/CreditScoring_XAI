SET sql_notes = 0;

CREATE DATABASE IF NOT EXISTS credit_scoring_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE credit_scoring_db;

DROP TABLE IF EXISTS scoring_results;
DROP TABLE IF EXISTS loan_applications;
DROP TABLE IF EXISTS applicants;

CREATE TABLE applicants (
    applicant_id INT AUTO_INCREMENT PRIMARY KEY,
    person_age INT NOT NULL,
    person_income DECIMAL(15, 2) NOT NULL,
    person_home_ownership VARCHAR(20) NOT NULL,
    person_emp_length DECIMAL(5, 2) NULL,
    cb_person_default_on_file CHAR(1) NOT NULL,
    cb_person_cred_hist_length INT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE loan_applications (
    loan_id INT AUTO_INCREMENT PRIMARY KEY,
    applicant_id INT NOT NULL,
    loan_intent VARCHAR(30) NOT NULL,
    loan_grade CHAR(1) NOT NULL,
    loan_amnt DECIMAL(15, 2) NOT NULL,
    loan_int_rate DECIMAL(5, 2) NULL,
    loan_percent_income DECIMAL(5, 4) NOT NULL,
    loan_status TINYINT NULL,
    data_source VARCHAR(20) NOT NULL DEFAULT 'HISTORICAL',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT chk_status CHECK (loan_status IN (0, 1)),
    CONSTRAINT fk_loan_applicant
        FOREIGN KEY (applicant_id) REFERENCES applicants(applicant_id)
        ON DELETE CASCADE,
    INDEX idx_loan_status (loan_status),
    INDEX idx_loan_grade (loan_grade)
);

CREATE TABLE scoring_results (
    scoring_id INT AUTO_INCREMENT PRIMARY KEY,
    loan_id INT NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    predicted_pd DECIMAL(6, 4) NOT NULL,
    credit_score INT NULL,
    cluster_id TINYINT NULL,
    risk_segment VARCHAR(30) NULL,
    decision VARCHAR(20) NOT NULL,
    shap_top_reasons JSON NULL,
    scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_scoring_loan
        FOREIGN KEY (loan_id) REFERENCES loan_applications(loan_id)
        ON DELETE CASCADE,
    INDEX idx_scoring_decision (decision)
);

SET sql_notes = 1;