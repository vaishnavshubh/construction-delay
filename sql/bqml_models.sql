-- bqml_models.sql
-- OPTIONAL: train the same models inside BigQuery with BigQuery ML (no Python needed).
-- Useful when the team is SQL-first or wants scoring to run as a scheduled query.
-- Replace `proj` with your GCP project id.

-- 1. Logistic regression (interpretable; deployed model in the reference run)
CREATE OR REPLACE MODEL `proj.marts.bqml_overrun_logit`
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['significant_overrun'],
  auto_class_weights = FALSE,
  l2_reg = 1.0,
  data_split_method = 'CUSTOM',
  data_split_col = 'is_eval'          -- TRUE rows are held out for evaluation
) AS
SELECT
  * EXCEPT (activity_id, project_id, activity_name, subcontractor_id, planned_start, planned_finish,
            actual_start, actual_finish, snapshot_date, primary_delay_cause,
            overrun_days, finish_delay_days, overrun_ratio),
  EXTRACT(YEAR FROM snapshot_date) = 2023 AS is_eval
FROM `proj.marts.fct_activity_features`
WHERE snapshot_date < '2024-01-01';

-- 2. Boosted trees (BigQuery ML's XGBoost)
CREATE OR REPLACE MODEL `proj.marts.bqml_overrun_xgb`
OPTIONS (
  model_type = 'BOOSTED_TREE_CLASSIFIER',
  input_label_cols = ['significant_overrun'],
  max_iterations = 300, learn_rate = 0.05, max_tree_depth = 4, subsample = 0.8,
  data_split_method = 'CUSTOM', data_split_col = 'is_eval',
  enable_global_explain = TRUE
) AS
SELECT
  * EXCEPT (activity_id, project_id, activity_name, subcontractor_id, planned_start, planned_finish,
            actual_start, actual_finish, snapshot_date, primary_delay_cause,
            overrun_days, finish_delay_days, overrun_ratio),
  EXTRACT(YEAR FROM snapshot_date) = 2023 AS is_eval
FROM `proj.marts.fct_activity_features`
WHERE snapshot_date < '2024-01-01';

-- 3. Evaluate both on the untouched 2024+ test set
SELECT 'logit' AS model, * FROM ML.EVALUATE(MODEL `proj.marts.bqml_overrun_logit`,
  (SELECT * FROM `proj.marts.fct_activity_features` WHERE snapshot_date >= '2024-01-01'))
UNION ALL
SELECT 'xgb', * FROM ML.EVALUATE(MODEL `proj.marts.bqml_overrun_xgb`,
  (SELECT * FROM `proj.marts.fct_activity_features` WHERE snapshot_date >= '2024-01-01'));

-- 4. Global feature importance for the boosted tree
SELECT * FROM ML.GLOBAL_EXPLAIN(MODEL `proj.marts.bqml_overrun_xgb`) ORDER BY attribution DESC;

-- 5. Weekly scoring (schedule this as a BigQuery scheduled query every Friday)
--    Activities whose snapshot date falls in the last 7 days = entering the look-ahead.
CREATE OR REPLACE TABLE `proj.marts.activity_risk_scores_bqml` AS
SELECT
  CURRENT_DATE() AS scored_on,
  activity_id, project_id, activity_name, phase, trade, subcontractor_id,
  (SELECT p.prob FROM UNNEST(predicted_significant_overrun_probs) p WHERE p.label = 1) AS risk_probability
FROM ML.PREDICT(MODEL `proj.marts.bqml_overrun_logit`,
  (SELECT * FROM `proj.marts.fct_activity_features`
   WHERE snapshot_date > DATE_SUB(CURRENT_DATE(), INTERVAL 7 DAY)
     AND snapshot_date <= CURRENT_DATE()));
