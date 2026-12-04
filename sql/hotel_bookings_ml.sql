-- =============================================================================================
-- Hotel Booking Cancellations, Pricing & Guest Segmentation (BigQuery ML)
-- Author: Eyas Khaled Mohammad Nofal
-- Programme: ASAC Data Science & Analytics (2026/2027) — Machine Learning Assignment 2
-- Platform: Google BigQuery / BigQuery ML
-- =============================================================================================
-- Dataset: ml.hotel_bookings (119,390 bookings across City Hotel & Resort Hotel, 2015–2017)
-- Contents:
--   0. Deterministic Train / Validation / Test Split (60% / 20% / 20%)
--   1. Exploratory Data Analysis (EDA)
--   2. Data Leakage Investigation
--   3.1 Classification: Cancellation Prediction (LOGISTIC_REG) & Cost-Based Threshold Tuning
--   3.2 Regression: Room Price (ADR) Prediction (LINEAR_REG) & Baseline Comparisons
--   3.3 Clustering: Guest Segmentation (KMEANS++)
--   4. Bonus Deep-Dives (B1–B7): Root-Cause Analysis, Explainable AI, Leakage Proof,
--      Feature Engineering (hotel_month), K Selection & Fairness Audit
-- =============================================================================================


-- =============================================================================================
-- 0. DETERMINISTIC TRAIN / VALIDATION / TEST SPLIT (60% / 20% / 20%)
-- =============================================================================================
CREATE OR REPLACE VIEW ml.hotel_groups AS
SELECT
  *,
  CASE MOD(ROW_NUMBER() OVER (ORDER BY booking_id), 5)
    WHEN 3 THEN 'validation'
    WHEN 4 THEN 'test'
    ELSE 'train'
  END AS split
FROM ml.hotel_bookings;

-- Verify split counts (train: 71,634 | validation: 23,878 | test: 23,878)
SELECT
  split,
  COUNT(*) AS bookings
FROM ml.hotel_groups
GROUP BY split
ORDER BY split;


-- =============================================================================================
-- 1. EXPLORATORY DATA ANALYSIS (EDA)
-- =============================================================================================

-- 1.1 Booking volume and date range by hotel
SELECT
  hotel,
  COUNT(*) AS bookings,
  MIN(arrival_date_year) AS first_year,
  MAX(arrival_date_year) AS last_year
FROM ml.hotel_bookings
GROUP BY hotel;

-- 1.2 Overall cancellation rate (37.0% — 44,224 of 119,390 bookings)
SELECT
  COUNT(*) AS bookings,
  SUM(is_canceled) AS cancelled,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings;

-- 1.2 Cancellation rate by hotel (City Hotel: 41.7% | Resort Hotel: 27.8%)
SELECT
  hotel,
  COUNT(*) AS bookings,
  SUM(is_canceled) AS cancelled,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings
GROUP BY hotel;

-- 1.3 Cancellation rate by deposit type (Non Refund anomaly: 99.4% cancelled)
SELECT
  deposit_type,
  COUNT(*) AS bookings,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings
GROUP BY deposit_type
ORDER BY bookings DESC;

-- 1.4 Cancellation rate by booking lead time (9.6% at 0–7 days -> 67.7% over a year)
SELECT
  CASE
    WHEN lead_time <= 7   THEN '1: 0-7 days'
    WHEN lead_time <= 30  THEN '2: 8-30 days'
    WHEN lead_time <= 90  THEN '3: 31-90 days'
    WHEN lead_time <= 180 THEN '4: 91-180 days'
    WHEN lead_time <= 365 THEN '5: 181-365 days'
    ELSE '6: over a year'
  END AS lead_band,
  COUNT(*) AS bookings,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings
GROUP BY lead_band
ORDER BY lead_band;

-- 1.5 Data quality checks on room price (ADR), adults, and stay duration
SELECT
  MIN(adr) AS lowest_price,
  MAX(adr) AS highest_price,
  ROUND(AVG(adr), 2) AS average_price,
  COUNTIF(adr < 0) AS below_zero,
  COUNTIF(adr = 0) AS exactly_zero,
  COUNTIF(adr > 1000) AS over_1000,
  COUNTIF(adults = 0) AS no_adults,
  COUNTIF(stays_in_weekend_nights + stays_in_week_nights = 0) AS zero_nights
FROM ml.hotel_bookings;

-- 1.5 Monthly average price by hotel (valid non-cancelled bookings)
SELECT
  arrival_date_month,
  ROUND(AVG(IF(hotel = 'Resort Hotel', adr, NULL)), 1) AS resort_price,
  ROUND(AVG(IF(hotel = 'City Hotel', adr, NULL)), 1) AS city_price
FROM ml.hotel_bookings
WHERE is_canceled = 0 AND adr > 0 AND adr < 1000
GROUP BY arrival_date_month
ORDER BY resort_price DESC;


-- =============================================================================================
-- 2. DATA LEAKAGE INVESTIGATION
-- =============================================================================================

-- Leak 1: reservation_status maps 1:1 to is_canceled (only known after outcome)
SELECT
  reservation_status,
  is_canceled,
  COUNT(*) AS bookings
FROM ml.hotel_bookings
GROUP BY reservation_status, is_canceled
ORDER BY reservation_status;

-- Leak 2: required_car_parking_spaces > 0 has 0.0% cancellation (recorded at check-in)
SELECT
  required_car_parking_spaces > 0 AS asked_for_parking,
  COUNT(*) AS bookings,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings
GROUP BY asked_for_parking;

-- Leak 3: assigned_room_type != reserved_room_type has only 5.4% cancellation (upgrades at check-in)
SELECT
  reserved_room_type = assigned_room_type AS got_the_room_booked,
  COUNT(*) AS bookings,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct
FROM ml.hotel_bookings
GROUP BY got_the_room_booked;


-- =============================================================================================
-- 3.1 CLASSIFICATION: CANCELLATION PREDICTION (LOGISTIC_REG)
-- =============================================================================================

-- Consultant's leaky baseline (100% validation accuracy — unusable in production)
CREATE OR REPLACE MODEL ml.cancel_everything
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['is_canceled'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT * EXCEPT (booking_id, split, reservation_status_date)
FROM ml.hotel_groups
WHERE split = 'train';

SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_everything,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
);

-- Production-safe model using ONLY features known on the day of booking
CREATE OR REPLACE MODEL ml.cancel_honest
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['is_canceled'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  is_canceled,
  hotel, lead_time, arrival_date_month,
  stays_in_weekend_nights, stays_in_week_nights,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  is_repeated_guest, previous_cancellations, previous_bookings_not_canceled,
  reserved_room_type, deposit_type, adr
FROM ml.hotel_groups
WHERE split = 'train';

-- Evaluate on validation set (default threshold = 0.5)
SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_honest,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
);

-- Check 1: Naive "nobody cancels" baseline on validation set (63.0%)
SELECT ROUND(COUNTIF(is_canceled = 0) / COUNT(*) * 100, 1) AS nobody_cancels_right_pct
FROM ml.hotel_groups
WHERE split = 'validation';

-- Check 2: High-confidence predictions (p_cancel >= 0.9) by deposit type
WITH scored AS (
  SELECT
    booking_id, deposit_type, is_canceled,
    (SELECT prob FROM UNNEST(predicted_is_canceled_probs) WHERE label = 1) AS p_cancel
  FROM ML.PREDICT(
    MODEL ml.cancel_honest,
    (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
  )
)
SELECT
  deposit_type,
  COUNT(*) AS very_sure_bookings
FROM scored
WHERE p_cancel >= 0.9
GROUP BY deposit_type
ORDER BY very_sure_bookings DESC;

-- Check 3: Model vs. naive baseline on No Deposit bookings only (72.6% vs. 71.7%)
SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_honest,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation' AND deposit_type = 'No Deposit')
);

SELECT ROUND(COUNTIF(is_canceled = 0) / COUNT(*) * 100, 1) AS nobody_cancels_right_pct
FROM ml.hotel_groups
WHERE split = 'validation' AND deposit_type = 'No Deposit';

-- Cost-based threshold optimization (€200 per overbooked guest | €100 per empty room)
-- Optimal threshold = 0.7 (€597,600 total cost)
WITH scored AS (
  SELECT
    is_canceled,
    (SELECT prob FROM UNNEST(predicted_is_canceled_probs) WHERE label = 1) AS p_cancel
  FROM ML.PREDICT(
    MODEL ml.cancel_honest,
    (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
  )
)
SELECT
  threshold,
  ROUND(COUNTIF((p_cancel >= threshold) = (is_canceled = 1)) / COUNT(*), 3) AS accuracy,
  COUNTIF(p_cancel >= threshold AND is_canceled = 0) AS guests_with_no_room,
  COUNTIF(p_cancel < threshold AND is_canceled = 1) AS empty_rooms,
  COUNTIF(p_cancel >= threshold AND is_canceled = 0) * 200
    + COUNTIF(p_cancel < threshold AND is_canceled = 1) * 100 AS cost_eur
FROM scored
CROSS JOIN UNNEST([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) AS threshold
GROUP BY threshold
ORDER BY threshold;

-- Final held-out test set evaluation at optimal threshold = 0.7
-- Results: Accuracy 74.82% | Precision 99.48% | Recall 32.20% | ROC AUC 0.787
SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_honest,
  (SELECT * FROM ml.hotel_groups WHERE split = 'test'),
  STRUCT(0.7 AS threshold)
);


-- =============================================================================================
-- 3.2 REGRESSION: ROOM PRICE (ADR) PREDICTION (LINEAR_REG)
-- =============================================================================================

-- Clean price model (excluding adr <= 0 and adr >= 1000 outliers)
CREATE OR REPLACE MODEL ml.price_clean
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['adr'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  adr,
  hotel, arrival_date_month, reserved_room_type,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  lead_time, stays_in_weekend_nights, stays_in_week_nights,
  is_repeated_guest, total_of_special_requests
FROM ml.hotel_groups
WHERE split = 'train' AND adr > 0 AND adr < 1000;

-- Evaluate on validation set (MAE: €22.29 | R²: 0.5755)
SELECT *
FROM ML.EVALUATE(
  MODEL ml.price_clean,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation' AND adr > 0 AND adr < 1000)
);

-- Baseline 1: Global training mean guess (MAE: €35.66)
WITH train AS (
  SELECT AVG(adr) AS avg_price
  FROM ml.hotel_groups
  WHERE split = 'train' AND adr > 0 AND adr < 1000
)
SELECT ROUND(AVG(ABS(v.adr - t.avg_price)), 2) AS mae_average_guess
FROM ml.hotel_groups AS v
CROSS JOIN train AS t
WHERE v.split = 'validation' AND v.adr > 0 AND v.adr < 1000;

-- Baseline 2: Hotel + Month average guess (MAE: €26.51)
WITH rule AS (
  SELECT hotel, arrival_date_month, AVG(adr) AS rule_price
  FROM ml.hotel_groups
  WHERE split = 'train' AND adr > 0 AND adr < 1000
  GROUP BY hotel, arrival_date_month
)
SELECT ROUND(AVG(ABS(v.adr - r.rule_price)), 2) AS mae_hotel_month_guess
FROM ml.hotel_groups AS v
JOIN rule AS r USING (hotel, arrival_date_month)
WHERE v.split = 'validation' AND v.adr > 0 AND v.adr < 1000;

-- Error diagnosis: Resort Hotel seasonality in August (€190.71 actual vs. €141.43 predicted)
SELECT
  arrival_date_month,
  COUNT(*) AS bookings,
  ROUND(AVG(adr), 2) AS actual_average_price,
  ROUND(AVG(predicted_adr), 2) AS predicted_average_price
FROM ML.PREDICT(
  MODEL ml.price_clean,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation' AND adr > 0 AND adr < 1000)
)
WHERE hotel = 'Resort Hotel' AND arrival_date_month IN ('August', 'January')
GROUP BY arrival_date_month;


-- =============================================================================================
-- 3.3 CLUSTERING: GUEST SEGMENTATION (KMEANS++)
-- =============================================================================================

CREATE OR REPLACE MODEL ml.guests_k4
OPTIONS (
  model_type = 'KMEANS',
  num_clusters = 4,
  kmeans_init_method = 'KMEANS++',
  standardize_features = TRUE
) AS
SELECT
  lead_time,
  stays_in_weekend_nights + stays_in_week_nights AS nights,
  adults,
  IFNULL(children, 0) + babies AS kids,
  adr,
  total_of_special_requests
FROM ml.hotel_bookings
WHERE is_canceled = 0 AND adr > 0 AND adr < 1000;

-- Profile the 4 guest segments in business-readable units
SELECT
  centroid_id AS segment,
  COUNT(*) AS bookings,
  ROUND(AVG(lead_time), 0) AS avg_days_booked_before,
  ROUND(AVG(nights), 1) AS avg_nights,
  ROUND(AVG(adults), 1) AS avg_adults,
  ROUND(AVG(kids), 2) AS avg_kids,
  ROUND(AVG(adr), 0) AS avg_price,
  ROUND(AVG(total_of_special_requests), 1) AS avg_requests,
  ROUND(COUNTIF(hotel = 'Resort Hotel') / COUNT(*) * 100, 0) AS pct_resort,
  ROUND(COUNTIF(market_segment = 'Groups') / COUNT(*) * 100, 0) AS pct_groups,
  ROUND(COUNTIF(market_segment = 'Corporate') / COUNT(*) * 100, 0) AS pct_companies,
  ROUND(COUNTIF(arrival_date_month IN ('July', 'August')) / COUNT(*) * 100, 0) AS pct_july_august
FROM ML.PREDICT(
  MODEL ml.guests_k4,
  (SELECT
     *,
     stays_in_weekend_nights + stays_in_week_nights AS nights,
     IFNULL(children, 0) + babies AS kids
   FROM ml.hotel_bookings
   WHERE is_canceled = 0 AND adr > 0 AND adr < 1000)
)
GROUP BY segment
ORDER BY bookings DESC;


-- =============================================================================================
-- 4. BONUS DEEP-DIVES (B1–B7)
-- =============================================================================================

-- B1: Root-cause investigation of the 99.4% Non Refund cancellation anomaly
SELECT
  market_segment,
  COUNT(*) AS bookings,
  ROUND(AVG(is_canceled) * 100, 1) AS cancel_pct,
  ROUND(AVG(lead_time), 0) AS avg_lead_days,
  ROUND(COUNTIF(country = 'PRT') / COUNT(*) * 100, 1) AS pct_portugal
FROM ml.hotel_bookings
WHERE deposit_type = 'Non Refund'
GROUP BY market_segment
ORDER BY bookings DESC;

-- B2: Explainable AI (ML.EXPLAIN_PREDICT) on a high-risk No Deposit booking
WITH scored AS (
  SELECT
    booking_id, deposit_type,
    (SELECT prob FROM UNNEST(predicted_is_canceled_probs) WHERE label = 1) AS p_cancel
  FROM ML.PREDICT(
    MODEL ml.cancel_honest,
    (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
  )
)
SELECT booking_id, ROUND(p_cancel, 3) AS p_cancel
FROM scored
WHERE deposit_type = 'No Deposit' AND p_cancel >= 0.5
ORDER BY p_cancel DESC
LIMIT 10;

SELECT *
FROM ML.EXPLAIN_PREDICT(
  MODEL ml.cancel_honest,
  (SELECT * FROM ml.hotel_groups WHERE booking_id = 15153),
  STRUCT(5 AS top_k_features)
);

-- B3: Impact of unfiltered outliers on price regression (produces negative predicted prices)
CREATE OR REPLACE MODEL ml.price_all_rows
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['adr'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  adr,
  hotel, arrival_date_month, reserved_room_type,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  lead_time, stays_in_weekend_nights, stays_in_week_nights,
  is_repeated_guest, total_of_special_requests
FROM ml.hotel_groups
WHERE split = 'train';

SELECT
  ROUND(MIN(predicted_adr), 2) AS lowest_price,
  COUNTIF(predicted_adr < 0) AS below_zero
FROM ML.PREDICT(
  MODEL ml.price_all_rows,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
);

-- B4: Proving subtle check-in leakage (assigned_room_type & required_car_parking_spaces)
CREATE OR REPLACE MODEL ml.cancel_leaks
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['is_canceled'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  is_canceled,
  hotel, lead_time, arrival_date_month,
  stays_in_weekend_nights, stays_in_week_nights,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  is_repeated_guest, previous_cancellations, previous_bookings_not_canceled,
  reserved_room_type, deposit_type, adr,
  assigned_room_type, required_car_parking_spaces
FROM ml.hotel_groups
WHERE split = 'train';

SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_leaks,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
);

-- B5: Feature engineering — fixing Resort August seasonality with hotel_month interaction
-- Reduces August Resort error from €49.28 (€141.43 pred) to €2.40 (€188.31 pred vs €190.71 actual)
CREATE OR REPLACE MODEL ml.price_hotel_month
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['adr'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  adr,
  hotel, arrival_date_month,
  CONCAT(hotel, ' ', arrival_date_month) AS hotel_month,
  reserved_room_type,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  lead_time, stays_in_weekend_nights, stays_in_week_nights,
  is_repeated_guest, total_of_special_requests
FROM ml.hotel_groups
WHERE split = 'train' AND adr > 0 AND adr < 1000;

SELECT
  arrival_date_month,
  COUNT(*) AS bookings,
  ROUND(AVG(adr), 2) AS actual_average_price,
  ROUND(AVG(predicted_adr), 2) AS predicted_average_price
FROM ML.PREDICT(
  MODEL ml.price_hotel_month,
  (SELECT *, CONCAT(hotel, ' ', arrival_date_month) AS hotel_month
   FROM ml.hotel_groups
   WHERE split = 'validation' AND adr > 0 AND adr < 1000)
)
WHERE hotel = 'Resort Hotel' AND arrival_date_month IN ('August', 'January')
GROUP BY arrival_date_month;

-- B6: Cluster count evaluation (k = 3 vs. k = 4 vs. k = 5 via Davies-Bouldin Index)
CREATE OR REPLACE MODEL ml.guests_k3
OPTIONS (
  model_type = 'KMEANS',
  num_clusters = 3,
  kmeans_init_method = 'KMEANS++',
  standardize_features = TRUE
) AS
SELECT
  lead_time,
  stays_in_weekend_nights + stays_in_week_nights AS nights,
  adults,
  IFNULL(children, 0) + babies AS kids,
  adr,
  total_of_special_requests
FROM ml.hotel_bookings
WHERE is_canceled = 0 AND adr > 0 AND adr < 1000;

CREATE OR REPLACE MODEL ml.guests_k5
OPTIONS (
  model_type = 'KMEANS',
  num_clusters = 5,
  kmeans_init_method = 'KMEANS++',
  standardize_features = TRUE
) AS
SELECT
  lead_time,
  stays_in_weekend_nights + stays_in_week_nights AS nights,
  adults,
  IFNULL(children, 0) + babies AS kids,
  adr,
  total_of_special_requests
FROM ml.hotel_bookings
WHERE is_canceled = 0 AND adr > 0 AND adr < 1000;

SELECT 'k=3' AS model, * FROM ML.EVALUATE(MODEL ml.guests_k3)
UNION ALL
SELECT 'k=4' AS model, * FROM ML.EVALUATE(MODEL ml.guests_k4)
UNION ALL
SELECT 'k=5' AS model, * FROM ML.EVALUATE(MODEL ml.guests_k5);

-- B7: Ethical AI / Fairness audit — evaluating guest nationality (country) in cancellation model
CREATE OR REPLACE MODEL ml.cancel_country
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['is_canceled'],
  data_split_method = 'NO_SPLIT'
) AS
SELECT
  is_canceled,
  hotel, lead_time, arrival_date_month,
  stays_in_weekend_nights, stays_in_week_nights,
  adults, children, babies, meal,
  market_segment, distribution_channel, customer_type,
  is_repeated_guest, previous_cancellations, previous_bookings_not_canceled,
  reserved_room_type, deposit_type, adr,
  country
FROM ml.hotel_groups
WHERE split = 'train';

SELECT *
FROM ML.EVALUATE(
  MODEL ml.cancel_country,
  (SELECT * FROM ml.hotel_groups WHERE split = 'validation')
);
