<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="Hotel Bookings BigQuery ML Pipeline" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Google_BigQuery_ML-4285F4?style=for-the-badge&logo=googlebigquery&logoColor=white" alt="BigQuery ML" />
  <img src="https://img.shields.io/badge/SQL-0EA5E9?style=for-the-badge&logo=postgresql&logoColor=white" alt="SQL" />
  <img src="https://img.shields.io/badge/Classification-A855F7?style=for-the-badge" alt="Classification" />
  <img src="https://img.shields.io/badge/Regression-10B981?style=for-the-badge" alt="Regression" />
  <img src="https://img.shields.io/badge/K--Means_Clustering-F59E0B?style=for-the-badge" alt="K-Means Clustering" />
</p>

---

## 📌 Project Overview

An end-to-end **Machine Learning & Data Analytics** case study built entirely in **Google BigQuery ML** on **119,390 real hotel bookings** (2015–2017) across a **City Hotel** (79,330 bookings) and a **Resort Hotel** (40,060 bookings), completed as part of the **ASAC Data Science & Analytics Programme (2026/2027)**.

Rather than chasing vanity accuracy, this project focuses on **production-grade ML discipline**:
- Uncovering **data anomalies & hidden data leakage** before training
- Aligning classification thresholds directly to **business cost in euros** (€200 overbooking penalty vs. €100 empty room loss)
- Benchmarking every model against **simple business baselines**
- Diagnosing model failure modes and fixing them via **feature engineering** (`hotel_month`)
- Auditing models with **Explainable AI (`ML.EXPLAIN_PREDICT`)** and **Fairness / Ethical AI** evaluation

---

## 🔍 Key EDA Findings

| Analysis Area | Key Metric / Finding |
| :--- | :--- |
| **Overall Cancellation Rate** | **37.0%** (44,224 of 119,390 bookings) — **41.7%** City Hotel vs. **27.8%** Resort Hotel |
| **Lead Time Pattern** | Cancellation rate rises monotonically from **9.6%** (0–7 days) to **67.7%** (>1 year in advance) |
| **Deposit Anomaly (B1)** | **99.4%** of `Non Refund` bookings (14,587) cancelled — root-cause query proved **95%** came from domestic (`PRT`, ~96–99%) **Groups** (9,172) & **Offline TA/TO** (5,006) bulk reservations booked 189–232 days ahead |
| **Price Data Quality** | Filtered out `adr <= 0` (1 negative at `-€6.38`, 1,959 at `€0`), `adr > 1000` (1 outlier at `€5,400`), `0 adults` (403 rows), and `0 nights` (715 rows) |
| **Peak Seasonality** | Resort Hotel peaks sharply in **August** (~€186.9–€190.7/night vs. €49.3 in January) |

---

## 🚨 Data Leakage Audit (Why 100% Accuracy Was Useless)

A consultant's baseline model (`ml.cancel_everything`) achieved **100.0% validation accuracy**, making it look "perfect" on paper — yet completely unusable in production. SQL auditing exposed **three post-booking leaks**:

| Leaked Feature | Evidence from Data | Why It Leaks |
| :--- | :--- | :--- |
| `reservation_status` | Maps 1:1 to `is_canceled` (`Canceled`/`No-Show` = 1, `Check-Out` = 0) | Only recorded *after* the guest cancels or checks out |
| `required_car_parking_spaces` | **0.0%** of all 7,416 bookings with parking cancelled | Recorded at check-in when the guest arrives with a car |
| `assigned_room_type` | Guests assigned a different room cancelled only **5.4%** vs. **41.6%** | Room upgrades/reassignments happen at check-in |

---

## 🤖 Machine Learning Models & Results

All supervised models use a deterministic **60% Train (71,634) / 20% Validation (23,878) / 20% Held-Out Test (23,878)** split via `ROW_NUMBER()` and `MOD(..., 5)` on `booking_id`.

### 1. Cancellation Prediction (`LOGISTIC_REG` — `ml.cancel_honest`)
Trained strictly on features known on the **day of booking**.

| Metric / Benchmark | Validation (t = 0.5) | Held-Out Test (t = 0.7) |
| :--- | :---: | :---: |
| **Accuracy** | 75.84% *(vs. 63.0% naive)* | **74.82%** |
| **Precision** | 91.63% | **99.48%** |
| **Recall** | 38.19% | **32.20%** |
| **ROC AUC** | 0.793 | **0.787** |

- **Cost-Based Threshold Optimization:** Evaluating thresholds `0.3` to `0.9` with asymmetric business costs (**€200** per overbooked guest vs. **€100** per empty room) showed that **highest accuracy (`t = 0.5`, €607,600) is NOT lowest cost**. The optimal threshold is **`t = 0.7` (€597,600)**, reducing overbooked guests from 308 down to just **16**.
- **Segment Caveat:** On `No Deposit` bookings alone, the model achieves **72.6%** vs. **71.7%** for the naive "nobody cancels" guess — proving most high-confidence flags (`p >= 0.9`: 1,741 of 1,748) come from `Non Refund` bookings.

---

### 2. Room Price Prediction (`LINEAR_REG` — `ml.price_clean` & `ml.price_hotel_month`)

| Model / Benchmark | Validation MAE (€) | R² Score |
| :--- | :---: | :---: |
| Global Average Price Guess | €35.66 | — |
| Hotel + Month Average Guess | €26.51 | — |
| **Baseline Linear Model (`ml.price_clean`)** | **€22.29** *(€4.22 better than Hotel+Month)* | **0.5755** |

- **Feature Engineering Breakthrough (Bonus B5):** Error analysis revealed `ml.price_clean` severely under-predicted Resort Hotel August rates (**€141.43** predicted vs. **€190.71** actual) because it shared one monthly slope across both hotels. Adding a `CONCAT(hotel, ' ', arrival_date_month) AS hotel_month` interaction term cut the Resort August error from **€49.28** down to just **€2.40** (**€188.31** predicted vs. **€190.71** actual) and January to **€48.12** vs. **€49.29**!

---

### 3. Guest Segmentation (`KMEANS++` — `ml.guests_k4`)

| Segment | Bookings | Marketing Persona | Recommended Action |
| :---: | :---: | :--- | :--- |
| **1** | 44,609 | **Budget Short-Stay Guests** | Offer discounts for direct bookings and short stays |
| **4** | 13,140 | **Summer Holidaymakers** | Launch early-booking summer packages |
| **2** | 9,988 | **Long-Stay Planners** | Offer multi-night discounts and promote add-on services |
| **3** | 5,682 | **Family Holiday Guests** | Promote family packages and children's activities |

- **Cluster Selection (Bonus B6):** Evaluated `k = 3` (DBI `1.8227`), `k = 4` (DBI `1.7024`), and `k = 5` (DBI `1.4611`). While `k = 5` has the lowest Davies–Bouldin index, **`k = 4`** gives marketing four clean, non-overlapping personas.

---

## 🧪 Bonus Deep-Dives Included (`B1`–`B7`)

- **B1 (Anomaly Root Cause):** Proved 95% of `Non Refund` bookings come from domestic Portuguese group/tour-operator blocks.
- **B2 (Explainable AI):** Ran `ML.EXPLAIN_PREDICT` on high-risk `No Deposit` booking `#15153` (`p = 0.995`), confirming `previous_cancellations`, `customer_type`, and `lead_time` as top drivers.
- **B3 (Outlier Impact):** Proved training `LINEAR_REG` on unfiltered `adr` produces **negative predicted room prices** (`-€13` to `-€25`).
- **B4 (Subtle Leakage Proof):** Proved adding `assigned_room_type` & `required_car_parking_spaces` artificially boosts recall (`0.38` → `0.47`) and ROC AUC (`0.793` → `0.817`) via check-in leakage.
- **B5 (Feature Engineering):** Engineered `hotel_month` interaction to fix Resort Hotel summer seasonality.
- **B6 (K-Means Selection):** Compared `k = 3, 4, 5` via Davies–Bouldin Index & Mean Squared Distance.
- **B7 (Ethical AI / Fairness):** Tested adding `country` (boosted accuracy to `77.72%`, recall to `53.76%`), and recommended **against** using nationality in production to avoid demographic bias and discriminatory overbooking policies.

---

## 📂 Repository Structure

```text
hotel-bookings-bigquery-ml/
├── assets/
│   └── banner.svg                 # Custom animated SVG header
├── docs/
│   └── executive_memo.md          # 1-page non-technical memo to the Revenue Manager
├── sql/
│   └── hotel_bookings_ml.sql      # Complete, cleanly documented BigQuery ML script (EDA, Models, B1–B7)
└── README.md                      # Project documentation & findings
```

---

## ▶️ How to Run in Google BigQuery

1. Upload the Hotel Booking Demand dataset into a BigQuery dataset named `ml` as table `ml.hotel_bookings` (with a `booking_id` column).
2. Open [`sql/hotel_bookings_ml.sql`](./sql/hotel_bookings_ml.sql) in the **BigQuery SQL Workspace**.
3. Run **Section 0** first to create the deterministic `ml.hotel_groups` split view, then execute each model & evaluation block sequentially.

---

## 👤 Author

**Eyas Khaled Mohammad Nofal** — Software Engineer | Python & AI Engineering | Flutter Mobile  
[![GitHub](https://img.shields.io/badge/GitHub-eyas--nofal-181717?style=flat-square&logo=github)](https://github.com/eyas-nofal)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-eyasnofal-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/eyasnofal)
