# TASK_03_UPI_Fraud_Statistical_Signals

## 1. Problem Statement
Digital payment fraud reports increased 31%. This project performs a
statistical investigation to discover early fraud signals in UPI transaction data.

## 2. Dataset Description
| Field              | Description                                    |
|--------------------|------------------------------------------------|
| transaction_id     | Unique transaction identifier                  |
| user_id            | User identifier                                |
| amount             | Transaction amount in Rs                       |
| hour               | Hour of day (0–23)                             |
| device_changes     | Number of device changes                       |
| account_age_days   | Account age in days                            |
| txn_frequency      | Transaction count in session                   |
| location_change    | Flag – location changed (0/1)                  |
| merchant_category  | Merchant category                              |
| is_fraud           | Target label (0 = Legit, 1 = Fraud)            |

## 3. Statistical Methods
- Descriptive statistics (mean, median, std, IQR, percentiles)
- IQR outlier detection
- Z-score outlier detection
- Welch T-Test, Chi-Square Test, One-way ANOVA

## 4. Fraud Signal Findings
| Signal                   | Fraud Rate | Severity |
|--------------------------|-----------|----------|
| New Account + Large Pmt  | ~100%     | CRITICAL |
| Rapid Transaction Burst  | ~99%      | HIGH     |
| Multiple Device Changes  | ~95%      | HIGH     |
| High-Value Transfer      | ~82%      | HIGH     |
| Late-Night Transactions  | ~41%      | MEDIUM   |
| Location Change          | ~42%      | MEDIUM   |

## 5. Visual Analysis
See `images/` folder for all 8 charts produced.

## 6. Business Recommendations
1. Composite risk score combining all signals
2. Step-up auth at device_changes ≥ 3
3. New-account transaction limits (Rs 5,000 cap for 30 days)
4. Geo-velocity check (>500 km in <60 min)
5. Rate limiting for top-5% frequency users
6. Night-time strict mode (00–04h)
7. Merchant-risk multipliers for Travel & Entertainment
8. Quarterly model retraining

## 7. Future Scope
- Real-time ML scoring (XGBoost / LightGBM / Neural Networks)
- Graph analytics for mule-network detection
- Behavioural biometrics integration
- Federated learning across payment partners
