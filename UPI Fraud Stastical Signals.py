


# ============================================================
# IMPORTS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, chi2_contingency
import warnings
import logging
import os
import sys
from datetime import datetime
import traceback

warnings.filterwarnings('ignore')

# ============================================================
# SETUP: DATE-STAMPED OUTPUT FOLDERS + LOGGING
# ============================================================

# Generate a timestamp for this run (e.g., 2024_06_05_14_30_00)
RUN_TIMESTAMP = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

# Base output directory named with current date and time
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        f'UPI_Fraud_Output_{RUN_TIMESTAMP}')

IMAGES_DIR  = os.path.join(BASE_DIR, 'images')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
LOGS_DIR    = os.path.join(BASE_DIR, 'logs')

# Create all directories for this run
for folder in [IMAGES_DIR, REPORTS_DIR, LOGS_DIR]:
    os.makedirs(folder, exist_ok=True)

# ============================================================
# LOGGING CONFIGURATION
# Logs to both console and a log file inside the run folder
# ============================================================

LOG_FILE = os.path.join(LOGS_DIR, f'fraud_analysis_{RUN_TIMESTAMP}.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(LOG_FILE),    # Save logs to file
        logging.StreamHandler(sys.stdout) # Also print to console
    ]
)

logger = logging.getLogger(__name__)

# ============================================================
# GLOBAL PLOT STYLE
# ============================================================

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
sns.set_theme(style="whitegrid", palette="husl")


# ============================================================
# PHASE 0: SYNTHETIC DATA GENERATION
# ============================================================

def generate_synthetic_data(n=5000, random_state=42):
    """
    Generate realistic synthetic UPI transaction data.
    ~10% of transactions are flagged as fraudulent.
    Uses randint for hour to avoid probability sum issues.
    """
    try:
        logger.info("Phase 0 | Generating synthetic UPI transaction data...")

        np.random.seed(random_state)
        n_fraud = int(n * 0.10)
        n_legit = n - n_fraud

        # --- Legitimate transactions ---
        # Lower amounts, lower frequency, older accounts
        legit = pd.DataFrame({
            'transaction_id'  : [f'TXN{str(i).zfill(6)}' for i in range(n_legit)],
            'user_id'         : np.random.randint(1000, 3000, n_legit),
            'amount'          : np.random.lognormal(mean=6.5, sigma=1.0, size=n_legit),
            'hour'            : np.random.randint(0, 24, n_legit),
            'device_changes'  : np.random.poisson(0.3, n_legit),
            'account_age_days': np.random.randint(30, 1800, n_legit),
            'txn_frequency'   : np.random.poisson(3, n_legit),
            'location_change' : np.random.binomial(1, 0.1, n_legit),
            'is_fraud'        : 0,
        })

        # --- Fraudulent transactions ---
        # Higher amounts, higher frequency, newer accounts
        fraud = pd.DataFrame({
            'transaction_id'  : [f'TXN{str(i).zfill(6)}' for i in range(n_legit, n)],
            'user_id'         : np.random.randint(1000, 3000, n_fraud),
            'amount'          : np.random.lognormal(mean=8.5, sigma=1.5, size=n_fraud),
            'hour'            : np.random.randint(0, 24, n_fraud),
            'device_changes'  : np.random.poisson(2.5, n_fraud),
            'account_age_days': np.random.randint(1, 90, n_fraud),
            'txn_frequency'   : np.random.poisson(9, n_fraud),
            'location_change' : np.random.binomial(1, 0.6, n_fraud),
            'is_fraud'        : 1,
        })

        # Combine, shuffle, and add extra columns
        df = pd.concat([legit, fraud], ignore_index=True)\
               .sample(frac=1, random_state=42)\
               .reset_index(drop=True)

        df['amount']         = df['amount'].clip(lower=1).round(2)
        df['timestamp']      = pd.date_range('2024-01-01', periods=n, freq='5min')
        df['is_fraud_label'] = df['is_fraud'].map({0: 'Legitimate', 1: 'Fraud'})

        logger.info(f"Phase 0 | ✓ Data generated: {len(df):,} rows "
                    f"({df['is_fraud'].sum()} fraud, "
                    f"{(df['is_fraud']==0).sum()} legit)")
        return df

    except Exception as e:
        # Log full traceback — data generation is critical, so re-raise
        logger.error(f"Phase 0 | FAILED to generate data: {e}")
        logger.error(traceback.format_exc())
        raise


# ============================================================
# PHASE 1: DATA UNDERSTANDING
# ============================================================

def phase1_data_understanding(df):
    """
    Prints dataset shape, types, missing values,
    duplicates, and fraud/legit split.
    Saves a pie + bar chart of class distribution.
    """
    try:
        logger.info("Phase 1 | Starting data understanding...")

        print("\n" + "="*60)
        print("PHASE 1: DATA UNDERSTANDING")
        print("="*60)

        print(f"\nDataset Shape : {df.shape}")
        print(f"Total Transactions: {len(df):,}")
        print(f"\nColumn Types:\n{df.dtypes}")
        print(f"\nMissing Values:\n{df.isnull().sum()}")
        print(f"\nDuplicates : {df.duplicated().sum()}")

        fraud_pct = df['is_fraud'].mean() * 100
        print(f"\nFraud Transactions: {df['is_fraud'].sum():,} ({fraud_pct:.2f}%)")
        print(f"Legit Transactions: {(df['is_fraud']==0).sum():,} ({100-fraud_pct:.2f}%)")

        # Plot: pie chart + bar chart of class distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        counts = df['is_fraud_label'].value_counts()

        axes[0].pie(counts, labels=counts.index, autopct='%1.1f%%',
                    colors=['#2ecc71', '#e74c3c'], startangle=90)
        axes[0].set_title('Transaction Distribution (Fraud vs Legit)')

        axes[1].bar(counts.index, counts.values,
                    color=['#2ecc71', '#e74c3c'])
        axes[1].set_title('Transaction Count by Class')
        axes[1].set_ylabel('Count')
        for i, v in enumerate(counts.values):
            axes[1].text(i, v + 30, str(v), ha='center', fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase1_distribution.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        logger.info(f"Phase 1 | ✓ Saved: {save_path}")

    except Exception as e:
        logger.error(f"Phase 1 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# PHASE 2: DESCRIPTIVE STATISTICAL ANALYSIS
# ============================================================

def phase2_descriptive_stats(df):
    """
    Computes overall and per-class descriptive statistics.
    Calculates skewness for each numeric feature.
    Saves overlapping histograms per feature.
    """
    try:
        logger.info("Phase 2 | Starting descriptive statistical analysis...")

        print("\n" + "="*60)
        print("PHASE 2: DESCRIPTIVE STATISTICAL ANALYSIS")
        print("="*60)

        numeric_cols = ['amount', 'txn_frequency', 'device_changes', 'account_age_days']

        # Overall descriptive statistics with extended percentiles
        stats_df = df[numeric_cols].describe(
            percentiles=[.25, .50, .75, .90, .95, .99])
        print("\nOverall Descriptive Statistics:")
        print(stats_df.round(2).to_string())

        # Statistics grouped by fraud label
        print("\n--- By Fraud Label ---")
        grouped = df.groupby('is_fraud_label')[numeric_cols]\
                    .agg(['mean', 'median', 'std']).round(2)
        print(grouped.to_string())

        # Skewness — values above 1 indicate heavy right skew
        print("\nSkewness (|value| > 1 = heavily skewed):")
        for col in numeric_cols:
            sk = df[col].skew()
            print(f" {col:25s}: {sk:.3f}")

        # Plot: overlapping density histograms for each feature
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for ax, col in zip(axes.flatten(), numeric_cols):
            for label, color in [('Legitimate', '#2ecc71'), ('Fraud', '#e74c3c')]:
                subset = df[df['is_fraud_label'] == label][col]
                ax.hist(subset, bins=40, alpha=0.6,
                        color=color, label=label, density=True)
            ax.set_title(f'Distribution: {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Density')
            ax.legend()

        plt.suptitle('Phase 2: Feature Distributions by Fraud Label',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase2_distributions.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        logger.info(f"Phase 2 | ✓ Saved: {save_path}")

    except Exception as e:
        logger.error(f"Phase 2 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# PHASE 3: OUTLIER DETECTION
# ============================================================

def phase3_outlier_detection(df):
    """
    Detects outliers in transaction amount using:
    - IQR method (1.5 * IQR rule)
    - Z-Score method (|z| > 3)
    Also identifies top 10 statistically unusual users.
    """
    try:
        logger.info("Phase 3 | Starting outlier detection...")

        print("\n" + "="*60)
        print("PHASE 3: OUTLIER DETECTION")
        print("="*60)

        col = 'amount'

        # IQR Method — standard fence rule
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR     = Q3 - Q1
        lower   = Q1 - 1.5 * IQR
        upper   = Q3 + 1.5 * IQR
        iqr_outliers = df[(df[col] < lower) | (df[col] > upper)]

        print(f"\nIQR Method on '{col}':")
        print(f" Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
        print(f" Lower fence={lower:.2f}, Upper fence={upper:.2f}")
        print(f" Outliers detected: {len(iqr_outliers):,} "
              f"({len(iqr_outliers)/len(df)*100:.2f}%)")
        print(f" Of which are fraud: {iqr_outliers['is_fraud'].mean()*100:.1f}%")

        # Z-Score Method — flags values more than 3 std devs from mean
        df['amount_zscore'] = np.abs(stats.zscore(df[col]))
        zscore_outliers     = df[df['amount_zscore'] > 3]

        print(f"\nZ-Score Method (|z| > 3) on '{col}':")
        print(f" Outliers detected: {len(zscore_outliers):,}")
        print(f" Of which are fraud: {zscore_outliers['is_fraud'].mean()*100:.1f}%")

        # Plot: box plot + scatter + z-score histogram
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Box plot by fraud label
        df.boxplot(column=col, by='is_fraud_label', ax=axes[0],
                   boxprops=dict(color='navy'),
                   medianprops=dict(color='red'))
        axes[0].set_title('Box Plot: Amount by Fraud Label')
        axes[0].set_xlabel('Label')
        axes[0].set_ylabel('Amount (₹)')

        # Scatter with IQR upper fence line
        axes[1].scatter(range(len(df)), df[col],
                        c=df['is_fraud'].map({0: 'green', 1: 'red'}),
                        alpha=0.2, s=5)
        axes[1].axhline(upper, color='orange', linestyle='--',
                        label=f'IQR Upper ({upper:.0f})')
        axes[1].set_title('Transaction Amounts (IQR Outliers)')
        axes[1].set_ylabel('Amount (₹)')
        axes[1].legend()

        # Z-score distribution with threshold line
        axes[2].hist(df['amount_zscore'], bins=60,
                     color='steelblue', edgecolor='white')
        axes[2].axvline(3, color='red', linestyle='--', label='Z=3 Threshold')
        axes[2].set_title('Z-Score Distribution of Amount')
        axes[2].set_xlabel('Z-Score')
        axes[2].legend()

        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase3_outliers.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        # Top 10 suspicious users ranked by average z-score
        user_stats = df.groupby('user_id').agg(
            total_txns=('transaction_id', 'count'),
            avg_amount=('amount', 'mean'),
            fraud_txns=('is_fraud', 'sum'),
            avg_zscore=('amount_zscore', 'mean')
        ).sort_values('avg_zscore', ascending=False)

        print("\nTop 10 Statistically Unusual Users:")
        print(user_stats.head(10).to_string())

        logger.info(f"Phase 3 | ✓ Saved: {save_path}")

    except Exception as e:
        logger.error(f"Phase 3 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# PHASE 4: PATTERN ANALYSIS
# ============================================================

def phase4_pattern_analysis(df):
    """
    Visual pattern analysis across multiple features:
    - Amount vs Fraud (box plot)
    - Hour of day vs Fraud (bar chart)
    - Device changes vs Fraud
    - Account age distribution
    - Frequency vs Amount scatter
    - Correlation heatmap
    """
    try:
        logger.info("Phase 4 | Starting pattern analysis...")

        print("\n" + "="*60)
        print("PHASE 4: PATTERN ANALYSIS")
        print("="*60)

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))

        # 1. Amount vs Fraud — box plot
        df.boxplot(column='amount', by='is_fraud_label', ax=axes[0, 0])
        axes[0, 0].set_title('Transaction Amount vs Fraud')
        axes[0, 0].set_xlabel('')

        # 2. Transaction count by hour of day
        hourly = df.groupby(['hour', 'is_fraud_label'])\
                   .size().unstack(fill_value=0)
        hourly.plot(kind='bar', ax=axes[0, 1],
                    color=['#2ecc71', '#e74c3c'], width=0.8)
        axes[0, 1].set_title('Transactions by Hour of Day')
        axes[0, 1].set_xlabel('Hour')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. Average device changes by fraud label
        dev_avg = df.groupby('is_fraud_label')['device_changes'].mean()
        axes[0, 2].bar(dev_avg.index, dev_avg.values,
                       color=['#2ecc71', '#e74c3c'])
        axes[0, 2].set_title('Avg Device Changes by Fraud Label')
        axes[0, 2].set_ylabel('Avg Device Changes')

        # 4. Account age distribution — fraud vs legit overlap
        for label, color in [('Legitimate', '#2ecc71'), ('Fraud', '#e74c3c')]:
            axes[1, 0].hist(
                df[df['is_fraud_label'] == label]['account_age_days'],
                bins=40, alpha=0.6, color=color, label=label, density=True)
        axes[1, 0].set_title('Account Age Distribution')
        axes[1, 0].set_xlabel('Account Age (Days)')
        axes[1, 0].legend()

        # 5. Transaction frequency vs amount scatter (sample 1000 for speed)
        sample = df.sample(1000, random_state=42)
        axes[1, 1].scatter(sample['txn_frequency'], sample['amount'],
                           c=sample['is_fraud'].map({0: '#2ecc71', 1: '#e74c3c'}),
                           alpha=0.5, s=20)
        axes[1, 1].set_title('Transaction Frequency vs Amount')
        axes[1, 1].set_xlabel('Transaction Frequency')
        axes[1, 1].set_ylabel('Amount (₹)')

        # 6. Correlation heatmap of all numeric features
        numeric_df = df[['amount', 'hour', 'device_changes', 'account_age_days',
                          'txn_frequency', 'location_change', 'is_fraud']].corr()
        sns.heatmap(numeric_df, annot=True, fmt='.2f', cmap='coolwarm',
                    ax=axes[1, 2], linewidths=0.5)
        axes[1, 2].set_title('Feature Correlation Heatmap')

        plt.suptitle('Phase 4: Pattern Analysis', fontsize=16, y=1.01)
        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase4_patterns.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        # Print key pattern insights
        night_fraud   = df[(df['hour'].isin([0, 1, 2, 3, 4, 5])) & (df['is_fraud'] == 1)]
        new_acc_fraud = df[(df['account_age_days'] < 30) & (df['is_fraud'] == 1)]
        print(f"\nFrauds at Night (12am–5am): {len(night_fraud)} "
              f"({len(night_fraud)/df['is_fraud'].sum()*100:.1f}% of all frauds)")
        print(f"Frauds on new accounts (<30 days): {len(new_acc_fraud)}")

        logger.info(f"Phase 4 | ✓ Saved: {save_path}")

    except Exception as e:
        logger.error(f"Phase 4 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# PHASE 5: HYPOTHESIS TESTING
# ============================================================

def phase5_hypothesis_testing(df):
    """
    Statistical hypothesis tests:
    1. Welch's T-Test  : Are fraud amounts significantly higher?
    2. Chi-Square Test : Are device changes associated with fraud?
    """
    try:
        logger.info("Phase 5 | Starting hypothesis testing...")

        print("\n" + "="*60)
        print("PHASE 5: HYPOTHESIS TESTING")
        print("="*60)

        fraud_amounts = df[df['is_fraud'] == 1]['amount']
        legit_amounts = df[df['is_fraud'] == 0]['amount']

        # Test 1: Welch's T-Test (does not assume equal variance)
        t_stat, p_value = ttest_ind(fraud_amounts, legit_amounts, equal_var=False)
        print("\n--- Test 1: T-Test (Transaction Amount vs Fraud) ---")
        print(f" H₀: Transaction amount has NO relationship with fraud")
        print(f" H₁: Transaction amount IS significantly different in fraud vs legit")
        print(f" T-Statistic : {t_stat:.4f}")
        print(f" P-Value     : {p_value:.6f}")
        print(f" Conclusion  : "
              f"{'REJECT H₀ ✓ — Amounts differ significantly!' if p_value < 0.05 else 'FAIL TO REJECT H₀'}")

        # Test 2: Chi-Square Test (device changes vs fraud occurrence)
        df['high_device_changes'] = (df['device_changes'] >= 2).astype(int)
        ct = pd.crosstab(df['high_device_changes'], df['is_fraud'])
        chi2_stat, p_chi, dof, expected = chi2_contingency(ct)

        print("\n--- Test 2: Chi-Square (Device Changes vs Fraud) ---")
        print(f" H₀: Device changes are independent of fraud occurrence")
        print(f" H₁: Device changes are associated with fraud")
        print(f" Chi² Statistic: {chi2_stat:.4f}")
        print(f" P-Value       : {p_chi:.6f}")
        print(f" Conclusion    : "
              f"{'REJECT H₀ ✓ — Device changes linked to fraud!' if p_chi < 0.05 else 'FAIL TO REJECT H₀'}")

        # Plot: amount distribution + device changes contingency bar
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist([legit_amounts, fraud_amounts], bins=40,
                     label=['Legitimate', 'Fraud'],
                     color=['#2ecc71', '#e74c3c'], alpha=0.7, density=True)
        axes[0].set_title(f'Amount Distribution\nT-Test p={p_value:.4f}')
        axes[0].set_xlabel('Amount (₹)')
        axes[0].legend()

        ct.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
        axes[1].set_title(f'Device Changes vs Fraud\nChi² p={p_chi:.4f}')
        axes[1].set_xlabel('High Device Changes (≥2)')
        axes[1].tick_params(axis='x', rotation=0)
        axes[1].legend(['Legit', 'Fraud'])

        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase5_hypothesis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        logger.info(f"Phase 5 | ✓ Saved: {save_path}")

    except Exception as e:
        logger.error(f"Phase 5 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# PHASE 6: STATISTICAL FRAUD SIGNALS
# ============================================================

def phase6_fraud_signals(df):
    """
    Defines and evaluates 6 rule-based fraud signals:
    - High-value transfer
    - Rapid transaction burst
    - Multiple device changes
    - Late-night transactions
    - New account + large payment
    - Suspicious location change
    Returns a DataFrame of signals ranked by fraud rate.
    """
    try:
        logger.info("Phase 6 | Starting fraud signal analysis...")

        print("\n" + "="*60)
        print("PHASE 6: STATISTICAL FRAUD SIGNALS")
        print("="*60)

        signals = {}

        # Signal 1: Transactions above the 95th percentile amount
        threshold_95 = df['amount'].quantile(0.95)
        high_val     = df[df['amount'] > threshold_95]
        signals['High-Value Transfer'] = {
            'count'     : len(high_val),
            'fraud_rate': high_val['is_fraud'].mean() * 100,
            'threshold' : f'Amount > ₹{threshold_95:.0f}',
            'severity'  : 'HIGH'
        }

        # Signal 2: Users with unusually high transaction frequency
        freq_95 = df['txn_frequency'].quantile(0.95)
        burst   = df[df['txn_frequency'] > freq_95]
        signals['Rapid Transaction Burst'] = {
            'count'     : len(burst),
            'fraud_rate': burst['is_fraud'].mean() * 100,
            'threshold' : f'Frequency > {freq_95:.0f}',
            'severity'  : 'HIGH'
        }

        # Signal 3: Users who changed devices 3 or more times
        multi_dev = df[df['device_changes'] >= 3]
        signals['Multiple Device Changes'] = {
            'count'     : len(multi_dev),
            'fraud_rate': multi_dev['is_fraud'].mean() * 100,
            'threshold' : 'Device changes ≥ 3',
            'severity'  : 'HIGH'
        }

        # Signal 4: Transactions between midnight and 4am
        late_night = df[df['hour'].between(0, 4)]
        signals['Late-Night Transactions'] = {
            'count'     : len(late_night),
            'fraud_rate': late_night['is_fraud'].mean() * 100,
            'threshold' : 'Hour between 0–4',
            'severity'  : 'MEDIUM'
        }

        # Signal 5: New account (< 30 days) making above-median payment
        new_large = df[(df['account_age_days'] < 30) &
                       (df['amount'] > df['amount'].median())]
        signals['New Account Large Payment'] = {
            'count'     : len(new_large),
            'fraud_rate': new_large['is_fraud'].mean() * 100,
            'threshold' : 'Age < 30 days & Amount > median',
            'severity'  : 'MEDIUM'
        }

        # Signal 6: Transaction flagged with a location change
        loc_chg = df[df['location_change'] == 1]
        signals['Suspicious Location Change'] = {
            'count'     : len(loc_chg),
            'fraud_rate': loc_chg['is_fraud'].mean() * 100,
            'threshold' : 'Location change = True',
            'severity'  : 'MEDIUM'
        }

        # Print signal summary table sorted by fraud rate
        print(f"\n{'Signal':<30} {'Count':>8} {'Fraud Rate':>12} "
              f"{'Severity':<10} Threshold")
        print("-"*85)
        signal_df = pd.DataFrame(signals).T\
                      .sort_values('fraud_rate', ascending=False)

        for name, row in signal_df.iterrows():
            print(f"{name:<30} {int(row['count']):>8,} "
                  f"{row['fraud_rate']:>10.1f}%  "
                  f"{row['severity']:<10} {row['threshold']}")

        # Horizontal bar chart ranked by fraud rate
        plt.figure(figsize=(12, 6))
        colors = ['#e74c3c' if s == 'HIGH' else '#f39c12'
                  for s in signal_df['severity']]
        bars = plt.barh(signal_df.index,
                        signal_df['fraud_rate'].astype(float), color=colors)
        plt.xlabel('Fraud Rate (%)')
        plt.title('Fraud Signal Severity Ranking', fontsize=14)
        for bar, val in zip(bars, signal_df['fraud_rate'].astype(float)):
            plt.text(bar.get_width() + 0.3,
                     bar.get_y() + bar.get_height() / 2,
                     f'{val:.1f}%', va='center', fontsize=10)
        plt.tight_layout()
        save_path = os.path.join(IMAGES_DIR, 'phase6_fraud_signals.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        logger.info(f"Phase 6 | ✓ Saved: {save_path}")
        return signal_df

    except Exception as e:
        logger.error(f"Phase 6 | FAILED: {e}")
        logger.error(traceback.format_exc())
        return pd.DataFrame()  # Return empty df so main block doesn't crash


# ============================================================
# PHASE 7: BUSINESS INSIGHTS
# ============================================================

def phase7_business_insights(df, signal_df):
    """
    Generates a human-readable business insights report
    based on all statistical findings.
    Saves the report as a .txt file in the reports folder.
    """
    try:
        logger.info("Phase 7 | Generating business insights report...")

        print("\n" + "="*60)
        print("PHASE 7: BUSINESS INSIGHTS & RECOMMENDATIONS")
        print("="*60)

        # Format insights using computed thresholds from data
        insights = """
1. STRONGEST FRAUD INDICATORS
   ─────────────────────────────────────────────────
   • Multiple device changes (≥3): Highest fraud correlation
   • Rapid transaction bursts: Unusually high frequency per session
   • High-value transfers (>95th percentile): Above ₹{:.0f}
   • New accounts (<30 days) making large payments

2. ARE HIGH-VALUE TRANSACTIONS ALWAYS RISKY?
   ─────────────────────────────────────────────────
   • NO. High-value alone is not sufficient.
   • But: HIGH-VALUE + NEW ACCOUNT + LATE NIGHT = Very High Risk
   • Fraud rate for high-value transactions: {:.1f}%

3. SUSPICIOUS USER BEHAVIORS
   ─────────────────────────────────────────────────
   • Switching devices frequently (possibly compromised accounts)
   • Making multiple rapid transactions within a short period
   • Transacting between midnight and 4 AM
   • Sudden location changes combined with high amounts

4. SEGMENTS REQUIRING MONITORING
   ─────────────────────────────────────────────────
   HIGH RISK:
     → Account age < 30 days + transaction > median amount
     → Users with 3+ device changes in last 30 days
     → Users with transaction frequency in top 5%
   MEDIUM RISK:
     → Night transactions (12am–4am)
     → Sudden location changes

5. RECOMMENDATIONS FOR FRAUD TEAMS
   ─────────────────────────────────────────────────
   ✓ RULE 1: Auto-flag transactions > ₹{:.0f} from accounts < 30 days old
   ✓ RULE 2: Trigger OTP step-up auth for 3+ device changes in 24h
   ✓ RULE 3: Rate-limit transactions for users exceeding frequency threshold
   ✓ RULE 4: Enhanced monitoring for night-time (12am–4am) transactions
   ✓ RULE 5: Geo-velocity checks — flag if location change > 500km in <1h
   ✓ RULE 6: Apply ML risk scoring combining ALL signals into a fraud score
   ✓ RULE 7: Quarterly model retraining as fraud patterns evolve
""".format(
            df['amount'].quantile(0.95),
            df[df['amount'] > df['amount'].quantile(0.95)]['is_fraud'].mean() * 100,
            df['amount'].quantile(0.95),
        )

        print(insights)

        # Save insights report with generation timestamp
        report_path = os.path.join(REPORTS_DIR, 'fraud_insights_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("UPI Fraud Analysis Report\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n")
            f.write(insights)

        logger.info(f"Phase 7 | ✓ Report saved: {report_path}")

    except Exception as e:
        logger.error(f"Phase 7 | FAILED: {e}")
        logger.error(traceback.format_exc())


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        logger.info("="*60)
        logger.info(f"UPI Fraud Analysis Started | Run ID: {RUN_TIMESTAMP}")
        logger.info(f"Output folder: {BASE_DIR}")
        logger.info("="*60)

        # Step 1: Generate synthetic transaction data
        df = generate_synthetic_data(n=5000)

        # Step 2: Run all analysis phases in sequence
        phase1_data_understanding(df)
        phase2_descriptive_stats(df)
        phase3_outlier_detection(df)
        phase4_pattern_analysis(df)
        phase5_hypothesis_testing(df)
        signal_df = phase6_fraud_signals(df)
        phase7_business_insights(df, signal_df)

        logger.info("="*60)
        logger.info("✓ ALL PHASES COMPLETE")
        logger.info(f"✓ Images  → {IMAGES_DIR}")
        logger.info(f"✓ Reports → {REPORTS_DIR}")
        logger.info(f"✓ Logs    → {LOGS_DIR}")
        logger.info("="*60)

        # Auto-open all output files with default Windows applications
        output_files = [
            os.path.join(REPORTS_DIR, 'fraud_insights_report.txt'),
            os.path.join(IMAGES_DIR,  'phase1_distribution.png'),
            os.path.join(IMAGES_DIR,  'phase2_distributions.png'),
            os.path.join(IMAGES_DIR,  'phase3_outliers.png'),
            os.path.join(IMAGES_DIR,  'phase4_patterns.png'),
            os.path.join(IMAGES_DIR,  'phase5_hypothesis.png'),
            os.path.join(IMAGES_DIR,  'phase6_fraud_signals.png'),
        ]

        for file in output_files:
            if os.path.exists(file):
                os.startfile(file)   # Opens with default Windows app
                logger.info(f"Opened: {file}")
            else:
                logger.warning(f"File not found, skipping: {file}")

    except Exception as e:
        # Critical failure — log full traceback and exit with error code
        logger.critical(f"CRITICAL ERROR in main execution: {e}")
        logger.critical(traceback.format_exc())
        sys.exit(1)