import pandas as pd
import numpy as np
from scipy import stats
# SECTION 1: LOAD DATA
df = pd.read_excel('Dataset for Data Analytics.xlsx')
df['Date'] = pd.to_datetime(df['Date'])
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")

# SECTION 2: DESCRIPTIVE STATISTICS
print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df[['Quantity', 'UnitPrice', 'TotalPrice', 'ItemsInCart']].describe().round(2))
mean_price = df['TotalPrice'].mean()
median_price = df['TotalPrice'].median()
print(f"\nTotalPrice Mean:   {mean_price:.2f}")
print(f"TotalPrice Median: {median_price:.2f}")
if mean_price > median_price * 1.05:
    print(">> Data is RIGHT-SKEWED. Median is a better measure than Mean.")
else:
    print(">> Data is approximately symmetrical.")

# SECTION 3: CATEGORICAL ANALYSIS
print("\n" + "=" * 60)
print("CATEGORICAL ANALYSIS")
print("=" * 60)
print("\n-- Product Order Frequency --")
print(df['Product'].value_counts())
print("\n-- Revenue by Product --")
revenue_by_product = df.groupby('Product')['TotalPrice'].sum().sort_values(ascending=False).round(2)
print(revenue_by_product)
print("\n-- Order Status Distribution --")
print(df['OrderStatus'].value_counts())
print(df['OrderStatus'].value_counts(normalize=True).mul(100).round(1).astype(str) + '%')
print("\n-- Payment Method Distribution --")
print(df['PaymentMethod'].value_counts())
print("\n-- Referral Source Distribution --")
print(df['ReferralSource'].value_counts())

# SECTION 4: TREND ANALYSIS (TIME-BASED)
print("\n" + "=" * 60)
print("MONTHLY TRENDS")
print("=" * 60)
df['Month'] = df['Date'].dt.to_period('M')
print("\n-- Monthly Order Count --")
print(df.groupby('Month').size())
print("\n-- Monthly Revenue --")
print(df.groupby('Month')['TotalPrice'].sum().round(2))

# SECTION 5: OUTLIER DETECTION
print("\n" + "=" * 60)
print("OUTLIER DETECTION")
print("=" * 60)

# IQR Method
Q1 = df['TotalPrice'].quantile(0.25)
Q3 = df['TotalPrice'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
iqr_outliers = df[(df['TotalPrice'] < lower) | (df['TotalPrice'] > upper)]
print(f"\n-- IQR Method --")
print(f"Lower Bound: {lower:.2f} | Upper Bound: {upper:.2f}")
print(f"Outliers Found: {len(iqr_outliers)}")
if len(iqr_outliers) > 0:
    print(iqr_outliers[['OrderID', 'Product', 'TotalPrice']])

# Z-Score Method
df['ZScore'] = np.abs(stats.zscore(df['TotalPrice']))
zscore_outliers = df[df['ZScore'] > 3]
print(f"\n-- Z-Score Method (threshold = 3) --")
print(f"Outliers Found: {len(zscore_outliers)}")
if len(zscore_outliers) > 0:
    print(zscore_outliers[['OrderID', 'Product', 'TotalPrice', 'ZScore']])

# SECTION 6: CORRELATION ANALYSIS
print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)
corr = df[['Quantity', 'UnitPrice', 'TotalPrice', 'ItemsInCart']].corr().round(2)
print(corr)
print("\nNote: Correlation is a CLUE, not a verdict. Check for hidden variables.")

# SECTION 7: EXECUTIVE SUMMARY
print("\n" + "=" * 60)
print("EXECUTIVE SUMMARY")
print("=" * 60)
print("PROBLEM STATEMENT:")
print("  Identify revenue drivers, customer trends, and anomalies")
print("  in the DecodeLabs e-commerce order dataset.")
print("\nMETHODOLOGY:")
print("  Descriptive stats, frequency analysis, time trends,")
print("  IQR + Z-Score outlier detection, correlation analysis.")
print("\nKEY FINDINGS:")
print(f"  1. Top Revenue Product : {revenue_by_product.idxmax()} ({revenue_by_product.max():,.2f})")
print(f"  2. Most Orders via     : {df['ReferralSource'].value_counts().idxmax()}")
print(f"  3. Top Payment Method  : {df['PaymentMethod'].value_counts().idxmax()}")
print(f"  4. IQR Outliers Found  : {len(iqr_outliers)}")
print(f"  5. Price Distribution  : {'Right-Skewed (use Median)' if mean_price > median_price * 1.05 else 'Symmetrical'}")
print("\nRECOMMENDATIONS:")
print("  - Double down on the top referral channel for acquisition")
print("  - Investigate outlier orders for VIP customer opportunities")
print("  - Review high return/cancellation products for quality issues")