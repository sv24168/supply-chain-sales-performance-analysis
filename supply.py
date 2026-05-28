import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for consistent data generation
np.random.seed(42)

# ==========================================
# STEP 1: GENERATE SALES & INVENTORY DATA
# ==========================================
print("--- Step 1: Simulating Supply Chain & Sales Data ---")
n_skus = 500

# Create Product Baseline
skus = [f'SKU-{i:04d}' for i in range(1, n_skus + 1)]
categories = ['Electronics', 'Apparel', 'Home & Kitchen', 'Beauty', 'Automotive']
sku_categories = np.random.choice(categories, n_skus)
unit_costs = np.random.uniform(5.00, 150.00, n_skus).round(2)
unit_prices = (unit_costs * np.random.uniform(1.3, 2.5, n_skus)).round(2)

# Product Master DataFrame
product_master = pd.DataFrame({
    'SKU': skus,
    'Category': sku_categories,
    'UnitCost': unit_costs,
    'UnitPrice': unit_prices
})

# Simulate 90 Days of Sales Transactions
n_sales_records = 15000
sales_data = pd.DataFrame({
    'Date': pd.date_range(start='2026-01-01', periods=90, freq='D').repeat(n_sales_records // 90 + 1)[:n_sales_records],
    'SKU': np.random.choice(skus, n_sales_records),
    'UnitsSold': np.random.negative_binomial(n=5, p=0.4, size=n_sales_records) + 1 # Generates realistic skewed sales
})

# Simulate Current Snapshot Inventory Levels
inventory_data = pd.DataFrame({
    'SKU': skus,
    'CurrentStockLevel': np.random.randint(0, 800, n_skus),
    'LeadTimeDays': np.random.choice([3, 5, 7, 14, 30], n_skus, p=[0.2, 0.3, 0.2, 0.2, 0.1])
})

print(f"Generated {product_master.shape[0]} unique SKUs across {len(categories)} categories.")
print(f"Generated {sales_data.shape[0]} historical sales records.")


# ==========================================
# STEP 2: AGGREGATE & ALIGN DATA
# ==========================================
print("\n--- Step 2: Merging and Aligning Data Streams ---")

# Calculate historical sales metrics per SKU over the 90-day period
sku_sales_perf = sales_data.groupby('SKU').agg(
    TotalUnitsSold=('UnitsSold', 'sum'),
    DaysActive=('Date', 'nunique')
).reset_index()

# Calculate Daily Sales Velocity (units sold per day)
sku_sales_perf['DailySalesVelocity'] = (sku_sales_perf['TotalUnitsSold'] / sku_sales_perf['DaysActive']).round(2)

# Merge back into a master analysis pipeline DataFrame
pipeline_df = product_master.merge(sku_sales_perf, on='SKU', how='left')
pipeline_df = pipeline_df.merge(inventory_data, on='SKU', how='left')

# Fill missing sales values for dead stock (SKUs with 0 sales)
pipeline_df['TotalUnitsSold'] = pipeline_df['TotalUnitsSold'].fillna(0)
pipeline_df['DailySalesVelocity'] = pipeline_df['DailySalesVelocity'].fillna(0)
pipeline_df['DaysActive'] = pipeline_df['DaysActive'].fillna(0)


# ==========================================
# STEP 3: SUPPLY CHAIN METRIC CALCULATIONS
# ==========================================
print("--- Step 3: Engineering Supply Chain KPIs ---")

# 1. Revenue & Gross Profit Generation
pipeline_df['TotalRevenue'] = pipeline_df['TotalUnitsSold'] * pipeline_df['UnitPrice']
pipeline_df['TotalCostOfGoodsSold'] = pipeline_df['TotalUnitsSold'] * pipeline_df['UnitCost']
pipeline_df['GrossProfit'] = pipeline_df['TotalRevenue'] - pipeline_df['TotalCostOfGoodsSold']

# 2. Inventory Valuation
pipeline_df['InventoryValueCost'] = pipeline_df['CurrentStockLevel'] * pipeline_df['UnitCost']

# 3. Weeks of Supply (WoS)
# Formula: Current Stock Level / Weekly Sales Velocity. Safe handle division by zero.
pipeline_df['WeeklySalesVelocity'] = pipeline_df['DailySalesVelocity'] * 7
pipeline_df['WeeksOfSupply'] = np.where(
    pipeline_df['WeeklySalesVelocity'] > 0,
    (pipeline_df['CurrentStockLevel'] / pipeline_df['WeeklySalesVelocity']).round(2),
    999.0 # Placeholder indicating virtually infinite supply / no demand
)

# 4. Reorder Point (ROP)
# Formula: (Daily Sales Velocity * Lead Time Days) + Safety Stock (Assuming 20% safety buffer)
pipeline_df['SafetyStock'] = (pipeline_df['DailySalesVelocity'] * pipeline_df['LeadTimeDays'] * 0.20).round(0)
pipeline_df['ReorderPoint'] = (pipeline_df['DailySalesVelocity'] * pipeline_df['LeadTimeDays'] + pipeline_df['SafetyStock']).round(0)


# ==========================================
# STEP 4: HEALTH CATEGORIZATION & DIAGNOSTICS
# ==========================================
print("--- Step 4: Segmenting Inventory Health Status ---")

def categorize_stock_health(row):
    if row['CurrentStockLevel'] == 0 and row['DailySalesVelocity'] > 0:
        return 'Stockout Crisis'
    elif row['CurrentStockLevel'] <= row['ReorderPoint'] and row['DailySalesVelocity'] > 0:
        return 'Understock / Reorder Triggered'
    elif row['WeeksOfSupply'] > 16: # More than 4 months of inventory on hand
        return 'Overstock Warning'
    else:
        return 'Healthy / Optimized'

pipeline_df['InventoryStatus'] = pipeline_df.apply(categorize_stock_health, axis=1)

print("\nInventory Status Distribution across Catalog:")
print(pipeline_df['InventoryStatus'].value_counts())


# ==========================================
# STEP 5: DEEP DIVE BUSINESS REPORTING
# ==========================================
print("\n--- Step 5: Generating Executive Summary & Action Item Report ---")

# Financials tied up in inefficiencies
dead_stock_value = pipeline_df[pipeline_df['InventoryStatus'] == 'Overstock Warning']['InventoryValueCost'].sum()
revenue_at_risk = pipeline_df[pipeline_df['InventoryStatus'] == 'Stockout Crisis']['DailySalesVelocity'].sum() * pipeline_df['UnitPrice'].mean() * 7

print(f"\n======== COLD FINANCIAL REALITIES ========")
print(f"Capital tied up in Overstock items: ${dead_stock_value:,.2f}")
print(f"Estimated Weekly Revenue Loss from Stockouts: ${revenue_at_risk:,.2f}")
print(f"==========================================")

# Generate an operational action checklist for Procurement Teams
print("\n URGENT ACTION ITEMS FOR PROCUREMENT TEAM:")
procurement_action_list = pipeline_df[pipeline_df['InventoryStatus'] == 'Understock / Reorder Triggered'].sort_values(
    by='DailySalesVelocity', ascending=False
).head(5)

print(procurement_action_list[['SKU', 'Category', 'CurrentStockLevel', 'ReorderPoint', 'LeadTimeDays', 'DailySalesVelocity']])


# ==========================================
# STEP 6: PERFORMANCE VISUALIZATION
# ==========================================
# Setting up visual aesthetics
sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 5))

# Plot 1: Revenue vs Stock Valuation Matrix
plt.subplot(1, 2, 1)
sns.scatterplot(
    data=pipeline_df[pipeline_df['WeeksOfSupply'] < 100], # Filter extreme outliers for scaling
    x='InventoryValueCost', 
    y='TotalRevenue', 
    hue='InventoryStatus',
    palette='Set2',
    alpha=0.8
)
plt.title('Inventory Value Matrix vs Revenue Generated')
plt.xlabel('Capital Bound in On-Hand Stock ($)')
plt.ylabel('90-Day Realized Revenue ($)')

# Plot 2: Financial Capital Concentration by Category
plt.subplot(1, 2, 2)
category_breakdown = pipeline_df.groupby('Category')['InventoryValueCost'].sum().reset_index()
sns.barplot(
    data=category_breakdown.sort_values(by='InventoryValueCost', ascending=False),
    x='InventoryValueCost',
    y='Category',
    palette='viridis'
)
plt.title('Where Is Capital Bound? (Inventory Value by Category)')
plt.xlabel('Total On-Hand Value ($)')
plt.ylabel('')

plt.tight_layout()
plt.show()