import pandas as pd

# Load dataset to see realistic prices
df = pd.read_csv('dataset/mobile_price_india_realistic.csv')

print('Sample data from realistic dataset:')
print(df[['company', 'model', 'launch_price_inr', 'old', 'category', 'price']].head(10))

print('\nPrice statistics by category:')
for category in df['category'].unique():
    cat_data = df[df['category'] == category]
    launch_avg = cat_data['launch_price_inr'].mean()
    price_avg = cat_data['price'].mean()
    print(f'{category.title()}: Launch ₹{launch_avg:,.0f}, Resale ₹{price_avg:,.0f} (n={len(cat_data)})')

print('\nPrice ranges:')
print(f'Overall: ₹{df["price"].min():,} - ₹{df["price"].max():,}')
print(f'Launch: ₹{df["launch_price_inr"].min():,} - ₹{df["launch_price_inr"].max():,}')

print('\nDepreciation analysis:')
print('Average depreciation by age:')
for age in sorted(df['old'].unique()):
    age_data = df[df['old'] == age]
    avg_depr = ((age_data['launch_price_inr'] - age_data['price']) / age_data['launch_price_inr'] * 100).mean()
    print(f'{age} years: {avg_depr:.1f}% depreciation')