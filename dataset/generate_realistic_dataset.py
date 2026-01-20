import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define Indian mobile brands with market positioning and brand multipliers - Updated with real market data
brands = {
    'Samsung': {'multiplier': 1.05, 'premium_ratio': 0.3, 'mid_ratio': 0.3, 'budget_ratio': 0.1, 'flagship_ratio': 0.3},
    'Xiaomi': {'multiplier': 0.95, 'premium_ratio': 0.2, 'mid_ratio': 0.4, 'budget_ratio': 0.3, 'flagship_ratio': 0.1},
    'Realme': {'multiplier': 0.95, 'premium_ratio': 0.15, 'mid_ratio': 0.5, 'budget_ratio': 0.3, 'flagship_ratio': 0.05},
    'Vivo': {'multiplier': 0.95, 'premium_ratio': 0.2, 'mid_ratio': 0.4, 'budget_ratio': 0.3, 'flagship_ratio': 0.1},
    'Oppo': {'multiplier': 0.95, 'premium_ratio': 0.2, 'mid_ratio': 0.4, 'budget_ratio': 0.3, 'flagship_ratio': 0.1},
    'Apple': {'multiplier': 1.15, 'premium_ratio': 0.1, 'mid_ratio': 0.1, 'budget_ratio': 0.0, 'flagship_ratio': 0.8},
    'OnePlus': {'multiplier': 1.02, 'premium_ratio': 0.4, 'mid_ratio': 0.4, 'budget_ratio': 0.1, 'flagship_ratio': 0.1},
    'Motorola': {'multiplier': 0.98, 'premium_ratio': 0.3, 'mid_ratio': 0.4, 'budget_ratio': 0.2, 'flagship_ratio': 0.1},
    'Lava': {'multiplier': 0.85, 'premium_ratio': 0.0, 'mid_ratio': 0.2, 'budget_ratio': 0.8, 'flagship_ratio': 0.0},
    'Micromax': {'multiplier': 0.85, 'premium_ratio': 0.0, 'mid_ratio': 0.1, 'budget_ratio': 0.9, 'flagship_ratio': 0.0}
}

# Price ranges by category (launch prices) - Updated with real market data
price_ranges = {
    'budget': {'min': 8000, 'max': 18000},      # Lava, Micromax, entry-level
    'mid': {'min': 20000, 'max': 45000},        # Redmi Note, Realme mid-range, OnePlus 11R
    'premium': {'min': 35000, 'max': 80000},    # Samsung A54, OnePlus 11, Vivo V29 Pro, Oppo Find X7
    'flagship': {'min': 60000, 'max': 170000}   # Samsung S series, Apple iPhone, Xiaomi 13 Pro, Vivo X100 Pro
}

# Depreciation rules based on age in years
def get_depreciation_rate(age_years, category):
    """Calculate depreciation rate based on age and category"""
    base_rates = {
        0: 0.0,      # 0 months
        0.5: 0.175,  # 6 months (15-20% drop)
        1: 0.275,    # 1 year (25-30% drop)
        2: 0.425,    # 2 years (40-45% drop)
        3: 0.6,      # 3 years (55-65% drop)
        4: 0.65,     # 4+ years
        5: 0.7       # 5+ years
    }

    # Flagship phones depreciate slower
    if category == 'flagship':
        adjustment = -0.05  # 5% less depreciation
    elif category == 'premium':
        adjustment = -0.02  # 2% less depreciation
    else:
        adjustment = 0.05   # Budget/mid depreciate faster

    # Find the closest age bracket
    age_key = min(base_rates.keys(), key=lambda x: abs(x - age_years))
    rate = base_rates[age_key]

    # Apply category adjustment
    rate = max(0.1, min(0.8, rate + adjustment))  # Keep between 10% and 80%

    return rate

# Hardware quality scores
def calculate_hardware_score(ram, storage, processor_score, battery, camera, charging):
    """Calculate hardware quality score that affects resale value"""
    ram_score = min(ram / 16, 1) * 0.2
    storage_score = min(storage / 512, 1) * 0.15
    processor_score_norm = processor_score / 100 * 0.25
    battery_score = min(battery / 6000, 1) * 0.15
    camera_score_norm = min(camera / 200, 1) * 0.15
    charging_score = min(charging / 120, 1) * 0.1

    return ram_score + storage_score + processor_score_norm + battery_score + camera_score_norm + charging_score

# Processor categories with performance scores
processors = {
    'Snapdragon 8 Gen 3': {'score': 100, 'category': 'flagship'},
    'Snapdragon 8 Gen 2': {'score': 95, 'category': 'premium'},
    'Snapdragon 8+ Gen 1': {'score': 90, 'category': 'premium'},
    'Snapdragon 888': {'score': 85, 'category': 'premium'},
    'Snapdragon 870': {'score': 80, 'category': 'premium'},
    'Snapdragon 778G': {'score': 75, 'category': 'mid'},
    'Snapdragon 750G': {'score': 70, 'category': 'mid'},
    'Snapdragon 732G': {'score': 65, 'category': 'mid'},
    'Snapdragon 720G': {'score': 60, 'category': 'mid'},
    'Snapdragon 695': {'score': 55, 'category': 'budget'},
    'Snapdragon 680': {'score': 50, 'category': 'budget'},
    'Snapdragon 662': {'score': 45, 'category': 'budget'},
    'Helio G99': {'score': 70, 'category': 'mid'},
    'Helio G96': {'score': 65, 'category': 'mid'},
    'Helio G88': {'score': 60, 'category': 'mid'},
    'Helio G85': {'score': 55, 'category': 'budget'},
    'Dimensity 9200': {'score': 98, 'category': 'flagship'},
    'Dimensity 9000': {'score': 95, 'category': 'premium'},
    'A16 Bionic': {'score': 100, 'category': 'flagship'},
    'A15 Bionic': {'score': 95, 'category': 'premium'},
    'A14 Bionic': {'score': 90, 'category': 'premium'}
}

def generate_realistic_mobile_data(num_samples=3000):
    data = []

    for _ in range(num_samples):
        # Select brand
        brand = random.choice(list(brands.keys()))
        brand_info = brands[brand]

        # Determine price category based on brand preferences
        categories = ['budget', 'mid', 'premium', 'flagship']
        category_weights = [
            brand_info['budget_ratio'],
            brand_info['mid_ratio'],
            brand_info['premium_ratio'],
            brand_info.get('flagship_ratio', 0.1)  # Default 10% for flagship if not specified
        ]

        category = random.choices(categories, weights=category_weights)[0]

        # Generate launch price based on category
        price_range = price_ranges[category]
        launch_price = random.randint(price_range['min'], price_range['max'])

        # Apply brand multiplier
        launch_price = int(launch_price * brand_info['multiplier'])

        # Generate age (0-5 years)
        age_weights = [0.15, 0.25, 0.25, 0.2, 0.1, 0.05]  # More recent phones are more common
        age_years = random.choices([0, 0.5, 1, 2, 3, 4], weights=age_weights)[0]

        # Generate specs based on category
        if category == 'budget':
            battery = random.randint(4000, 5500)
            ram = random.choice([3, 4, 6])
            storage = random.choice([32, 64, 128])
            camera = random.randint(8, 50)
            charging_watt = random.randint(10, 33)

        elif category == 'mid':
            battery = random.randint(4500, 6000)
            ram = random.choice([6, 8, 12])
            storage = random.choice([64, 128, 256])
            camera = random.randint(32, 108)
            charging_watt = random.randint(33, 67)

        elif category == 'premium':
            battery = random.randint(4000, 5500)
            ram = random.choice([8, 12, 16])
            storage = random.choice([128, 256, 512])
            camera = random.randint(48, 150)
            charging_watt = random.randint(45, 100)

        else:  # flagship
            battery = random.randint(4000, 6000)
            ram = random.choice([8, 12, 16])
            storage = random.choice([128, 256, 512])
            camera = random.randint(48, 200)
            charging_watt = random.randint(45, 120)

        # Select processor based on category
        category_processors = [p for p, info in processors.items() if info['category'] == category]
        if not category_processors:
            category_processors = list(processors.keys())

        processor = random.choice(category_processors)
        processor_score = processors[processor]['score']

        # Generate model name
        model_suffix = {
            'Samsung': ['Galaxy S', 'Galaxy A', 'Galaxy M', 'Galaxy F'],
            'Xiaomi': ['Mi ', 'Redmi ', 'Poco '],
            'Realme': ['Realme ', 'Narzo '],
            'Vivo': ['Vivo ', 'Y', 'V'],
            'Oppo': ['Oppo ', 'A', 'Reno'],
            'Apple': ['iPhone '],
            'OnePlus': ['OnePlus '],
            'Motorola': ['Moto ', 'Edge '],
            'Lava': ['Lava '],
            'Micromax': ['Micromax ']
        }

        base_model = random.choice(model_suffix[brand])
        model_number = random.randint(1, 99)
        model = f"{base_model}{model_number}"

        # Calculate depreciation
        depreciation_rate = get_depreciation_rate(age_years, category)
        depreciated_price = launch_price * (1 - depreciation_rate)

        # Hardware quality bonus (better hardware retains more value)
        hardware_score = calculate_hardware_score(ram, storage, processor_score, battery, camera, charging_watt)
        hardware_multiplier = 0.95 + (hardware_score * 0.1)  # 0.95 to 1.05 multiplier

        resale_price = depreciated_price * hardware_multiplier

        # Add realistic noise (±5%)
        noise_factor = random.uniform(0.95, 1.05)
        resale_price = resale_price * noise_factor

        # Ensure resale price is within valid range
        min_resale = launch_price * 0.25
        max_resale = launch_price * 1.0
        resale_price = max(min_resale, min(max_resale, resale_price))

        # Round to nearest 100 rupees (common Indian pricing)
        resale_price = round(resale_price / 100) * 100

        # Validate final price
        if resale_price < 1000:  # Minimum realistic price
            resale_price = random.randint(1000, 3000)

        data.append({
            'company': brand,
            'model': model,
            'launch_price_inr': launch_price,
            'old': age_years,
            'battery': battery,
            'ram': ram,
            'storage': storage,
            'processor': processor,
            'camera': camera,
            'charging_watt': charging_watt,
            'price': int(resale_price),  # This is the resale price (target variable)
            'category': category,
            'depreciation_rate': round(depreciation_rate, 3),
            'hardware_score': round(hardware_score, 3)
        })

    return pd.DataFrame(data)

# Generate dataset
print("Generating realistic Indian mobile resale dataset...")
df = generate_realistic_mobile_data(3000)

# Validate data
print(f"\nDataset generated with {len(df)} records")
print("\nValidation checks:")
print(f"Resale price range: ₹{df['price'].min():,} - ₹{df['price'].max():,}")
print(f"Launch price range: ₹{df['launch_price_inr'].min():,} - ₹{df['launch_price_inr'].max():,}")

# Check depreciation rules
valid_depreciation = all(df['price'] >= df['launch_price_inr'] * 0.25)
print(f"All resale prices >= 25% of launch price: {valid_depreciation}")

# Age distribution
print(f"\nAge distribution:")
print(df['old'].value_counts().sort_index())

# Category distribution
print(f"\nCategory distribution:")
print(df['category'].value_counts())

# Brand distribution
print(f"\nBrand distribution:")
print(df['company'].value_counts())

# Price statistics by category
print(f"\nPrice statistics by category:")
for category in df['category'].unique():
    cat_data = df[df['category'] == category]
    print(f"{category.title()}: Launch ₹{cat_data['launch_price_inr'].mean():,.0f}, Resale ₹{cat_data['price'].mean():,.0f}")

# Save to CSV
df.to_csv('mobile_price_india_realistic.csv', index=False)
print(f"\nDataset saved as 'mobile_price_india_realistic.csv'")

# Sample data
print("\nSample records:")
print(df.head(10)[['company', 'model', 'launch_price_inr', 'old', 'category', 'price']].to_string())