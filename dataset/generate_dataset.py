import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define Indian mobile brands and their market share/price positioning
brands = {
    'Samsung': {'premium': 0.4, 'mid': 0.5, 'budget': 0.1},
    'Xiaomi': {'premium': 0.1, 'mid': 0.6, 'budget': 0.3},
    'Realme': {'premium': 0.05, 'mid': 0.4, 'budget': 0.55},
    'Vivo': {'premium': 0.1, 'mid': 0.5, 'budget': 0.4},
    'Oppo': {'premium': 0.1, 'mid': 0.5, 'budget': 0.4},
    'Apple': {'premium': 0.9, 'mid': 0.1, 'budget': 0.0},
    'OnePlus': {'premium': 0.7, 'mid': 0.3, 'budget': 0.0},
    'Motorola': {'premium': 0.2, 'mid': 0.4, 'budget': 0.4},
    'Lava': {'premium': 0.0, 'mid': 0.2, 'budget': 0.8},
    'Micromax': {'premium': 0.0, 'mid': 0.1, 'budget': 0.9}
}

# Processor categories with performance scores
processors = {
    'Snapdragon 8 Gen 3': {'score': 100, 'category': 'premium'},
    'Snapdragon 8 Gen 2': {'score': 95, 'category': 'premium'},
    'Snapdragon 8+ Gen 1': {'score': 90, 'category': 'premium'},
    'Snapdragon 888': {'score': 85, 'category': 'premium'},
    'Snapdragon 870': {'score': 80, 'category': 'mid'},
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
    'Dimensity 9200': {'score': 98, 'category': 'premium'},
    'Dimensity 9000': {'score': 95, 'category': 'premium'},
    'A16 Bionic': {'score': 100, 'category': 'premium'},
    'A15 Bionic': {'score': 95, 'category': 'premium'},
    'A14 Bionic': {'score': 90, 'category': 'premium'}
}

def generate_mobile_data(num_samples=2500):
    data = []

    for _ in range(num_samples):
        # Select brand based on market distribution
        brand = random.choice(list(brands.keys()))

        # Determine price category based on brand preferences
        category_weights = brands[brand]
        category = random.choices(
            ['premium', 'mid', 'budget'],
            weights=[category_weights['premium'], category_weights['mid'], category_weights['budget']]
        )[0]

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

        # Generate age (0-5 years)
        old = random.uniform(0, 5)

        # Generate specs based on category
        if category == 'premium':
            battery = random.randint(4000, 6000)
            ram = random.choice([8, 12, 16])
            storage = random.choice([128, 256, 512])
            camera = random.randint(48, 200)
            charging_watt = random.randint(45, 120)
            base_price = random.randint(40000, 150000)  # INR

        elif category == 'mid':
            battery = random.randint(4000, 5500)
            ram = random.choice([6, 8, 12])
            storage = random.choice([64, 128, 256])
            camera = random.randint(32, 108)
            charging_watt = random.randint(33, 80)
            base_price = random.randint(15000, 45000)  # INR

        else:  # budget
            battery = random.randint(3000, 5000)
            ram = random.choice([3, 4, 6, 8])
            storage = random.choice([32, 64, 128])
            camera = random.randint(8, 64)
            charging_watt = random.randint(10, 50)
            base_price = random.randint(3000, 18000)  # INR

        # Select processor based on category
        category_processors = [p for p, info in processors.items() if info['category'] == category]
        if category_processors:
            processor = random.choice(category_processors)
        else:
            processor = random.choice(list(processors.keys()))

        # Calculate depreciation (Indian market patterns)
        # New mobiles depreciate 10-20% in first year, then 15-25% per year
        depreciation_rate = 0.15 + (old * 0.05)  # Base 15%, increases with age
        depreciation_factor = (1 - depreciation_rate) ** old
        price = int(base_price * depreciation_factor)

        # Add some noise and ensure minimum price
        price_noise = random.uniform(0.9, 1.1)
        price = max(int(price * price_noise), 1000)  # Minimum 1000 INR

        # Adjust price based on specs (higher specs = higher price)
        spec_multiplier = 1 + (ram / 16) * 0.1 + (storage / 512) * 0.1 + (camera / 200) * 0.05
        price = int(price * spec_multiplier)

        data.append({
            'company': brand,
            'model': model,
            'old': round(old, 1),
            'battery': battery,
            'ram': ram,
            'storage': storage,
            'processor': processor,
            'camera': camera,
            'charging_watt': charging_watt,
            'price': price
        })

    return pd.DataFrame(data)

# Generate dataset
df = generate_mobile_data(2500)

# Save to CSV
df.to_csv('dataset/mobile_price_india.csv', index=False)

print(f"Dataset generated with {len(df)} records")
print("Sample data:")
print(df.head())
print("\nDataset statistics:")
print(df.describe())
print("\nBrand distribution:")
print(df['company'].value_counts())