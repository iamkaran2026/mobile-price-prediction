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

# Approximate market share weights for brand selection
brand_weights = {
    'Samsung': 0.20,
    'Xiaomi': 0.18,
    'Realme': 0.14,
    'Vivo': 0.12,
    'Oppo': 0.10,
    'Apple': 0.06,
    'OnePlus': 0.06,
    'Motorola': 0.06,
    'Lava': 0.05,
    'Micromax': 0.03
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

brand_processor_pool = {
    'Apple': ['A16 Bionic', 'A15 Bionic', 'A14 Bionic'],
    'Samsung': ['Snapdragon 8 Gen 3', 'Snapdragon 8 Gen 2', 'Snapdragon 870', 'Snapdragon 778G', 'Snapdragon 695'],
    'Xiaomi': ['Snapdragon 8+ Gen 1', 'Snapdragon 870', 'Snapdragon 778G', 'Snapdragon 732G', 'Snapdragon 680', 'Helio G99'],
    'Realme': ['Snapdragon 8+ Gen 1', 'Snapdragon 778G', 'Snapdragon 720G', 'Helio G99', 'Helio G96', 'Helio G85'],
    'Vivo': ['Snapdragon 870', 'Snapdragon 778G', 'Snapdragon 720G', 'Helio G96', 'Helio G88'],
    'Oppo': ['Snapdragon 870', 'Snapdragon 778G', 'Snapdragon 732G', 'Helio G99', 'Helio G88'],
    'OnePlus': ['Snapdragon 8 Gen 3', 'Snapdragon 8 Gen 2', 'Snapdragon 888', 'Snapdragon 870'],
    'Motorola': ['Snapdragon 8+ Gen 1', 'Snapdragon 778G', 'Snapdragon 720G', 'Snapdragon 695', 'Helio G85'],
    'Lava': ['Snapdragon 695', 'Snapdragon 680', 'Helio G88', 'Helio G85'],
    'Micromax': ['Snapdragon 680', 'Snapdragon 662', 'Helio G85']
}

def generate_mobile_data(num_samples=2500):
    data = []

    for _ in range(num_samples):
        # Select brand based on market distribution
        brand = random.choices(list(brand_weights.keys()), weights=list(brand_weights.values()))[0]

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
        variant = random.choice(['', '', '', ' Pro', ' Plus', ' Ultra', ' SE'])
        model = f"{base_model}{model_number}{variant}"

        # Generate age (0-5 years)
        old = random.uniform(0, 5)

        # Generate specs based on category
        if category == 'premium':
            battery = random.randint(4200, 5500)
            ram = random.choice([8, 12, 16])
            storage = random.choice([128, 256, 512])
            camera = random.choice([48, 50, 108, 200])
            charging_watt = random.randint(45, 120)
            base_price = random.randint(45000, 150000)  # INR

        elif category == 'mid':
            battery = random.randint(4500, 6000)
            ram = random.choice([6, 8, 12])
            storage = random.choice([64, 128, 256])
            camera = random.choice([32, 48, 50, 64, 108])
            charging_watt = random.randint(33, 80)
            base_price = random.randint(15000, 45000)  # INR

        else:  # budget
            battery = random.randint(3500, 5200)
            ram = random.choice([3, 4, 6, 8])
            storage = random.choice([32, 64, 128])
            camera = random.choice([8, 13, 16, 32, 48, 50, 64])
            charging_watt = random.randint(10, 45)
            base_price = random.randint(4000, 18000)  # INR

        # Select processor based on category and brand availability
        candidate_pool = brand_processor_pool.get(brand, list(processors.keys()))
        category_processors = [p for p in candidate_pool if processors[p]['category'] == category]
        processor = random.choice(category_processors or candidate_pool)

        # Calculate depreciation (Indian market patterns)
        # ~15% in first year, then ~20% per year thereafter
        if old <= 1:
            depreciation_factor = 1 - (0.15 * old)
        else:
            depreciation_factor = 0.85 * (0.8 ** (old - 1))
        price = int(base_price * depreciation_factor)

        # Add some noise and ensure minimum price
        price_noise = random.uniform(0.9, 1.1)
        price = max(int(price * price_noise), 1500)  # Minimum 1500 INR

        # Adjust price based on specs (higher specs = higher price)
        processor_score = processors[processor]['score']
        spec_multiplier = (
            1
            + (processor_score / 100) * 0.15
            + (ram / 16) * 0.12
            + (storage / 512) * 0.10
            + (camera / 200) * 0.06
            + (battery / 6000) * 0.03
            + (charging_watt / 120) * 0.03
        )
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
