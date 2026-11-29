import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("I AM RUNNING THE UPDATED ANALYSIS FILE")
# STEP 1: LOAD THE ZOMATO DATASET

df = pd.read_csv(
    "zomato.csv",
    encoding="latin1",
    usecols=[
        "name",
        "rate",
        "votes",
        "location",
        "cuisines",
        "approx_cost(for two people)",
        "online_order",
        "book_table",
        "rest_type"
    ]
)

# Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Display dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# STEP 2: DATASET INSPECTION

# Check data types and non-null values
print("\nDATASET INFORMATION")
df.info()

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Check basic statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))


# STEP 3: DATA CLEANING

# Clean the Rating Column
df['rate'] = df['rate'].astype(str)

df['rate'] = df['rate'].str.extract(
    r'(\d+\.?\d*)'
)

df['rate'] = pd.to_numeric(
    df['rate'], errors='coerce'
)

# Clean the Cost Column
cost_column = 'approx_cost(for two people)'

df[cost_column] = (
    df[cost_column]
    .astype(str)
    .str.replace(',', '', regex=False)
    .str.replace('₹', '', regex=False)
    .str.strip()
)

df[cost_column] = pd.to_numeric(
    df[cost_column], errors='coerce'
)

# Display cleaned values
print("\nCLEANED RATINGS")
print(df['rate'].head(10))

print("\nCLEANED COSTS")
print(df[cost_column].head(10))

print("\nDATA TYPES AFTER CLEANING")
print(df.dtypes)

# STEP 4: HANDLING MISSING VALUES AND DUPLICATES

print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS BEFORE CLEANING")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

print("\nDUPLICATE RECORDS AFTER CLEANING")
print(df.duplicated().sum())

# Remove rows where important information is missing
df = df.dropna(subset=['name', 'location', 'cuisines'])

print("\nDATASET SHAPE AFTER CLEANING")
print(df.shape)

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())


# STEP 5: CUISINE ANALYSIS

# Remove missing cuisine values
cuisine_data = df['cuisines'].dropna()

# Split multiple cuisines into separate entries
cuisine_data = cuisine_data.str.split(',')

# Expand cuisines into individual rows
cuisine_data = cuisine_data.explode()

# Remove extra spaces
cuisine_data = cuisine_data.str.strip()

# Count each cuisine
cuisine_counts = cuisine_data.value_counts()

# Display top 10 cuisines
print("\nTOP 10 MOST POPULAR CUISINES")
print(cuisine_counts.head(10))


# STEP 6: PRICE RANGE ANALYSIS

cost_column = 'approx_cost(for two people)'

# Create price categories
df['price_segment'] = pd.cut(
    df[cost_column],
    bins=[0, 500, 1000, 2000, float('inf')],
    labels=['Below ₹500', '₹500–₹1000',
            '₹1000–₹2000', 'Above ₹2000'],
    right=False
)

# Count restaurants in each price segment
price_counts = df['price_segment'].value_counts().sort_index()

print("\nRESTAURANTS BY PRICE SEGMENT")
print(price_counts)

# Calculate percentage of restaurants
price_percentage = (
    price_counts / price_counts.sum() * 100
)

print("\nPRICE SEGMENT PERCENTAGES")
print(price_percentage.round(2))

# STEP 7: PRICE RANGE BAR CHART

plt.figure(figsize=(9, 5))

price_counts.plot(kind='bar', edgecolor='black')

plt.title('Restaurants by Price Segment')
plt.xlabel('Price Segment')
plt.ylabel('Number of Restaurants')

plt.xticks(rotation=20)
plt.tight_layout()

# Save graph in project folder
plt.savefig(
    "price_range_chart.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# STEP 8: COST VS CUSTOMER RATING ANALYSIS

# Remove rows with missing cost or rating
rating_cost_data = df.dropna(
    subset=['rate', 'approx_cost(for two people)']
)

# Calculate correlation
correlation = rating_cost_data[
    'rate'
].corr(
    rating_cost_data['approx_cost(for two people)']
)

print("\nCORRELATION BETWEEN COST AND RATING")
print(round(correlation, 3))

# Display average rating and cost
print("\nAVERAGE RESTAURANT RATING")
print(rating_cost_data['rate'].mean().round(2))

print("\nAVERAGE COST FOR TWO PEOPLE")
print(
    rating_cost_data[
        'approx_cost(for two people)'
    ].mean().round(2)
)
print("STEP 8 COMPLETED SUCCESSFULLY")


# STEP 9: SCATTER PLOT - COST VS RATING

print("\n========== STEP 9: COST VS RATING ==========")

print("Total records:", len(rating_cost_data))

print("Average cost:", rating_cost_data[
    'approx_cost(for two people)'
].mean().round(2))

print("Average rating:", rating_cost_data[
    'rate'
].mean().round(2))

plt.figure(figsize=(10, 6))

plt.scatter(
    rating_cost_data['approx_cost(for two people)'],
    rating_cost_data['rate'],
    alpha=0.4
)

plt.title('Restaurant Cost vs Customer Rating')
plt.xlabel('Approximate Cost for Two (₹)')
plt.ylabel('Customer Rating')
plt.grid(True)
plt.tight_layout()

plt.savefig("cost_vs_rating_scatter.png", dpi=300)

print("Scatter plot saved successfully!")

plt.show()
plt.close()

print("STEP 9 COMPLETED")

# STEP 10: RATINGS BY PRICE SEGMENT (BOX PLOT)

print("\n========== STEP 10: RATINGS BY PRICE SEGMENT ==========")

rating_segment_data = df.dropna(
    subset=['rate', 'price_segment']
)

print("Total records:", len(rating_segment_data))

print("\nAverage rating by price segment:")
print(
    rating_segment_data.groupby(
        'price_segment', observed=False
    )['rate'].mean().round(2)
)

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=rating_segment_data,
    x='price_segment',
    y='rate'
)

plt.title('Customer Ratings by Restaurant Price Segment')
plt.xlabel('Price Segment')
plt.ylabel('Customer Rating')
plt.tight_layout()

plt.savefig(
    "rating_by_price_segment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("STEP 10 COMPLETED")
print("TEST: STEP 10 CODE IS RUNNING")


# STEP 11: TOP 10 RESTAURANT LOCALITIES

print("\n========== STEP 11: TOP 10 LOCALITIES ==========")

locality_counts = df['location'].value_counts().head(10)

print("\nTOP 10 LOCALITIES BY RESTAURANT COUNT")
print(locality_counts)

plt.figure(figsize=(11, 6))

locality_counts.plot(
    kind='bar',
    edgecolor='black'
)

plt.title('Top 10 Localities by Number of Restaurants')
plt.xlabel('Locality')
plt.ylabel('Number of Restaurants')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

plt.savefig(
    "top_10_localities.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("STEP 11 COMPLETED")


# =====================================================
# STEP 12: AVERAGE RATINGS BY LOCALITY
# =====================================================

print("\n========== STEP 12: LOCALITY RATINGS ==========")

locality_ratings = (
    df.dropna(subset=['rate'])
    .groupby('location')['rate']
    .agg(['count', 'mean'])
)

locality_ratings = locality_ratings[
    locality_ratings['count'] >= 10
]

locality_ratings = locality_ratings.sort_values(
    by='mean', ascending=False
).head(10)

print("\nTOP 10 LOCALITIES BY AVERAGE RATING")
print(locality_ratings.round(2))

plt.figure(figsize=(11, 6))
locality_ratings['mean'].plot(kind='bar', edgecolor='black')
plt.title('Top 10 Localities by Average Restaurant Rating')
plt.xlabel('Locality')
plt.ylabel('Average Rating')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("locality_average_ratings.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("STEP 12 COMPLETED")


# =====================================================
# STEP 13: CUISINE ANALYSIS
# =====================================================

print("\n========== STEP 13: CUISINE ANALYSIS ==========")

cuisine_analysis = df.dropna(
    subset=['cuisines']
).copy()

cuisine_analysis['cuisines'] = (
    cuisine_analysis['cuisines'].str.split(',')
)

cuisine_analysis = cuisine_analysis.explode('cuisines')

cuisine_analysis['cuisines'] = (
    cuisine_analysis['cuisines'].str.strip()
)

cuisine_analysis = cuisine_analysis[
    cuisine_analysis['cuisines'] != ''
]

cuisine_counts = cuisine_analysis[
    'cuisines'
].value_counts().head(10)

print("\nTOP 10 CUISINES BY RESTAURANT COUNT")
print(cuisine_counts)

cuisine_ratings = (
    cuisine_analysis.dropna(subset=['rate'])
    .groupby('cuisines')['rate']
    .agg(['count', 'mean'])
)

cuisine_ratings = cuisine_ratings[
    cuisine_ratings['count'] >= 10
]

cuisine_ratings = cuisine_ratings.sort_values(
    by='mean', ascending=False
).head(10)

print("\nTOP 10 CUISINES BY AVERAGE RATING")
print(cuisine_ratings.round(2))

plt.figure(figsize=(11, 6))
cuisine_counts.plot(kind='bar', edgecolor='black')
plt.title('Top 10 Most Common Cuisines')
plt.xlabel('Cuisine')
plt.ylabel('Number of Restaurant Listings')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("top_10_cuisines.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(11, 6))
cuisine_ratings['mean'].plot(kind='bar', edgecolor='black')
plt.title('Top 10 Cuisines by Average Rating')
plt.xlabel('Cuisine')
plt.ylabel('Average Rating')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("top_cuisine_ratings.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("STEP 13 COMPLETED")


# =====================================================
# STEP 14: BEST RATING-TO-COST VALUE SEGMENT
# =====================================================

print("\n========== STEP 14: BEST VALUE PRICE SEGMENT ==========")

value_data = df.dropna(
    subset=['rate', 'approx_cost(for two people)', 'price_segment']
)

value_analysis = (
    value_data.groupby('price_segment', observed=False)
    .agg(
        average_rating=('rate', 'mean'),
        average_cost=('approx_cost(for two people)', 'mean'),
        restaurant_count=('name', 'count')
    )
)

value_analysis['value_score'] = (
    value_analysis['average_rating'] /
    value_analysis['average_cost'] * 1000
)

print("\nVALUE ANALYSIS BY PRICE SEGMENT")
print(value_analysis.round(2))

best_value = value_analysis['value_score'].idxmax()

print("\nBEST RATING-TO-COST VALUE SEGMENT:")
print(best_value)

print("\nVALUE SCORE:")
print(round(value_analysis.loc[best_value, 'value_score'], 2))

print("STEP 14 COMPLETED")


# =====================================================
# PROJECT ANALYSIS COMPLETED
# =====================================================

print("\n======================================")
print("FOOD DELIVERY ANALYSIS COMPLETED")
print("ALL STEPS EXECUTED SUCCESSFULLY")
print("======================================")
