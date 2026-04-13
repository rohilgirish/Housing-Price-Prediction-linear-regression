import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# Load Data
try:
    df = pd.read_csv('Housing.csv')
except FileNotFoundError:
    df = pd.read_csv('../Housing.csv')

def plot_visualizations():
    print("Generating Data Visualizations...")

    # Count of Bedrooms
    plt.figure(figsize=(10, 5))
    sns.countplot(x='bedrooms', data=df, palette='rocket_r')
    plt.title('Count of Bedrooms')
    plt.savefig('bedrooms_count.png')
    print("Saved: bedrooms_count.png")

    # Count of Bathrooms
    plt.figure(figsize=(10, 5))
    sns.countplot(x='bathrooms', data=df, palette='mako')
    plt.title('Count of Bathrooms')
    plt.savefig('bathrooms_count.png')
    print("Saved: bathrooms_count.png")

    # Pie Chart: Mainroad
    plt.figure(figsize=(8, 6))
    df['mainroad'].value_counts().plot.pie(autopct='%.0f%%', explode=[0, 0.1], colors=sns.color_palette('crest'))
    plt.title('Count of Mainroad')
    plt.ylabel('')
    plt.savefig('mainroad_pie.png')
    print("Saved: mainroad_pie.png")

    # Correlation Heatmap
    le_temp = LabelEncoder()
    df_temp = df.copy()
    for col in df_temp.select_dtypes(include=['object']).columns:
        df_temp[col] = le_temp.fit_transform(df_temp[col])

    plt.figure(figsize=(12, 10))
    sns.heatmap(df_temp.corr(), annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')
    print("Saved: correlation_heatmap.png")
    plt.close('all')

if __name__ == "__main__":
    plot_visualizations()
