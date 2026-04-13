# Housing Price Prediction - Linear Regression Analysis

## Project Overview
This project implements and analyzes house price predictions using Simple and Multiple Linear Regression models. The analysis focuses on a housing dataset to understand how various architectural and lifestyle features influence property valuation.

## Table of Contents
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)

## Dataset Description
The dataset used in this project contains information about several houses, including:
- **Price**: The target variable (Target).
- **Area**: Total square footage of the house.
- **Bedrooms/Bathrooms**: Number of rooms.
- **Stories**: Number of floors.
- **Mainroad/Guestroom/Basement**: Binary features indicating accessibility and additional spaces.
- **Airconditioning/Hotwaterheating**: Amenities influencing comfort.
- **Furnishing Status**: Categorical variable (Furnished, Semi-Furnished, Unfurnished).

## Project Structure
```text
Task-3/
├── Dataset/
│   └── Housing.csv             # Raw housing dataset
├── Data Visualization/         # Generated EDA and Regression plots
│   ├── bathrooms_count.png
│   ├── bedrooms_count.png
│   ├── correlation_heatmap.png
│   ├── mainroad_pie.png
│   └── simple_regression_plot.png
├── Model/
│   ├── simple_regression.py    # Simple LR implementation
│   └── linear_regression.py    # Multiple LR implementation (Optimized)
└── README.md                   # Project documentation
```

## Methodology
The implementation follows a structured machine learning pipeline:
1. **Data Preprocessing**:
   - Categorical variables are converted to numerical values using Label Encoding.
   - For Multiple Linear Regression, interaction features (e.g., `bathrooms * area`) were engineered to capture complex relationships.
2. **Simple Linear Regression**:
   - Analyzed the correlation between a single independent variable (`area`) and the target variable (`price`).
3. **Multiple Linear Regression**:
   - Integrated all available features to build a comprehensive prediction model.
   - Utilized a stable 80/20 train-test split for evaluation.
4. **Evaluation Metrics**:
   - Models were evaluated using **R-squared (R²)** score and **Mean Absolute Error (MAE)**.

## Results
### Simple Linear Regression
- **R² Score**: 37.29%
- **Interpretation**: Area alone accounts for approximately 37% of the price variance.

### Multiple Linear Regression
- **R² Score**: 76.86%
- **Interpretation**: By incorporating luxury features and structural details, the model's predictive power increased significantly.
- **Key Coefficients**: Amenities like Hot Water Heating and Air Conditioning were found to be the strongest positive drivers of price.

## How to Run
1. Ensure Python 3.x is installed.
2. Install dependencies:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn
   ```
3. Run the visualizations:
   ```bash
   python "Data Visualization/data_visualization.py"
   ```
4. Run the models:
   ```bash
   python "Model/simple_regression.py"
   python "Model/linear_regression.py"
   ```

## Technologies Used
- **Python**: Core programming language.
- **Pandas**: Data manipulation and analysis.
- **Matplotlib & Seaborn**: Data visualization.
- **Scikit-Learn**: Machine learning and evaluation metrics.
