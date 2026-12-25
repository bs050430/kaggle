import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import math


Train_Variables = ['Id', 'MSSubClass', 'MSZoning', 'LotFrontage', 'LotArea', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'MasVnrArea', 'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinSF1', 'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'KitchenQual', 'TotRmsAbvGrd', 'Functional', 'Fireplaces', 'FireplaceQu', 'GarageType', 'GarageYrBlt', 'GarageFinish', 'GarageCars', 'GarageArea', 'GarageQual', 'GarageCond', 'PavedDrive', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'PoolQC', 'Fence', 'MiscFeature', 'MiscVal', 'MoSold', 'YrSold', 'SaleType', 'SaleCondition', 'SalePrice']

Nominal_Variables = [
    'MSSubClass', 'MSZoning', 'Alley', 'LandContour', 'LotConfig',
    'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle',
    'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType',
    'Foundation', 'Heating', 'GarageType', 'MiscFeature', 'SaleType',
    'SaleCondition'
]# except 'Id'

Ordinal_Variables = [
    'LotShape', 'Utilities', 'LandSlope', 'OverallQual', 'OverallCond',
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
    'BsmtFinType1', 'BsmtFinType2', 'HeatingQC', 'Electrical', 'KitchenQual',
    'Functional', 'FireplaceQu', 'GarageFinish', 'GarageQual', 'GarageCond',
    'PavedDrive', 'PoolQC', 'Fence'
]

Binary_Variables = [
    'Street', 'CentralAir'
]

Time_Variables = [
    'YearBuilt', 'YearRemodAdd', 'GarageYrBlt', 'MoSold', 'YrSold'
]

Discrete_Variables = [
    'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr',
    'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageCars'
]

Continuous_Variables = [
    'LotFrontage', 'LotArea', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2',
    'BsmtUnfSF', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF',
    'GrLivArea', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch',
    '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal', 'SalePrice'
]# including 'SalePrice'

Variable_Types = {'Nominal_Variables': Nominal_Variables,
                  'Ordinal_Variables': Ordinal_Variables,
                  'Binary_Variables': Binary_Variables,
                  'Time_Variables': Time_Variables,
                  'Discrete_Variables': Discrete_Variables,
                  'Continuous_Variables': Continuous_Variables}

def train_initial_visualization(train, path):

    cols = 4

    for var_type, var_list in Variable_Types.items():
        
        save_dir = os.path.join(path, var_type)
        os.makedirs(save_dir, exist_ok=True)

        n_vars = len(var_list)
        rows = math.ceil(n_vars / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4))
        axes = axes.flatten() if n_vars > 1 else [axes]

        for i, var in enumerate(var_list):
            ax = axes[i]
            is_numeric = pd.api.types.is_numeric_dtype(data[var])

            if is_numeric:
                sns.histplot(data[var].dropna(), kde=False, color='blue', stat='density', alpha=0.6, ax=ax)
            else:
                plot_series = data[var].fillna('Missing').astype(str)
                sns.histplot(plot_series, kde=False, color='blue', stat='proportion', shrink=0.8, alpha=0.6, ax=ax)
                ax.tick_params(axis='x', rotation=45)

            ax.set_title(f'Distribution of {var}')

        # 남는 빈 칸 제거
        for j in range(n_vars, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'all_{var_type}_dist.png'), dpi=150)
        plt.close()




    

    

