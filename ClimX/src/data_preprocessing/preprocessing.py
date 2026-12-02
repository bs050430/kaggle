import xarray as xr
import numpy as np
from pathlib import Path
from .preprocessing_utils import upsample_forcing_to_daily, log_transform, compute_climatology, monthly_climatology_to_daily
import logging
import json

logger = logging.getLogger(__name__)

""" 
Description of the variables

Input
FORCING_VARIABLES (Monthly): "BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI", "CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"
AEROSOL_VARS (Yearly) : 'BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI'

Target
(Daily) : "huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"

"""
TARGET_VARIABLES = ["huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"]
FORCING_VARIABLES = ["BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI", "CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AEROSOL_VARS = ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']

available_monthly_forcings= ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']     
available_yearly_forcings  = ["CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
available_daily_forcings = ["huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"]

LOG_TRANSFORM_INFO =  {
        "pr": {
            "epsilon": 1e-06
        },
        "huss": {
            "epsilon": 1e-06
        },
        "BC_AX": {
            "epsilon": 1e-06
        },
        "BC_N": {
            "epsilon": 1e-06
        },
        "SO2": {
            "epsilon": 1e-06
        },
        "SO4_PR": {
            "epsilon": 1e-06
        },
        "OM_NI": {
            "epsilon": 1e-06
        }
}
def preprocess_train(ds, preprocessing_path : Path,scaling_params_path : Path = None, load_into_memory : bool = True, stationarization_mode : str = 'monthly'): 
    """
    preprocess the training dataset
    
    Args:
        ds (xarray.Dataset): The training dataset to preprocess.
    """
    ds_hist = ds.hist

    #upsample the yearly forcings to daily
    ds_daily_from_yearly = upsample_forcing_to_daily(ds, available_yearly_forcings, dim_name = "time_year")
    ds_daily_from_monthly = upsample_forcing_to_daily(ds, available_monthly_forcings, dim_name = "time_month")

    X = xr.merge([ds[available_daily_forcings],ds_daily_from_yearly, ds_daily_from_monthly])

    X.drop_vars('time_year', 'time_month', inplace=True, errors ='ignore')

    if 'time_month' in X.dims:
        X.isel(time_month=0, drop=True, inplace=True)
    if 'time_year' in X.dims:
        X.isel(time_year=0, drop=True, inplace=True)

    if scaling_params_path is not None:
        with open(scaling_params_path, 'r') as f:
            scaling_params_data = json.load(f)
            scaling_params_config = scaling_params_data['scaling_params']
            target_vars = scaling_params_data['target_variables']
            forcing_vars = scaling_params_data['forcing_variables']
            log_transform_info = scaling_params_data.get('_log_transform_info', {})

    else:
        scaling_params_config = None
        target_vars = TARGET_VARIABLES
        forcing_vars = FORCING_VARIABLES
        log_transform_info = LOG_TRANSFORM_INFO
        scaling_params_path = preprocessing_path / f'scaling_parameters_{version}.json'   
    
    logger.info(f"Before stationarization: {sorted(list(X.data_vars))}")

    if load_into_memory:
        X.load()

    y = ds[available_daily_forcings] #target variables

    X_transformed, y_transformed = X,y
    del X, y


    if log_transform_info:
        # Get a unique list of variables to transform across X and y
        vars_to_transform = sorted(list(set(X_transformed.variables)|set(y_transformed.variables)))

        for var in vars_to_transform:
            if var in log_transform_info:
                info = log_transform_info[var]
                if var in X_transformed:
                    X_transformed = log_transform(X_transformed, var, epsilon=info['epsilon'])
                if var in y_transformed:
                    y_transformed = log_transform(y_transformed, var, epsilon=info['epsilon'])

    logger.info(f"Separating positive/ negative/ zero values for Aerosol variables: {AEROSOL_VARS}")
#log transformation을 했을 때, log(x + epsilon)에서 x + epsilon이 음수가 되는 것을 막기 위해 음수와 양수를 구분한 것으로 보임
# https://gemini.google.com/app/40275cde6ed467bd?hl=ko&pli=1 한 번 읽어보기
    for var in AEROSOL_VARS:
        X_transformed[f'{var}_positive'] = X_transformed.where(X_transformed[var] > 0 , 0)
        X_transformed[f'{var}_negative'] = X_transformed.where(X_transformed[var] < 0 , 0)
        X_transformed[f'{var}_zero'] = (X_transformed == 0).astype(np.float32)
        X_transformed = X_transformed.drop_vars(var)  # Remove the original variable after creating the new ones

    
    climatology_path = preprocessing_path / f'climatology_full.nc'

    if climatology_path.exists():
        logger.info(f"loading climatology from {climatology_path}")
        climatology = xr.open_dataset(climatology_path).load()
    else:
        logger.info(f"Climatology file not found at {climatology_path}")
        climatology_path.mkdir(parents=True, exist_ok=True)

        if 'forcing_scenario' in ds_hist.dims:
            logger.warning(f"'forcing_scenario' dimension found in ds_hist I will drop it")
            ds_hist = ds.isel(forcing_scenario = 0, drop=True)

        available_log_vars = [var for var in LOG_TRANSFORM_INFO]
        
        for var in available_log_vars:
            ds_hist = log_transform(ds_hist, var, epsilon=LOG_TRANSFORM_INFO[var]['epsilon'])

        if stationarization_mode != 'none':
            target_climatology = compute_climatology(ds_hist[target_vars], method = stationarization_mode)
            climatologies = [target_climatology]

            focing_climatology = compute_climatology(ds_hist[forcing_vars], method = stationarization_mode)
            climatologies.append(focing_climatology)

            climatology = xr.merge(climatologies)
            logger.info(f"Saving climatology to {climatology_path}")
            climatology.to_netcdf(climatology_path)
    
        else:
            climatology = xr.Dataset()

    del ds, ds_hist

    if stationarization_mode != 'none':
        if 'monthly' in stationarization_mode:
            logger.info("precomputing interpolation for monthly to daily for all forcing_scenario values")
            climatology = monthly_climatology_to_daily(climatology, X_transformed.time)

            logger.info(f"De-stationarizing the X_transformed, using {stationarization_mode}")
            
                    
