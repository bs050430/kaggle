import xarray as xr
import numpy as np
import logging

logger = logging.getLogger(__name__)

def upsample_forcing_to_daily(ds, forcing_vars, dim_name = "time_year"):
    downsampled_forcings = ds[forcing_vars]

    resampled_ds = downsampled_forcings.interp(
        {dim_name : ds.time.values},
        method = 'cubic',
        #linear는 직선으로 연결하는 반면 cubic은 곡선으로 연결하는 방식
        kwargs={'fill_value': 'extrapolate'},
    )

    return resampled_ds.rename({dim_name: 'time'})

def log_transform(X_transformed, var, epsilon = 1e-06, reverse = False):
    data_transformed = X_transformed.copy()
    positive_variables = ['pr', 'huss']
    positive_negative_variables = ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']
    if not reverse:

        if var in ['pr', 'huss']:
                # Log base 10 for precipitation and huss
                data_transformed[var] = np.log10(data_transformed[var] + epsilon)
        elif var in ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']:
                # Absolute log10 for aerosols
                '''
                꼭 확인할 것 !!!!!!!!!!!!!
                왜 여기서 skewness가 심한 변수들만 log를 취하는지 확인할 것
                다른 변수들도 적지만 skewness가 있음 !!!!!!!!!!

                또한 pr, huss의 변수들도 모두 양수인 것으로 확인됨... 안전성 때문에 이렇게 한 것 같기도
                '''
                data_transformed[var] = np.sign(data_transformed[var]) * np.log10(np.abs(data_transformed[var]) + epsilon)
        
        logger.info(f"Log-transformed {var} with epsilon={epsilon}")
    else:
        if var in ['pr', 'huss']:
            # Inverse log base 10 for precipitation and huss
            data_transformed[var] = np.power(10, data_transformed[var]) - epsilon
        elif var in ['BC_AX', 'BC_N', 'SO2', 'SO4_PR', 'OM_NI']:
            # Inverse absolute log10 for aerosols
            data_transformed[var] = np.sign(data_transformed[var]) * (np.power(10, np.abs(data_transformed[var])) - epsilon)
        
        logger.info(f"Inverse log-transformed {var} with epsilon={epsilon}")
    
    return data_transformed

def monthly_climatology_to_daily(climatology: xr.Dataset, time: xr.DataArray) -> xr.Dataset:
    """Interpolate monthly climatology onto daily time axis. Extracted to avoid redundant computation."""
    climatology_mean = climatology.sel(stat='mean')
    month_13 = climatology_mean.sel(month=1).assign_coords(month=13)
    month_0 = climatology_mean.sel(month=12).assign_coords(month=0)
    climatology_padded = xr.concat([month_0, climatology_mean, month_13], dim='month')

    dayofyear = time.dt.dayofyear
    days_in_each_year = time.groupby("time.year").map(lambda arr: arr.dt.dayofyear.max())
    days_in_year = days_in_each_year.sel(year=time.dt.year).reset_coords(drop=True)
    target_month_coord = (dayofyear - 1) / (days_in_year - 1) * 11 + 1

    clim_interp_padded = climatology_padded.interp(month=target_month_coord, method='cubic')
    
    return clim_interp_padded


def compute_climatology(ds, method = 'monthly'):
    if method == 'monthly':
        logger.info("computing monthly climatology")
        climatology_mean = ds.groupby('time.month').mean('time')
        climatology_std = ds.groupby('time.month').std('time')
        climatology_mean = climatology_mean.fillna(0)
        climatology_std = climatology_std.fillna(1)

        climatology_std = climatology_std.where(climatology_std != 0, 1)

        climatology = xr.concat([climatology_mean.expand_dims('stat'), climatology_std.expand_dims('stat')], dim='stat').assign_coords(stat = ['mean', 'std'])

    elif method == 'daily':
        logger.info("computing daily climatology")
        climatology_mean = ds.groupby('time.dayofyear').mean('time')
        climatology_std = ds.groupby('time.dayofyear').std('time')
        climatology_mean = climatology_mean.fillna(0)
        climatology_std = climatology_std.fillna(1)

        climatology_std = climatology_std.where(climatology_std != 0, 1)

        climatology = xr.concat([climatology_mean.expand_dims('stat'), climatology_std.expand_dims('stat')], dim='stat').assign_coords(stat = ['mean', 'std'])

        return climatology

    else:
         raise ValueError(f"Unsupported climatology method: {method}")

    return climatology

def _stationarize_single_scenario(data, climatology, reverse=False, stationarization_mode='monthly', daily_climatology=None):
    """Helper function to de-stationarize or re-stationarize a single scenario."""
    if 'monthly' in  stationarization_mode:
        

        '''if 'month' not in climatology.dims:
            raise ValueError("Stationarization mode is 'monthly' but climatology lacks 'month' dimension.")
    
        if daily_climatology is None:
            logger.info("Monthly climatology detected. Interpolating to daily resolution...")
            daily_climatology = _monthly_climatology_to_daily(climatology, data.time)'''
    
        if not reverse:
            processed_data = data - climatology.drop_vars(['month', 'stat'], errors='ignore')
        else:
            processed_data = data + climatology.drop_vars(['month', 'stat'], errors='ignore')
            
    elif stationarization_mode == 'daily':
        if 'dayofyear' not in climatology.dims:
            raise ValueError("Stationarization mode is 'daily' but climatology lacks 'dayofyear' dimension.")
        logger.info("Daily climatology detected.")
        climatology_mean = climatology.sel(stat='mean').drop_vars('stat')
        if not reverse:
            processed_data = data.groupby('time.dayofyear') - climatology_mean
        else:
            processed_data = data.groupby('time.dayofyear') + climatology_mean
    else:
        raise ValueError(f"Unsupported stationarization_mode: '{stationarization_mode}'")
    
    return processed_data.drop_vars('dayofyear', errors='ignore')
         
def stationarize(data, climatology, reverse = False, stationarization_mode = 'monthly'):
    
    if 'forcing_scenario' in climatology.dims:
             climatology = climatology.isel(forcing_scenario = 0, drop = True)
    
    common_vars = [var for var in data.data_vars if var in climatology.data_vars]
    data_to_stationarize = data[common_vars]
    data_to_keep = data.drop_vars(common_vars)
    
    logger.info("variables to be stationarized: %s", common_vars)
    logger.info("variables to be kept as is: %s", list(data_to_keep.data_vars))

    if  'forcing_scenario' in data.dims:
        scenario_results = []
        pecomputed_daily = None
        for scenario in data.forcing_scenario.values:
            single_scenario_data = data_to_stationarize.sel(forcing_scenario=scenario)
            scenario_data = _stationarize_single_scenario(single_scenario_data, climatology, reverse = reverse, stationarization_mode = stationarization_mode)


def compute_scaling_params(all_data, target_vars, forcing_vars):

    all_vars = target_vars + forcing_vars
    ds_subset = all_data[all_vars]
    scaling_params = {}

    means = ds_subset.mean(skipna = True)
    std = ds_subset.std(skipna = True)

    scaling_params = {}

    for var in all_vars:
        mean_val = means[var].item()
        std_val = std[var].item()

        scaling_params[var] = {'mean': mean_val, 'std': std_val}

    return scaling_params
        

def scale_variables(data, scaling_params_config, reverse=False):
    """
    Scale or unscale variables using global scaling parameters.
    """
    data_scaled = data.copy()
    for var, params in scaling_params_config.items():
        if var in data_scaled:
            if params['method'] == 'standardize':
                if 'mean' not in params or 'std' not in params:
                    logger.warning(f"Scaling parameters (mean/std) for '{var}' not found. Skipping scaling.")
                    continue
                
                mean = params['mean']
                std = params['std']

                if not reverse:
                    # Handle division by zero: where std is 0, the standardized value should be 0.
                    if std > 0:
                        data_scaled[var] = (data_scaled[var] - mean) / std
                    else:
                        data_scaled[var] = data_scaled[var] - mean
                    logger.info(f"Scaled {var} using standardize method")
                else:
                    data_scaled[var] = data_scaled[var] * std + mean
                    logger.info(f"Unscaled {var} using standardize method")
            else:
                logger.error(f"Unsupported scaling method: {params['method']}")
    return data_scaled
    