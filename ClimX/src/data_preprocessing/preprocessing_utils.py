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

def _sationarize_single_scenario(_single_scenario_data, climatology, reverse = False, stationarization_mode = 'monthly'):
     "De-stastionarize of stationarize given single scenario data"
    "climatology는 기본 time lat lon의 기존 features에 기존 features의 mean이 담겨 있고 stat 라는 feature에 std가 담겨 있다. 따라서 stat를 drop하고 빼면 됨"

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
             scenario_data = _sationarize_single_scenario(single_scenario_data, climatology, reverse = reverse, stationarization_mode = stationarization_mode)
         

    

     
    