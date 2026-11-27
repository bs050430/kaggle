from pathlib import Path
from typing import Iterable, Literal, Optional
import xarray as xr
from dataclasses import dataclass

class MissingArtifactsError(FileNotFoundError):
    pass

@dataclass(type = "frozen")
class ClimXVirtualDataset:
    hist: xr.Dataset
    train: xr.Dataset
    test_forcings: xr.Dataset

def _glob_sorted(d: Path, patterns: Iterable[str]) -> list[Path]: 
    #extract files from directory with glob patterns, sort and return unique list
    out: list[Path] = []
    for pat in patterns:
        out.extend(sorted(d.glob(pat)))
    # stable unique
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in out:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq

def open_climx_virtual_dataset(
        root_dir : Path
        
):      
        """
        Open the dataset with lazy loading.
        Divided Three "virtual" datasets
        
        -hist (targets + forcings)
        -train (targets + forcings) for non_ssp245 scenarios
        -test (targets + forcings) only for ssp245 scenario

        """

        d = root_dir 
        
        if not d.exists():
                raise MissingArtifactsError(f"Missing dataset directory: {d}")

        hist_files = _glob_sorted(d, ['*hist_train_*.nc'])
        train_files = _glob_sorted(d, ['*train_*.nc'])
        test_files = _glob_sorted(d, ['*test_forcings_ssp245.nc'])

        if not len(hist_files) == 2:
            raise MissingArtifactsError(f"No historical files found under {d} (expected '*hist_train*.nc').")
        if not len(train_files) == 2:
            raise MissingArtifactsError(f"No train files found under {d} (expected '*train*.nc', excluding hist).")
        if not len(test_files) == 1:
            raise MissingArtifactsError(f"Expected exactly one test forcings file under {d} (matching '*test_forcings_ssp245.nc'), found {len(test_files)}.")

        ds_hist = xr.open_mfdataset([str(p) for p in hist_files], combine='by_coords')
        ds_train = xr.open_mfdataset([str(p) for p in train_files], combine='by_coords')
        ds_test = xr.open_mfdataset([str(p) for p in test_files], combine='by_coords')

        return ClimXVirtualDataset(hist=ds_hist, train=ds_train, test_forcings=ds_test)