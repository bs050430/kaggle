import torch
from torch.utils.data import IterableDataset, get_worket_info
import xarray as xr
class GNNDailyIterableDataset(IterableDataset):
    def __init__(
        self,
        X: xr.Dataset,
        y: xr.Dataset,
        time_chunk: int = 30,
        pixel_batch: int = 4096,
        shuffle_time: bool = True,
        dtype: str = 'float32',
        seed: int = 0,
        ):

        

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else int(worker.id)
        num_workers = 1 if worker is None else int(worker.num_workers)

        rng = np.random.default_rng(seed + worker_id)
        
        
    
    def fit():
            
    
    def predict():
    
    
    def save():
    
    
    def load():
        