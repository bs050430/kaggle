import torch
from torch.utils.data import Dataset, DataLoader
import time
import torch.nn as nn

class DummyDataset(Dataset):
    def __init__(self, size = 500):
        self.size = size
        self.x = torch.randn(size, 10)
        self.y = torch.randn(size, 1)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        time.sleep(0.005)
        return self.x[idx], self.y[idx]

def fit(num_workers):
    dataset = DummyDataset()
    loader = DataLoader(
        dataset,
        batch_size = 32,
        shuffle = True,
        num_workers = num_workers,
        pin_memory = torch.cuda.is_available()
    )

    model = nn.Linear(10,1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    start_time = time.time()

    for inputs, targets in loader:
        optimizer.zero_grad()
        output = model(inputs)
        loss = criterion(output, targets)
        loss.backward()
        optimizer.step()

    elapsed = time.time() - start_time
    print(f"when num_workers = {num_workers}, elapsed time = {elapsed}second")

if __name__ == '__main__':
    fit(0)
    fit(4)