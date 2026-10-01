import pandas as pd
import pytorch_lightning as L
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import Datasets.pytorch_dataset_and_transforms

class VinDrPatchesData(L.LightningDataModule):
    pass

if __name__ == '__main__':
    p = r"C:\Users\Jimmy\Documents\GitHub\Thesis\Dataset\CSV_Files\VinDr_mammo_new_patches.csv"
    df = pd.read_csv(p, low_memory=False)
    df = df[df['BIRADS'] != 0].reset_index(drop = True)
    df = df[['source_dataset','classification', 'BIRADS', 'preprocessed_image_path']]
    print(df.head())
    # df['stratify_combined'] = df['source_dataset'].astype(str) + '_' + df['classification'].astype(str)
    # print('DataFrame was set.')