import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from Datasets.pytorch_dataset_and_transforms import PatchesData


def moments_calculation(
    ds: Dataset, batch: int = 30
) -> tuple[list[float], list[float]]:
    """Calculates the mean and standard deviation of a dataset.

    Args:
        ds (Dataset): The pytorch dataset.
        batch (int, optional): The batch size. Defaults to 30.

    Returns:
        tuple[list[float], list[float]]: The calculated mean and standard \
            deviation.
    """
    means = []
    for btch in tqdm(DataLoader(ds, batch), desc="Moments calculation"):
        means.append(btch[0].mean(dim=(-2, -1), keepdim=True))

    m, std = (
        torch.concat(means, dim=0).mean(dim=(0, 2, 3)).tolist(),
        (torch.concat(means, dim=0).std(dim=(0, 2, 3)) * (
            len(means) ** 0.5)).tolist(),
    )  # By central limit theorem
    print("Moments were gotten as:", f"mean = {m}", f"{std=}")
    return m, std


def get_class_weights(df: pd.DataFrame) -> np.ndarray:
    """Calculates the class weights for a given DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame containing the class labels.

    Returns:
        np.ndarray: The calculated class weights.
    """
    counts = df['BIRADS'].value_counts()
    counts.index = counts.index.map({-1: 0, 1: 1, 3: 2, 4: 3, 5: 4})
    counts.sort_index(ascending=True, inplace=True)
    w = ((1/counts) / (1/counts).sum())
    print('Weights were got as:', w.to_list())
    return w.to_numpy()

def filter_df(df: pd.DataFrame):
    #Getting one index per each 10 patch set
    idx = range(int(df.shape[0]/10))
    idx = np.array(idx)*10
    birads = df.loc[idx, 'BIRADS'].reset_index(drop = True)
    return pd.DataFrame({'idx': idx, 'BIRADS': birads})

def split_df(df: pd.DataFrame, val_test_percents = (0.04, 0.01),
             seed: int = 42):
    idx_train, idx_temp = train_test_split(df,test_size=sum(val_test_percents),
                                           random_state=seed,
                                           stratify=df['BIRADS'])
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=val_test_percents[1] / sum(val_test_percents),
        random_state=seed,
        stratify=idx_temp["BIRADS"],
    )
    return (idx_train.idx.to_numpy(), 
            idx_val.idx.to_numpy(), 
            idx_test.idx.to_numpy())

def idx_to_patches_idx(idx: np.ndarray):
    offset = np.arange(0,10)
    idx = idx[:, None]
    new_idx = (idx + offset).flatten()
    return new_idx

def patches_df_split(df, val_test_percents: tuple[float, float] = (0.04, 0.01),
                     seed = 42):
    fil = filter_df(df)
    train, val, test = split_df(fil, val_test_percents, seed)
    id_train = idx_to_patches_idx(train)
    id_val = idx_to_patches_idx(val)
    id_test = idx_to_patches_idx(test)
    return (df.iloc[id_train,:].reset_index(drop = True), 
            df.iloc[id_val,:].reset_index(drop = True),
            df.iloc[id_test,:].reset_index(drop = True))

def patches_df_to_full_size_df(patches_df: pd.DataFrame,
                               full_size_df_dir = "../Dataset/CSV_Files/VinDr-Mammo_new.csv"):
    vindr_df = pd.read_csv(full_size_df_dir,
                           low_memory=False)
    paths = patches_df['raw_jpg_path']
    paths = paths.apply(
        lambda x: (
            str(x)
            .replace("jpg_images", "preprocessed_images")
            .replace(".jpg", "_0_0.jpg")
        )
    )
    return vindr_df[vindr_df["preprocessed_image_path"].isin(paths)].reset_index(
        drop=True
    )


if __name__ == '__main__':
    df = pd.read_csv(r"..\Dataset\CSV_Files\VinDr_mammo_new_patches.csv", 
                     low_memory=False)
    #df = df[(df['BIRADS'] != 2) & (df['BIRADS'] != -1)].reset_index(drop=True)
    # ds = PatchesData(df, {'vindr-mammo': '../Dataset/VinDr-Mammo'})
    # moments = moments_calculation(ds)
    # print(moments)
    # get_class_weights(df)
    (train_df, val_df, test_df) = patches_df_split(df)
    full_size_test = patches_df_to_full_size_df(test_df)
    print(full_size_test.head())