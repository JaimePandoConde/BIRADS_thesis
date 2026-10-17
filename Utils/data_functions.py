import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def moments_calculation(
    ds: Dataset, batch: int = 30
) -> torch.Tensor:
    """Calculates the mean and standard deviation of a dataset.

    Args:
        ds (Dataset): The pytorch dataset.
        batch (int, optional): The batch size. Defaults to 30.

    Returns:
        torch.Tensor: The calculated mean and standard \
            deviation per channel ((u_1, u_2, u_3), (s_1, s_2, s_3)).
    """
    img_shape = ds[0][0].shape[-1]
    means = []
    n = len(ds) * (img_shape ** 2) - 1
    loader = DataLoader(ds, batch, num_workers=4, prefetch_factor=2, persistent_workers=True)#, pin_memory=True)
    for btch in tqdm(loader, desc="Mean calculation"):
        means.append(btch[0].mean(dim=(-2, -1), keepdim=True))
    m = torch.concat(means, dim=0).mean(dim=(0, 2, 3))

    rss = torch.zeros((1,3,1,1))
    m_reshaped = m.view(1,3,1,1)
    for btch in tqdm(loader,desc='Std calculation'):
        rss += ((btch[0] - m_reshaped)**2).sum(dim=(0, 2, 3), keepdim=True)
    std = ((rss / n) ** 0.5).flatten()

    print("Moments were got as:", f"mean = {m}", f"{std=}")
    return torch.stack((m, std))


def get_class_weights(
    df: pd.DataFrame, column_name: str = "BIRADS", mapping: dict | None = None
) -> np.ndarray:
    """Calculates the class weights for a given DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame containing the class labels.
        column_name (str, optional): DataFrame column name to index for labels.
        mapping (dict | None, optional): DataFrame labels mapping. Defaults to \
        {-1: 0, 1: 1, 3: 2, 4: 3, 5: 4}.

    Returns:
        np.ndarray: The calculated class weights.
    """
    if mapping is None:
        mapping = {-1: 0, 1: 1, 3: 2, 4: 3, 5: 4}
    counts = df[column_name].value_counts()
    # Original labels to model codification labels 
    counts.index = counts.index.map(mapping)
    counts.sort_index(ascending=True, inplace=True)
    w = ((1/counts) / (1/counts).sum())
    print('Weights were got as:', w.to_list())
    return w.to_numpy()

def filter_df(df: pd.DataFrame, col_name: str = 'BIRADS'):
    #Getting one index per each 10 patch set
    idx = range(int(df.shape[0]/10))
    idx = np.array(idx)*10
    col = df.loc[idx, col_name].reset_index(drop = True)
    return pd.DataFrame({'idx': idx, col_name: col})

def split_df(df: pd.DataFrame, val_test_percents = (0.04, 0.02),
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

def patches_df_split(
    df, val_test_percents: tuple[float, float] = (0.04, 0.02), seed=42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

def filter_by_BIRADS(df, birads:int = -1):
    # Removing BIRADS == birads
    if birads == -1:
        return df[df['BIRADS'] != -1].reset_index(drop=True)
    filtered = filter_df(df) # Getting one index per each 10 in patches
    filtered = filtered[filtered['BIRADS'] != birads]
    # Recovering all idxs
    filtered_idx = idx_to_patches_idx(filtered["idx"].to_numpy())
    return df.iloc[filtered_idx,:].reset_index(drop=True)

def filter_asymetries(df):
    # Removing asymetries
    filtered = filter_df(df, 'finding_categories') # Getting one index per each 10 in patches
    filtered = filtered[~ filtered['finding_categories'].str.contains("Asymmetry")]
    # Recovering all idxs
    filtered_idx = idx_to_patches_idx(filtered["idx"].to_numpy())
    return df.iloc[filtered_idx,:].reset_index(drop=True)

if __name__ == '__main__':
    df = pd.read_csv(r"C:\Users\Jimmy\Documents\GitHub\Thesis\Dataset\CSV_Files\VinDr_mammo_new_patches.csv", low_memory=False)
    print(df.value_counts('BIRADS', sort=True, ascending = True))
    df = filter_by_BIRADS(df, 2)
    df2 = filter_by_BIRADS(df)

    print(df2.value_counts('BIRADS', ascending = True))
    print(df.value_counts('finding_categories', ascending = True))
    df3 = filter_asymetries(df)
    print(df3.value_counts('finding_categories', ascending = True))
    print(df3.head(100))
    print('Done')
