from pathlib import Path
from typing import Any

import pandas as pd
import pytorch_lightning as L
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from Datasets.pytorch_dataset_and_transforms import Data, PatchesData
from Utils.data_functions import (
    filter_asymetries,
    filter_by_BIRADS,
    get_class_weights,
    moments_calculation,
    patches_df_split,
    patches_df_to_full_size_df,
)


class VinDrPatchesData(L.LightningDataModule):
    def __init__(
        self,
        patches_cvs_path: str,
        full_size_cvs_path: str,
        predict_csv_path: str,
        patches_dir: dict,
        predict_dir: dict,
        batch_size: int = 6,
        patch_size: int = 448,
        patch_step: int = 112,
        premade_splits: bool = False,
        val_test_percents: tuple[float, float] = (0.04, 0.02),
        split_seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()

    def prepare_data(self) -> None:
        if self.hparams.premade_splits:
            return
        df = pd.read_csv(self.hparams.patches_cvs_path, low_memory=False)
        splits = patches_df_split(
            df, self.hparams.val_test_percents, self.hparams.split_seed
        )
        names = ('train', 'val', 'test')
        Path('./Reproducibility').mkdir(exist_ok=True)
        for i, split in enumerate(splits):
            split.to_csv(f'./Reproducibility/{names[i]}_patches.csv', 
                         index=False)
            print(f'Saved {names[i]} patch split as .csv file.')
            full_size = patches_df_to_full_size_df(
                split, self.hparams.full_size_cvs_path
            )
            full_size.to_csv(f'./Reproducibility/{names[i]}_full_size.csv', 
                             index=False)
            print(f'Saved {names[i]} full size split as .csv file.')

    def setup(self, stage: str) -> None:
        if stage == 'fit':
            # Getting class weights
            df = pd.read_csv('./Reproducibility/train_patches.csv', 
                             low_memory=False)
            # Removing BIRADS == 2 and Asymetries findings
            df = filter_by_BIRADS(df, 2)
            df = filter_asymetries(df)
            self.hparams['class_weights'] = get_class_weights(df)

            # Getting moments (mean, std)
            m_path = Path('./Reproducibility/moments.pt')
            if m_path.exists():
                self.hparams["moments"] = torch.load(m_path)
                print("Mean and std of dataset imported as:", 
                      self.hparams["moments"])
            else:
                filtered_df = filter_by_BIRADS(df, -1)
                unnormalized = Data(filtered_df, self.hparams.patches_dir)
                self.hparams['moments'] = moments_calculation(unnormalized)
                torch.save(self.hparams['moments'], m_path)

            # Setting training dataset
            self.train_ds = Data(
                df,
                self.hparams.patches_dir,
                moments=self.hparams.moments,
                transforms=True,
            )

            # Setting validation dataset
            df_val = pd.read_csv('./Reproducibility/val_patches.csv', 
                                low_memory=False)
            df_val = filter_by_BIRADS(df_val, 2)
            self.val_ds = Data(
                df_val,
                self.hparams.patches_dir,
                moments=self.hparams.moments,
            )
        
        if stage == 'test':
            df = pd.read_csv('./Reproducibility/test_patches.csv', 
                             low_memory=False)
            self.test_ds = Data(
                df,
                self.hparams.patches_dir,
                moments=self.hparams.moments
            )
        if stage == 'predict':
            df = pd.read_csv(self.hparams.predict_csv_path, low_memory=False)
            df = df[df['BIRADS'] != 0].reset_index(drop =True)
            self.predict_ds = PatchesData(
                df,
                self.hparams.predict_dir,
                moments=self.hparams.moments,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                viewing=True,
            )

    def train_dataloader(self) -> Any:
        # Weighted random sampler to account for classes imbalance
        labels = [
            self.train_ds[i][1]
            for i in tqdm(
                range(len(self.train_ds)),
                desc="Getting weighted random sampler labels",
            )
        ]
        sampler_weights = self.hparams.class_weights[labels]
        sampler = WeightedRandomSampler(
                weights=sampler_weights,
                num_samples=len(sampler_weights),
                replacement=True # True = oversampling is allowed
            )
        return DataLoader(
            self.train_ds,
            self.hparams.batch_size,
            sampler=sampler,
            num_workers=4,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=True,
        )
    
    def val_dataloader(self) -> Any:
        return DataLoader(
            self.val_ds,
            self.hparams.batch_size,
            num_workers=4,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=True
        )
    def test_dataloader(self) -> Any:
        return DataLoader(
            self.test_ds,
            self.hparams.batch_size,
            num_workers=4,
            prefetch_factor=2,
        )
    
    def predict_dataloader(self) -> Any:
        return DataLoader(
            self.predict_ds,
            batch_size=1,
            collate_fn = lambda batch: batch[0],
            num_workers=0
        )
                    

if __name__ == '__main__':
    data = VinDrPatchesData('../Dataset/CSV_Files/VinDr_mammo_new_patches.csv',
                            '../Dataset/CSV_Files/VinDr-Mammo_new.csv',
                            '../Dataset/CSV_Files/imagenes_medicas_grp.csv',
                            {'vindr-mammo': '../Dataset/VinDr-Mammo/'},
                            {'grp': '../Dataset/imagenes_medicas_grp/'})
    data.prepare_data()
    data.setup('fit')
    data.setup('test')
    data.setup('predict')
    print(data.hparams)
    print(getattr(data, 'predict_ds', "Doesn't exist."))
    print(data.predict_dataloader())

    data.hparams['predict_csv_path'] = '../Dataset/CSV_Files/grp_v2.csv'
    data.hparams['predict_dir'] = {'grp_v2': '../Dataset/grp_v2/'}
    data.setup('predict')
    print(data.hparams)
    print(getattr(data, 'predict_ds', "Doesn't exist."))
    print(data.predict_dataloader())