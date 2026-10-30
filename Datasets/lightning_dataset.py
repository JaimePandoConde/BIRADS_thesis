from pathlib import Path
from typing import Any

import pandas as pd
import pytorch_lightning as L
import torch
from sklearn.model_selection import train_test_split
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
        filter_train_asym: bool = False,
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
            # Removing BIRADS == 2
            split = filter_by_BIRADS(split, 2)
            # Saving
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
            if self.hparams.filter_train_asym:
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

class VinDrData(L.LightningDataModule):                    
    def __init__(
        self,
        predict_csv_path: str,
        full_size_dir: dict,
        predict_dir: dict,
        batch_size: int = 10,
        patch_size: int = 448,
        patch_step: int = 448,
        label_map: dict | None = None,
        predict_label_map: dict | None = None,
        predict_column_name: str = 'BIRADS',
        filter_train_asym: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str) -> None:
        if stage == 'fit':
            if self.hparams.label_map is None:
                self.hparams["label_map"] = {
                    "BI-RADS 1": 0,
                    "BI-RADS 3": 1,
                    "BI-RADS 4": 2,
                    "BI-RADS 5": 3,
                }
            if self.hparams.predict_label_map is None:
                self.hparams["predict_label_map"] = {1: 0, 3: 1, 4: 2, 5: 3}
            # Making sure there isn't any dataleakage
            self.df_train = pd.read_csv('./Reproducibility/train_full_size.csv', 
                                low_memory=False)
            if self.hparams.filter_train_asym:
                self.df_train = self.df_train[
                    ~self.df_train["finding_categories"].str.contains("Asymmetry")
                ].reset_index(drop = True)
            self.df_val = pd.read_csv('./Reproducibility/val_full_size.csv', 
                                low_memory=False)
            self.df_test = pd.read_csv('./Reproducibility/test_full_size.csv', 
                                low_memory=False)
            self.df_train = self.df_train[
                ~self.df_train["preprocessed_image_path"].isin(
                    pd.concat(
                        [
                            self.df_val["preprocessed_image_path"],
                            self.df_test["preprocessed_image_path"],
                        ],
                        ignore_index=True,
                    )
                )
            ].reset_index(drop = True)
            self.df_val = self.df_val[
                ~self.df_val["preprocessed_image_path"].isin(
                    self.df_test["preprocessed_image_path"]
                )
            ].reset_index(drop = True)
            # Getting class weights
            df = self.df_train
            self.hparams["class_weights"] = get_class_weights(
                df,
                "breast_birads",
                mapping=self.hparams.label_map,
            )
    
            # Getting moments (mean, std)
            m_path = Path('./Reproducibility/moments.pt')
            if m_path.exists():
                self.hparams["moments"] = torch.load(m_path)
                print("Mean and std of dataset imported as:", 
                      self.hparams["moments"])
            else:
                raise FileNotFoundError(f'Moments file not found at: {m_path}')
    
            # Setting training dataset
            self.train_ds = PatchesData(
                df,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=True,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = 'breast_birads',
                fix_size=True
            )
    
            # Setting validation dataset
            df_val = self.df_val
            self.val_ds = PatchesData(
                df_val,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = 'breast_birads',
                fix_size=True
            )
    
        if stage == 'test':
            df = self.df_test
            self.test_ds = PatchesData(
                df,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = 'breast_birads',
                fix_size=True
            )
        if stage == 'predict':
            df = pd.read_csv(self.hparams.predict_csv_path, low_memory=False)
            df = df[~df[self.hparams.predict_column_name].isin([0, 2])].reset_index(
                drop=True
            )
            self.predict_ds = PatchesData(
                df,
                self.hparams.predict_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.predict_label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = self.hparams.predict_column_name,
                fix_size=True,
                viewing=True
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
            batch_size=self.hparams.batch_size,
            num_workers=4,
            prefetch_factor=2
        )
class CustomData(VinDrData):
    def __init__(
        self,
        full_size_cvs_path: str,
        predict_csv_path: str,
        full_size_dir: dict,
        predict_dir: dict,
        seed: int = 42,
        batch_size: int = 14,
        patch_size: int = 448,
        patch_step: int = 448,
        label_map: dict | None = None,
        predict_label_map: dict | None = None,
        predict_column_name: str = 'BIRADS',
        full_size_column_name: str = 'BIRADS',
        val_test_percents: tuple[float, float] = (0.04, 0.02),
        filter_train_asym: bool = False,
    ):
        super().__init__(
            predict_csv_path,
            full_size_dir,
            predict_dir,
            batch_size,
            patch_size,
            patch_step,
            label_map,
            predict_label_map,
            predict_column_name,
            filter_train_asym
        )
        self.save_hyperparameters()

    def setup(self, stage: str) -> None:
        if stage == 'fit':
            if self.hparams.label_map is None:
                self.hparams["label_map"] = {
                    1: 0,
                    3: 1,
                    4: 2,
                    5: 3,
                }
            if self.hparams.predict_label_map is None:
                self.hparams["predict_label_map"] = {1: 0, 3: 1, 4: 2, 5: 3}
            # Getting full size ds
            df = pd.read_csv(self.hparams.full_size_cvs_path, 
                                low_memory=False)
            df["Mapped_BIRADS"] = df[self.hparams.full_size_column_name].map(
                self.hparams.label_map
            )
            df = df.dropna(subset=['Mapped_BIRADS']).reset_index(drop=True)
            self.df_train, df_temp = train_test_split(
                df,
                test_size=sum(self.hparams.val_test_percents),
                random_state=self.hparams.seed,
                stratify=df[self.hparams.full_size_column_name],
            )
            self.df_train, df_temp = (
                self.df_train.reset_index(drop=True),
                df_temp.reset_index(drop=True),
            )
            if self.hparams.filter_train_asym:
                self.df_train = self.df_train[
                    ~self.df_train["finding_categories"].str.contains("Asymmetry")
                ].reset_index(drop = True)
            self.df_val, self.df_test = train_test_split(
                df_temp,
                test_size=self.hparams.val_test_percents[1] / sum(self.hparams.val_test_percents),
                random_state=self.hparams.seed,
                stratify=df_temp[self.hparams.full_size_column_name],
            )
            self.df_val, self.df_test = (
                self.df_val.reset_index(drop=True),
                self.df_test.reset_index(drop=True),
            )
            # Getting class weights
            df = self.df_train
            self.hparams["class_weights"] = get_class_weights(
                df,
                self.hparams.full_size_column_name,
                mapping=self.hparams.label_map,
            )
    
            # Getting moments (mean, std)
            m_path = Path('./Reproducibility/moments.pt')
            if m_path.exists():
                self.hparams["moments"] = torch.load(m_path)
                print("Mean and std of dataset imported as:", 
                      self.hparams["moments"])
            else:
                raise FileNotFoundError(f'Moments file not found at: {m_path}')
    
            # Setting training dataset
            self.train_ds = PatchesData(
                df,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=True,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = self.hparams.full_size_column_name,
                fix_size=True
            )
    
            # Setting validation dataset
            df_val = self.df_val
            self.val_ds = PatchesData(
                df_val,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = self.hparams.full_size_column_name,
                fix_size=True
            )
    
        if stage == 'test':
            df = self.df_test
            self.test_ds = PatchesData(
                df,
                self.hparams.full_size_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = self.hparams.full_size_column_name,
                fix_size=True
            )
        if stage == 'predict':
            df = pd.read_csv(self.hparams.predict_csv_path, low_memory=False)
            df = df[~df[self.hparams.predict_column_name].isin([0, 2])].reset_index(
                drop=True
            )
            self.predict_ds = PatchesData(
                df,
                self.hparams.predict_dir,
                moments=self.hparams.moments,
                transforms=False,
                label_map=self.hparams.predict_label_map,
                patch_size = self.hparams.patch_size,
                patch_step = self.hparams.patch_step,
                column_name = self.hparams.predict_column_name,
                fix_size=True,
                viewing=True
            )
if __name__ == '__main__':
    data = VinDrPatchesData('../Dataset/CSV_Files/VinDr_mammo_new_patches.csv',
                            '../Dataset/CSV_Files/VinDr-Mammo_new.csv',
                            '../Dataset/CSV_Files/imagenes_medicas_grp.csv',
                            {'vindr-mammo': '../Dataset/VinDr-Mammo/'},
                            {'grp': '../Dataset/imagenes_medicas_grp/'})
    data.prepare_data()
    data.setup('fit')
    # data.setup('test')
    # data.setup('predict')
    # print(data.hparams)
    # print(getattr(data, 'predict_ds', "Doesn't exist."))
    # print(data.predict_dataloader())

    # data.hparams['predict_csv_path'] = '../Dataset/CSV_Files/grp_v2.csv'
    # data.hparams['predict_dir'] = {'grp_v2': '../Dataset/grp_v2/'}
    # data.setup('predict')
    # print(data.hparams)
    # print(getattr(data, 'predict_ds', "Doesn't exist."))
    # print(data.predict_dataloader())
