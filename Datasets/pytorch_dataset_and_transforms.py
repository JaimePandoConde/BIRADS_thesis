"""Dataset and transforms classes"""
import os
import random
from collections.abc import Callable
from functools import partial
from numbers import Number
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset
from torchvision.io import decode_image
from torchvision.transforms import v2


class GammaCorrection(v2.Transform):
    """Gamma correction class"""
    def __init__(self, gamma_var: float = 0.2, p: float = 0.5) -> None:
        """Gamma correction class to match human visual perception.

        Attributes:
            gamma_var: variability, gamma value will be chosen from \
            (1-gamma_var, 1+gamma_var).
            p: probablity of applying this transformation.
        """    
        self.gamma_var = gamma_var
        self.p = p
        super().__init__()
    def make_params(self, dummy_input: Any)->dict[str, bool | float]:
        """Function to create gamma parameter and boolean to condition the \
        transform application.

        Args:
            dummy_input: not needed input, argument here for parent class \
            compatibility.

        Returns:
            params (dict[str, bool | float]): dictionary with boolean and gamma value.
        """
        apply_transform = (torch.rand(size = (1,)) < self.p).item()
        # Sampling uniformly between (1 - gamma_var) and (1 + gamma_var)
        low = 1.0 - self.gamma_var
        high = 1.0 + self.gamma_var
        gamma = (torch.rand(size=(1,)) * (high - low) + low).item()
        params = {'apply_transform': apply_transform, 'gamma': gamma}
        return params

    def transform(self, inpt: torch.Tensor, 
                  params: dict[str, bool | float])->torch.Tensor:
        """Transformation application function.

        Args:
            inpt (torch.Tensor): input tensor.
            params (dict[bool, float]): boolean value for conditional \
            application and gamma value.

        Returns:
            output img (torch.Tensor): transformed input
        """        
        if not params['apply_transform']:
            return inpt
        else:
            # If input comes from resize, then it can have values out of bounds
            inpt = torch.clamp(inpt, 0.0, 1.0)
            return v2.functional.adjust_gamma(inpt, params['gamma'])

class Data(Dataset):
    """Dataset class"""
    def __init__(
        self,
        img_df: pd.DataFrame,
        imgs_dirs: dict[str, str],
        label_map: dict[int | str, int] | None = None,
        read_function: Callable[..., object] = decode_image,
        read_mode: str = "RGB",
        return_idx: bool = False,
        target_size: tuple[int, int] | None = None,
        moments: torch.Tensor | None = None,
        transforms: bool= False,
        column_name: str = "BIRADS",
    ) -> None:
        """Dataset initialization function

        Args:
            img_df (pd.DataFrame): images dataframe.
            imgs_dirs (dict[str, str]): dictionary with dataset name and \
            directory.
            label_map (dict[int | str, int] | None, optional): dictionary with \
            relabeling for sequential classes. Defaults to None, so labels \
            are remapped to {-1: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}.
            read_function (Callable[..., object], optional): image reading \
            function. Defaults to decode_image.
            read_mode (str, optional): reading format. Defaults to "RGB".
            return_idx (bool, optional): whether to return the dataset index. \
            Defaults to False.
            target_size (tuple[int] | None, optional): resizing dimensions. \
            Defaults to None.
            moments (Sequence[Sequence[float]] | None, optional): list with \
            means and stds. Defaults to None.
            transforms (bool, optional): whether to flip, rotate, color jitter \
            and gamma correct the image. Defaults to False.
            column_name (str, optional): DataFrame column name for label. \
            Defaults to "BIRADS".
        """        
        self.df = img_df
        self.img_dirs = imgs_dirs
        self.read_function = partial(read_function, mode=read_mode)
        self.label_map = {-1: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4} if label_map is None \
            else label_map
        self.return_idx = return_idx
        transforms_lst:list[v2.Transform] = [v2.ToDtype(dtype=torch.float32, 
                                                        scale=True)]
        self.column_name = column_name
        if target_size:
            transforms_lst.append(
                v2.Resize(target_size,
                          interpolation=v2.InterpolationMode.BICUBIC)
            )
        if transforms:
            degrees = 15.0
            assert isinstance(degrees, Number)
            transforms_lst += [
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
                v2.RandomApply(transforms = [v2.RandomRotation(degrees = degrees)],
                               p=0.5),
                GammaCorrection(p=0.5, gamma_var=0.5),
                v2.RandomApply(transforms = [v2.ColorJitter(brightness=0.05,
                                                            contrast=0.15,
                                                            saturation=0, 
                                                            hue=0)], p=0.5)
                ]
        if isinstance(moments, torch.Tensor):
            transforms_lst += [v2.Normalize(*moments, inplace=False)]

        self.transforms = v2.Compose(transforms_lst)

    def __len__(self) -> int:
        """Dataset lenght function.

        Returns:
            dataset lenght (int):
        """
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int] | \
        tuple[torch.Tensor, int, int]:
        """Function to access image in dataset.

        Args:
            idx (int): dataset index.

        Returns:
            Dataset output \
            (tuple[torch.Tensor, int] | tuple[torch.Tensor, int, int]): tuple \
            with transformed image, label and possiblly the dataset index too.
        """
        source = self.df.at[idx, "source_dataset"]
        img_path = os.path.join(
            self.img_dirs[source], self.df.at[idx, "preprocessed_image_path"]
        ).replace("\\", "/")
        label = self.label_map[self.df.at[idx, self.column_name]]
        img = self.read_function(img_path)
        # Scaling 0-1, converting to float32, and other transformations
        img = self.transforms(img)

        return (img, label, idx) if self.return_idx else (img, label)


class PatchesData(Data):
    """Patches dataset class"""

    def __init__(
        self,
        img_df: pd.DataFrame,
        imgs_dirs: dict[str, str],
        label_map: dict[int | str, int] | None = None,
        viewing: bool = False,
        patch_size: int = 448,
        patch_step: int = 112,
        read_function: Callable[..., object] = decode_image,
        read_mode: str = "RGB",
        target_size: tuple[int, int] | None = None,
        moments: torch.Tensor | None = None,
        transforms: bool = False,
        column_name: str = 'BIRADS',
        fix_size: bool= False,

    ) -> None:
        """Dataset class that splits images into patches.

        Args:
            img_df (pd.DataFrame): images dataframe.
            imgs_dirs (dict[str, str]): dictionary with dataset name and \
            directory.
            label_map (dict[int | str, int] | None, optional): dictionary with \
            relabeling for sequential classes. Defaults to None, so labels are \
            remapped to {-1: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}.
            viewing (bool): whether using dataset to reconstruct and view full \
            size image from patches. Defaults to False.
            patch_size (int): patch image size. Defaults to 448.
            patch_step (int): pixel displacement between consecutive patches. \
            Defaults to 112.
            read_function (Callable[..., object], optional): image reading \
            function. Defaults to decode_image.
            read_mode (str, optional): reading format. Defaults to "RGB".
            return_idx (bool, optional): whether to return the dataset index. \
            Defaults to True.
            target_size (tuple[int] | None, optional): resizing dimensions. \
            Defaults to None.
            moments (Sequence[Sequence[float]] | None, optional): list with \
            means and stds. Defaults to None.
            transforms (bool, optional): whether to flip, rotate, color jitter \
            and gamma correct the image. Defaults to False.
            column_name (str, optional): DataFrame column name for label. \
            Defaults to "BIRADS".
            fix_size (bool, optional): Whether to pad image to 
        """
        super().__init__(
            img_df,
            imgs_dirs,
            label_map,
            read_function,
            read_mode,
            return_idx=False,
            target_size=target_size,
            moments=moments,
            transforms=transforms,
            column_name=column_name
        )
        self.viewing = viewing
        self.patch_size = patch_size
        self.patch_step = patch_step
        self.fix_size = fix_size
        
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int] | \
        tuple[torch.Tensor, int, tuple[int, int]]:
        """Function to access image in dataset.

        Args:
            idx (int): dataset index.

        Returns:
            Dataset output \
            (tuple[torch.Tensor, int, int] | tuple[torch.Tensor, int]): tuple \
            with transformed image, label.
        """
        img, label = super().__getitem__(idx)
        _ , H, W = img.shape
        if self.fix_size:
            pad_w = 3920 - W
            pad_h = 3920 - H
        else:
            pad_w = self.patch_step - ((W - self.patch_size) % self.patch_step)
            pad_h = self.patch_step - ((H - self.patch_size) % self.patch_step)
        pad=(pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
        img = torch.nn.functional.pad(input=img, pad = pad,
                                      mode='constant', value=0)
        # Creating patches using unfold: [C, n_patches_h, n_patches_w, p, p]
        patches = img.unfold(1, self.patch_size, self.patch_step).unfold(
            2, self.patch_size, self.patch_step
        )
        # Reshaping to [Num_Patches, C, P_H, P_W]
        patches = (
            patches.contiguous()
            .view(3, -1, self.patch_size, self.patch_size)
            .permute(1, 0, 2, 3)
        )
        return (
            (patches, label)
            if not self.viewing
            else (patches, label, (H + pad_h, W + pad_w))
        )



if __name__ == '__main__':
    # Reproducibility seeds
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    # Testing dataset
    img_df = pd.read_csv(r"..\Dataset\CSV_Files\VinDr-Mammo_new.csv", 
                         low_memory=False)
    img_dirs = {"vindr-mammo": r"..\Dataset\VinDr-Mammo"}
    label_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    moments = torch.Tensor([
        [0.2217128425836563, 0.2217128425836563, 0.2217128425836563],
        [0.8422049880027771, 0.8422049880027771, 0.8422049880027771],
    ])
    ds = PatchesData(
        img_df=img_df,
        imgs_dirs=img_dirs,
        label_map=label_map,
        viewing=True,
        transforms=False,
        patch_step=448,
        target_size=(448, 448),
        moments=moments,
    )
    for i in range(1):
        result = ds[i]
        if len(result) == 3:
            imgs, label, dims = result
        else:
            imgs, label = result
            dims = None
        for j in range(imgs.shape[0]):
            plt.imshow(imgs[j].permute(1, 2, 0))
            plt.title(f"{label=}, {dims=}")
            plt.show()
