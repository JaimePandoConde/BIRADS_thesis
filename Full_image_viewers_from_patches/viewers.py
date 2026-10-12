"""Classes to view reconstructed full size images from classified patches."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm

from Datasets.pytorch_dataset_and_transforms import PatchesData


class ImageViewer:
    """Image reconstructor from patches."""
    def __init__(
        self,
        df: pd.DataFrame | None,
        img_dir: dict[str, str] | None,
        predictions_outputs: list[tuple[torch.Tensor, int]],
        ds: PatchesData | None = None,
        patch_size: int = 448,
        patch_step: int = 112,
        denomalization_moments: torch.Tensor | None = None
    ) -> None:
        """Initialize an image viewer for reconstructing images from patches.

        Args:
            df (pd.DataFrame): DataFrame describing the images and their \
                patches.
            img_dir (dict[str, str]): Mapping of dataset names to directories.
            predictions_outputs (list[tuple[torch.Tensor, int]]): Model outputs\
                and true labels for each image.
            ds (PatchesData, optional): Already implemented dataset
            patch_size (int, optional): Height and width of each square patch.
                Defaults to 448.
            patch_step (int, optional): Distance between consecutive patch \
                positions.
                Defaults to 112.
            denomalization_moments (torch.Tensor, optional): Mean and Std to remap pixel values to [0,1]
        """
        if ds:
            self.ds = ds
        else:
            self.ds = PatchesData(
            df, img_dir, viewing=True, patch_size=patch_size, 
            patch_step=patch_step
            )
        self.predictions_outputs = predictions_outputs
        self.patch_size = patch_size
        self.patch_step = patch_step
        self.denomalization_moments = denomalization_moments

    def image_reconstuct(
        self,
        patches: torch.Tensor,
        ori_hight: int,
        ori_width: int,
    ) -> torch.Tensor:
        """Image reconstruction from patches.

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            ori_hight (int): Original height of the image.
            ori_width (int): Original width of the image.

        Returns:
            torch.Tensor: Reconstructed image tensor.
        """
        n_patches = patches.shape[0]
        kernel_size, stride = self.patch_size, self.patch_step
        # Collapsing dimensions as (# patches, channels x hight x width)
        patches = patches.reshape(n_patches, -1).permute(
            1, 0
        )
        # Overlapped patches  
        overlapped = torch.nn.functional.fold(
            patches,
            output_size=(ori_hight, ori_width),
            kernel_size=kernel_size,
            stride=stride,
        )
        # Overlapped count  
        overlap_counter = torch.nn.functional.fold(
            torch.ones_like(patches),
            output_size=(ori_hight, ori_width),
            kernel_size=kernel_size,
            stride=stride,
        )  
        img = overlapped / overlap_counter
        return img

    def colored_img_reconstruct(
        self,
        patches: torch.Tensor,
        ori_hight: int,
        ori_width: int,
        uncolored_img: torch.Tensor,
        ) -> torch.Tensor:
        """Colored image reconstruction from patches.

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            ori_hight (int): Original height of the image.
            ori_width (int): Original width of the image.
            uncolored_img (torch.Tensor): Full size original image

        Returns:
            torch.Tensor: Reconstructed colored image tensor.
        """
        img = self.image_reconstuct(patches, ori_hight, ori_width)
        # Changing patches with findings to uniform red, green or blue
        ori_img = uncolored_img
        mask = img <= 1
        img = torch.where(mask, img, ori_img + 0.05)
        img = img.clamp_(0.0, 1.0)
        return img

    def mark_patches(self, patches: torch.Tensor, idx: int
                     ) -> list[int]:
        """Function to mark patches channels with findings using a number >> 1

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            idx (int): Index of the image in the dataset.

        Returns:
            list (int): List with indices of the marked patches.
        """
        probs, _ = self.predictions_outputs[idx]
        preds = torch.argmax(probs, dim=-1).flatten().tolist()
        changed_patches_idx = []
        for i, label in enumerate(preds):
            match label:
                case 2:
                    channel = 1 # Drawing green bounding shade for BIRADS 3
                case 3:
                    channel = 2 # Drawing blue bounding shade for BIRADS 4
                case 4:
                    channel = 0 # Drawing red bounding shade for BIRADS 5
                case _:  # Normal or background cases, skip
                    continue
            changed_patches_idx.append(i)
            patches[i][channel, :, :] = 1e5  # Just a large number to mark
        return changed_patches_idx

    def mark_patches_to_save(self, patches: torch.Tensor, idx: int
                             ) -> list[int]:
        """Function to mark patches for saving with colored borders.

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            idx (int): Index of the image in the dataset.

        Returns:
            list (int): List with indices of the marked patches.
        """
        probs, _ = self.predictions_outputs[idx]
        preds = torch.argmax(probs, dim=-1).flatten().tolist()
        changed_patches_idx = []
        for i, label in enumerate(preds):
            match label:
                case 2:
                    channel = 1 # Drawing green bounding box for BIRADS 3
                case 3:
                    channel = 2 # Drawing blue bounding box for BIRADS 4
                case 4:
                    channel = 0 # Drawing red bounding box for BIRADS 5
                case _:  # Normal case, skip
                    continue
            changed_patches_idx.append(i)
            patches[i][:, [1, -2], 1:-1] = 0
            patches[i][:, 1:-1, [1, -2]] = 0
            # Adding colored borders
            patches[i][channel, [1, -2], 1:-1] = 1
            patches[i][channel, 1:-1, [1, -2]] = 1

        return changed_patches_idx

    def im_show(self, idx: int, show_individuals: bool = False) -> None:
        """Display the reconstructed image with marked patches.

        Args:
            idx (int): Index of the image in the dataset.
            show_individuals (bool, optional): Whether to display individual \
                patches. Defaults to False.
        """
        results = self.ds[idx]
        assert len(results) > 2
        patches, label, (ori_hight, ori_width) = results
        if isinstance(self.denomalization_moments, torch.Tensor):
            mean = float(self.denomalization_moments[0][0])
            std = float(self.denomalization_moments[1][0])
            patches = ((patches * std) + mean).clamp(0.,1.)
        patches_copy = patches.clone().detach()
        ori_img = self.image_reconstuct(patches, ori_hight, ori_width)
        _ = self.mark_patches(patches, idx)
        changed_patches_idx = self.mark_patches_to_save(patches_copy, idx)
        img = self.colored_img_reconstruct(patches, ori_hight, 
                                           ori_width, ori_img)
        fig, ax = plt.subplots()
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title(f"True label: {label}")
        plt.show()
        if show_individuals:
            for i in changed_patches_idx:
                fig, ax = plt.subplots()
                ax.imshow(patches_copy[i].permute(1, 2, 0))
                plt.show()

    def save_imgs(
        self,
        idx: int,
        dataset_name: str= "vindr-mammo",
        saving_path: str =r"./classified_imgs/"
    ) -> None:
        """Save the reconstructed image and its marked patches to disk.

        Args:
            idx (int): Index of the image in the dataset.
            dataset_name (str, optional): Name of the dataset. \
                Defaults to "vindr-mammo".
            saving_path (str, optional): Path where the images will be saved. \
                Defaults to "./classified_imgs/".
        """
        results = self.ds[idx]
        assert len(results) > 2
        patches, label, (ori_hight, ori_width) = results
        if isinstance(self.denomalization_moments, torch.Tensor):
            mean = float(self.denomalization_moments[0][0])
            std = float(self.denomalization_moments[1][0])
            patches = ((patches * std) + mean).clamp(0.,1.)
        to_save_patches = patches.clone()
        # Marking and reconstructing image
        ori_img = self.image_reconstuct(patches, ori_hight, ori_width)
        changed_patches_idx = self.mark_patches_to_save(to_save_patches, idx)
        _ = self.mark_patches(patches, idx)
        img = self.colored_img_reconstruct(patches, ori_hight, 
                                           ori_width, ori_img)
        # Saving image
        name = f'BIRADS_{label if label == 1 else label + 1}'
        path = Path(saving_path + f"{dataset_name}/" + 
                    f"{name}_annotated/{idx}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(path, img.permute(1, 2, 0).numpy())
        # Saving image patches
        for id in changed_patches_idx:
            path = Path(
                saving_path
                + f"{dataset_name}/"
                + f"{idx}_patches/{name}_{idx}_patch_{id}.png"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(path, to_save_patches[id].permute(1, 2, 0).numpy())

    def save_all(
        self,
        dataset_name: str= "vindr-mammo",
        saving_path: str =r"./classified_imgs/"
    ) -> None:
        """Save all reconstructed images and its marked patches to disk.
        
        Args:
            dataset_name (str, optional): Name of the dataset. \
                Defaults to "vindr-mammo".
            saving_path (str, optional): Path where the images will be saved. \
                Defaults to "./classified_imgs/".
        """
        for i in tqdm(range(len(self.ds)),'Saving classified images'):
            self.save_imgs(i, dataset_name, saving_path)

if __name__ == '__main__':
    # Reproducibility seeds
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    
    # Testing dataset
    img_df = pd.read_csv(Path(r"..\Dataset\CSV_Files\VinDr-Mammo_new.csv"), 
                         low_memory=False)
    img_dirs = {"vindr-mammo": r"..\Dataset\VinDr-Mammo"}
    label_map = {-1: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}
    moments = [
        [0.2217128425836563, 0.2217128425836563, 0.2217128425836563],
        [0.8422049880027771, 0.8422049880027771, 0.8422049880027771],
    ]
    n = 10
    ds = PatchesData(
        img_df=img_df.sample(n, random_state=0).reset_index(drop = True),
        imgs_dirs=img_dirs,
        label_map=label_map,
        viewing=True,
        patch_step=224,
        patch_size=448,
        moments=moments,
    )
    shapes_lab = []
    for i in range(n):
        result = ds[i]
        if len(result) == 3:
            imgs, label, dims = result
        else:
            imgs, label = result
            dims = None
        shapes_lab.append((imgs.shape, label))
    fake_outputs = [(torch.rand((x[0][0], 5)), x[1]) for x in shapes_lab]
    viewer = ImageViewer(
        img_df.sample(n, random_state=0).reset_index(drop=True),
        img_dirs,
        fake_outputs,
        patch_step=224,
    )
    for i in range(n):
        viewer.im_show(i, False)
    #viewer.save_all()