"""Classes to view reconstructed full size images from classified patches."""

from pathlib import Path

from Dataset.dataset_and_transforms import *


class ImageViewer:
    """Image reconstructor from patches."""
    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: dict[str, str],
        predictions_outputs: torch.Tensor,
        patch_size: int = 448,
        patch_step: int = 112,
    ) -> None:
        """Initialize an image viewer for reconstructing images from patches.

        Args:
            df (pd.DataFrame): DataFrame describing the images and their \
                patches.
            img_dir (dict[str, str]): Mapping of dataset names to directories.
            predictions_outputs (torch.Tensor): Model outputs and true labels \
                for each image.
            patch_size (int, optional): Height and width of each square patch.
                Defaults to 448.
            patch_step (int, optional): Distance between consecutive patch \
                positions.
                Defaults to 112.
        """
        self.ds = PatchesData(
            df, img_dir, viewing=True, patch_size=patch_size, 
            patch_step=patch_step
        )
        self.predictions_outputs = predictions_outputs
        self.patch_size = patch_size
        self.patch_step = patch_step

    def image_reconstuct(self, patches: torch.Tensor, ori_hight: int, 
                         ori_width: int) -> torch.Tensor:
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
        # Changing patches with findings to uniform red, blue or purple
        green_img = img[None, 1].expand(3, -1, -1)
        mask = img <= 1
        img = torch.where(mask, img, green_img + 0.05)
        img = img.clamp_(0.0, 1.0)
        return img

    def mark_patches(self, patches: torch.Tensor, idx: int) -> list[int]:
        """Function to mark patches channels with findings using a number >> 1

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            idx (int): Index of the image in the dataset.

        Returns:
            list: List of indices of the marked patches.
        """
        logits, _ = self.predictions_outputs[idx]
        preds = torch.argmax(logits, dim=-1).flatten().tolist()
        changed_patches_idx = []
        for i, label in enumerate(preds):
            match label:
                case 2:
                    channel = 2 # Drawing blue bounding shades for benign type
                case 3:
                    channel = 0 # Drawing red bounding shades for malignant type
                case _:  # Normal case, skip
                    continue
            patches[i][channel, :, :] = 1e5  # Just a large number to mark
            changed_patches_idx.append(i)
        return changed_patches_idx

    def mark_patches_to_save(self, patches: torch.Tensor, idx: int) -> list[int]:
        """Function to mark patches for saving with colored borders.

        Args:
            patches (torch.Tensor): Tensor of shape (n_patches, channels, \
                patch_height, patch_width) containing the image patches.
            idx (int): Index of the image in the dataset.

        Returns:
            list: List of indices of the marked patches.
        """
        logits, _ = self.predictions_outputs[idx]
        preds = torch.argmax(logits, dim=-1).flatten().tolist()
        changed_patches_idx = []
        for i, label in enumerate(preds):
            match label:
                case 2:
                    channel = 2  # Drawing blue bounding box for benign type
                case 3:
                    channel = 0  # Drawing red bounding box for malignant type
                case _:  # Normal case, skip
                    continue
            channels = [0, 1, 2]
            channels.remove(channel)
            # Adding colored borders
            patches[i][channel, [1, -2], 1:-1] = 1
            patches[i][channel, 1:-1, [1, -2]] = 1
            for c in channels:
                patches[i][c, [1, -2], 1:-1] = 0
                patches[i][c, 1:-1, [1, -2]] = 0
            changed_patches_idx.append(i)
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
        changed_patches_idx = self.mark_patches(patches, idx)
        img = self.image_reconstuct(patches, ori_hight, ori_width)
        fig, ax = plt.subplots(figsize=(img.shape[1] / 48, img.shape[2] / 48))
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title(f"True label: {label}")
        plt.show()
        if show_individuals:
            for i in changed_patches_idx:
                fig, ax = plt.subplots(
                    figsize=(patches[i].shape[1] / 48, patches[i].shape[2] / 48)
                )
                ax.imshow(patches[i].permute(1, 2, 0))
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
        to_save_patches = patches.clone()
        # Marking and reconstructing image
        changed_patches_idx = self.mark_patches_to_save(to_save_patches, idx)
        _ = self.mark_patches(patches, idx)
        img = self.image_reconstuct(patches, ori_hight, ori_width)
        # Saving image
        name = f'BIRADS_{label}'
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
        for i in range(len(self.ds)):
            self.save_imgs(i, dataset_name, saving_path)