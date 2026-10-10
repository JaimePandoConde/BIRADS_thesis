from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
)

from Architectures.classifiers import (
    Classifier,
    MaxViT,
    RegNety16,
    ResNet101,
    Swin,
    ViT,
)
from Datasets.lightning_dataset import VinDrPatchesData
from Full_image_viewers_from_patches.viewers import ImageViewer

if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    # Seting seeds for numpy, torch and python.random.
    seed = 42
    seed_everything(seed, workers=True)

    # trainer = Trainer(fast_dev_run=True)
    model = Swin(lr_patience=5)
    # Checkpoint
    saving_p = f"./model_checkpoints/{model.name}/"
    Path(saving_p).mkdir(parents=True, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=saving_p,
        save_top_k=2,
        save_last=True,
        monitor="val_f1",
        filename= "{epoch}-{val_acc:.2f}-{val_f1:.2f}",
        mode = 'max'
    )
    # Callbacks
    early_stopper = EarlyStopping('val_f1', patience=10, mode = 'max')
    # Progress bar
    progress_bar = RichProgressBar(
        metrics_format=".3e"  # This forces 3 decimal places in scientific notation (e.g., 1.234e-04)
    )
    trainer_callbacks = [checkpoint_callback, early_stopper, progress_bar]


    # Training
    trainer = Trainer(
        max_epochs=2,
        deterministic=True,
        precision="bf16-mixed",
        gradient_clip_val=100,
        num_sanity_val_steps=0,
        callbacks=trainer_callbacks,
    )
    #model = torch.compile(model, mode="reduce-overhead")
    # Datasets
    mammograms = VinDrPatchesData(
        "../Dataset/CSV_Files/VinDr_mammo_new_patches.csv",
        "../Dataset/CSV_Files/VinDr-Mammo_new.csv",
        "../Dataset/CSV_Files/imagenes_medicas_grp.csv",
        {"vindr-mammo": "../Dataset/VinDr-Mammo/"},
        {"grp": "../Dataset/imagenes_medicas_grp/"},
        premade_splits=True,
        split_seed=seed
    )
    trainer.fit(model, mammograms)
    trainer.test(model, mammograms)

# from pytorch_lightning.cli import LightningCLI

# checkpoint_callback = ModelCheckpoint(dirpath="my/path/", save_top_k=2, save_last=True,  monitor="val_loss")
# trainer = Trainer(callbacks=[checkpoint_callback])
# trainer.fit(model)

# # Access best and last model checkpoint directly from the callback
# print(checkpoint_callback.best_model_path)
# print(checkpoint_callback.last_model_path)
# # Or via the trainer
# print(trainer.checkpoint_callback.best_model_path)
# print(trainer.checkpoint_callback.last_model_path)
