from pytorch_lightning import Trainer, seed_everything

seed_everything(42, workers=True)
# sets seeds for numpy, torch and python.random.
model = Model()
trainer = Trainer(deterministic=True)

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


# Compile the model
# model = torch.compile(model)
# Run with the Trainer
# trainer = L.Trainer()
# trainer.fit(model)

# Select precision + general pytorch prec
# trainer = Trainer(precision="bf16-mixed")

# DONE: SequentialLR scheduler (cosine + plateu), the earlystop goes in the experiment

# DONE: Weight decay 

# gradient clipping with a max norm of 100.0

# DONE: Dataloader performance boost