import pytorch_lightning as L
import torch
from matplotlib import pyplot as plt
from pytorch_lightning.callbacks import (
    BasePredictionWriter,
    ModelCheckpoint,
    ModelSummary,
)
from sklearn.metrics import classification_report
from torchmetrics.classification import (
    Accuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)
from torchvision.models import maxvit_t, swin_b, swin_v2_b, vit_b_16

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

class Classifier(L.LightningModule):
    def __init__(self,
                 num_classes: int = 5,
                 lr=1e-3,
                 weight_decay = 0.01,
                 lr_patience=4,
                 sched_milestone: int = 20):
        """General classifier base class, not intended to be used as a \
            standalone.

        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
        """
        super().__init__()
        self.save_hyperparameters()
        self.model = self.set_model()
        self.loss = torch.nn.CrossEntropyLoss()
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.train_f1 = MulticlassF1Score(num_classes=num_classes)
        self.val_f1 = MulticlassF1Score(num_classes=num_classes)
        self.test_f1 = MulticlassF1Score(num_classes=num_classes)
        self.confusion_matrix_test = MulticlassConfusionMatrix(num_classes)
        self.confusion_matrix_val = MulticlassConfusionMatrix(num_classes)
        self.confusion_matrix_pred = MulticlassConfusionMatrix(num_classes)
        self.validation_output = []
        self.test_output = []

    def set_model(self):
        # Model placeholder
        return torch.nn.Sequential(torch.nn.Flatten(),
                    torch.nn.Linear(448*448, 448),
                    torch.nn.ReLU(),
                    torch.nn.Linear(448, self.hparams.num_classes)) 

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(params=self.parameters(), 
                                      lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*1e-3)
        scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=2e-1, patience=self.hparams.lr_patience
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,[scheduler_cos, scheduler_plat],
            milestones=self.hparams.sched_milestone
            )
        print("Optimizer was set.")
        return {"optimizer": optimizer, "lr_scheduler": scheduler, 
                "monitor": "val_acc"}

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        preds = y_hat.argmax(dim=-1)
        self.train_acc(preds, y)
        self.train_f1(preds, y)
        values = {
            "train_loss": loss,
            "train_acc": self.train_acc,
            "train_f1": self.train_f1,
        }
        paired_vals = {"loss": loss, "acc": self.train_acc, "f1": self.train_f1}
        self.log_dict(values, prog_bar=True, on_step=True, on_epoch=True)
        self.log_dict(paired_vals, on_step=True, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        preds = y_hat.argmax(dim=-1)
        self.test_output.append((preds, y))
        self.test_acc(preds, y)
        self.test_f1(preds, y)
        self.confusion_matrix_test(preds, y)
        values = {"test_loss": loss, "test_acc": self.test_acc, 
                  "test_f1": self.test_f1}
        self.log_dict(values, prog_bar=True, on_step=True, on_epoch=True)

    def on_test_end(self):
        if len(self.test_output) > 1:
            preds, y = zip(*self.test_output)
            preds, y = torch.hstack(preds), torch.hstack(y)
        else:
            preds, y = self.test_output[0]
        print(
            classification_report(y.cpu().numpy(), preds.cpu().numpy(), 
                                  zero_division=0)
        )
        fig_, ax_ = self.confusion_matrix_test.plot()
        plt.show()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        preds = y_hat.argmax(dim=-1)
        self.validation_output.append((preds, y))
        self.val_acc(preds, y)
        self.val_f1(preds, y)
        values = {"val_loss": loss, "val_acc": self.val_acc, 
                  "val_f1": self.val_f1}
        paired_vals = {"loss": loss, "acc": self.val_acc, "f1": self.val_f1}
        self.log_dict(values, prog_bar=True, on_step=True, on_epoch=True)
        self.log_dict(paired_vals, on_step=True, on_epoch=True)

    def on_validation_epoch_start(self):
        self.validation_output.clear()
        self.confusion_matrix_val.reset()

    def on_validation_epoch_end(self):
        # Assuming len(validation output) > 1
        preds, y = zip(*self.validation_output)
        preds, y = torch.hstack(preds), torch.hstack(y)
        self.confusion_matrix_val(preds, y)

    def on_fit_end(self):
        fig_, ax_ = self.confusion_matrix_val.plot()
        plt.show()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        return torch.nn.Softmax(dim=-1)(self(x)), y


class Swin(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr=1e-3,
        weight_decay=0.01,
        lr_patience=4,
        sched_milestone: int = 20,
        version: int = 1,
    ):
        self.version = version
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )

    def set_model(self):
        # Changing classification output to num_classes labels
        model = swin_b()
        model.head = torch.nn.Linear(
            in_features=1024, out_features=self.hparams.num_classes,
            bias=True)
        print("Swin transformer model was set")
        return model


    # model.classifier[-1] = torch.nn.Linear(512, 5, bias =True)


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

# Dataloader performance boost

if __name__ == '__main__':
    model = Swin(version=1)
    # t = torch.rand((2,5))
    # print(t, torch.nn.Softmax(dim =-1)(t))
    print(model.model)
    