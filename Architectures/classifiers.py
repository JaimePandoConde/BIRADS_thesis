import enum
import itertools

import pytorch_lightning as L
import torch
import torchvision
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report
from torch import nn
from torchmetrics.classification import (
    Accuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)
from torchvision.models import (
    RegNet_Y_16GF_Weights,
    ResNet101_Weights,
    maxvit_t,
    regnet_y_16gf,
    resnet101,
    swin_b,
    swin_v2_b,
    vit_b_16,
)

from Utils.schedulers import ConsecutiveScheduler


class Classifier(L.LightningModule):
    def __init__(self,
                 num_classes: int = 5,
                 lr: float = 1e-3,
                 weight_decay: float = 0.01,
                 lr_patience: int = 4,
                 sched_milestone: int = 20):
        """General classifier base class, not intended to be used as a \
            standalone.

        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__()
        self.save_hyperparameters()
        self.model = self.set_model()
        self.loss = nn.CrossEntropyLoss()
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.train_f1 = MulticlassF1Score(num_classes=num_classes)
        self.val_f1 = MulticlassF1Score(num_classes=num_classes)
        self.test_f1 = MulticlassF1Score(num_classes=num_classes)
        self.confusion_matrix_test = MulticlassConfusionMatrix(num_classes)
        self.confusion_matrix_validation = MulticlassConfusionMatrix(num_classes)
        # Background and BIRADS == 0 are considered as the same category now
        self.confusion_matrix_predict = MulticlassConfusionMatrix(num_classes-1) 
        self.validation_output = []
        self.test_output = []
        self.predict_output = []

    def set_model(self) -> nn.Module:
        """Model setter, to be implemented in subclasses.

        Returns:
            nn.Module: The initialized model.
        """
        # Model placeholder (MLP)
        return nn.Sequential(
            nn.Flatten(), torchvision.ops.MLP(3*448**2, 
                                              [448, self.hparams.num_classes])
        )

    def forward(self, x):
        # Applying softmax to get probabilities when predicting
        return nn.Softmax(dim=-1)(self.model(x))

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(params=self.parameters(), 
                                      lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        self.scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer,
            start_factor=0.01,
            total_iters=10)
        self.scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*0.1)
        self.scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.2, 
            patience=self.hparams.lr_patience
        )
        self.seq = ConsecutiveScheduler(
            optimizer,
            schedulers=[self.scheduler_warmup, self.scheduler_cos, self.scheduler_plat],
            milestones=[10, 10 + self.hparams.sched_milestone]
        )
        print("Optimizer was set.")
        return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": self.seq, "interval": "epoch",
                         "monitor": "val_f1"}
        }

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(metric)

    def _shared_eval_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.loss(y_hat, y)
        preds = y_hat.argmax(dim=-1)
        return y, preds, loss
    
    def training_step(self, batch, batch_idx):
        y, preds, loss = self._shared_eval_step(batch, batch_idx)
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
    def on_train_epoch_end(self) -> None:
        lr_x1000 = self.optimizers().optimizer.param_groups[0]["lr"] * 1000
        self.log(
            "lr_x1e3",
            lr_x1000,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
        )
    def validation_step(self, batch, batch_idx):
        y, preds, loss = self._shared_eval_step(batch, batch_idx)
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
        self.confusion_matrix_validation.reset()

    def on_validation_epoch_end(self):
        # Assuming len(validation output) > 1
        preds, y = zip(*self.validation_output)
        preds, y = torch.hstack(preds), torch.hstack(y)
        self.confusion_matrix_validation(preds, y)

    def on_fit_end(self):
        _fig, _ax = self.confusion_matrix_validation.plot(
            labels=[
                "Background",
                "BIRADS 1",
                "BIRADS 3",
                "BIRADS 4",
                "BIRADS 5",
            ]
        )
        plt.title('Validation confusion matrix')
        plt.show()

    def test_step(self, batch, batch_idx):
        y, preds, loss = self._shared_eval_step(batch, batch_idx)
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
        labels_names = [
            "Background",
            "BIRADS 1",
            "BIRADS 3",
            "BIRADS 4",
            "BIRADS 5",
        ]
        print(
            classification_report(
                y.cpu().numpy(),
                preds.cpu().numpy(),
                zero_division=0,
                target_names=labels_names,
            )
        )
        _fig, _ax = self.confusion_matrix_test.plot(labels=labels_names)
        plt.title('Test confusion matrix')
        plt.show()
        self.test_output.clear()
        self.confusion_matrix_test.reset()

    def full_size_predict(self):
        full_size_preds = torch.zeros(
            len(self.predict_output), dtype=torch.long, device=self.device
        )
        labels = torch.zeros_like(full_size_preds)
        for i, (probs, label) in enumerate(self.predict_output):
            # Conditional classification by higher BIRADS severity in image
            preds = probs.argmax(dim = -1).view(-1)
            if 4 in preds:
                full_size_preds[i] = 3
            elif 3 in preds:
                full_size_preds[i] = 2
            elif 2 in preds:
                full_size_preds[i] = 1
            labels[i] = torch.as_tensor(label, 
                                        device=self.device) - 1
        return full_size_preds, labels


    def on_predict_start(self):
        self.predict_output.clear()
        self.confusion_matrix_predict.reset()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y, _padding = batch
        preds = self(x)
        self.predict_output.append((preds, y))

    def on_predict_end(self):
        preds, y = self.full_size_predict()
        labels_names = ['BIRADS 1', 'BIRADS 3', 'BIRADS 4', 'BIRADS 5']
        print(
            classification_report(y.cpu().numpy(), preds.cpu().numpy(),
                                  zero_division=0, target_names=labels_names)
        )
        self.confusion_matrix_predict(preds, y)
        _fig, _ax = self.confusion_matrix_predict.plot(labels=labels_names)
        plt.title('Predict confusion matrix')
        plt.show()
    
class Swin(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        lr_patience: int = 4,
        sched_milestone: int = 20,
        version: int = 1):
        """Swin transformer classfier.
        
        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler change \
                from cosine to plateu type. Defaults to 20.
            version (int, optional): Version of the model. Defaults to 1.
        """
        self.version = version
        self.name = f'Swin_{version}'
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )

    def set_model(self) -> nn.Module:
        """Sets the Swin transformer model based on the specified version.

        Raises:
            ValueError: If an invalid version is specified.

        Returns:
            nn.Module: The initialized model.
        """
        # Changing classification output to num_classes labels
        if self.version == 1:
            model = swin_b(weights = 'IMAGENET1K_V1')
        elif self.version == 2:
            model = swin_v2_b(weights='IMAGENET1K_V1')
        else:
            raise ValueError("Invalid version specified. Use 1 or 2.")
        model.head = nn.Linear(
            in_features=1024, out_features=self.hparams.num_classes,
            bias=True)
        print("Swin transformer model was set")
        return model
    
class ViT(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        lr_patience: int = 4,
        sched_milestone: int = 20):
        """ViT transformer classfier.
        
        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )
        self.name = 'ViT'

    def set_model(self) -> nn.Module:
        """Sets the ViT transformer model.

        Returns:
            nn.Module: The initialized model.
        """
        # Changing classification output to num_classes labels
        model = vit_b_16(image_size = 448, 
                         num_classes = self.hparams.num_classes)
        print("ViT transformer model was set")
        return model
    
class MaxViT(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        lr_patience: int = 4,
        sched_milestone: int = 20):
        """MaxViT transformer classfier.
        
        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )
        self.name = 'MaxViT'

    def set_model(self) -> nn.Module:
        """Sets the MaxViT transformer model.

        Returns:
            nn.Module: The initialized model.
        """
        # Changing classification output to num_classes labels
        model = maxvit_t(input_size = (448,448),
                         num_classes = self.hparams.num_classes)
        print("MaxViT transformer model was set")
        return model
    
class RegNety16(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        lr_patience: int = 4,
        sched_milestone: int = 20):
        """RegNety16 transformer classfier.
        
        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )
        self.name = 'RegNety16'

    def set_model(self) -> nn.Module:
        """Sets the RegNety16 transformer model.

        Returns:
            nn.Module: The initialized model.
        """
        # Changing classification output to num_classes labels
        model = regnet_y_16gf(weights = RegNet_Y_16GF_Weights.IMAGENET1K_SWAG_E2E_V1)
        model.fc = nn.Linear(
            in_features=3024, out_features=self.hparams.num_classes,
            bias=True)
        print("RegNety16 model was set")
        return model
    
class ResNet101(Classifier):
    def __init__(
        self,
        num_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        lr_patience: int = 4,
        sched_milestone: int = 20):
        """RegNety16 transformer classfier.
        
        Args:
            num_classes (int, optional): Classes amount. Defaults to 5.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(
            num_classes=num_classes,
            lr=lr,
            weight_decay=weight_decay,
            lr_patience=lr_patience,
            sched_milestone=sched_milestone,
        )
        self.name = 'ResNet101'

    def set_model(self) -> nn.Module:
        """Sets the ResNet101 transformer model.

        Returns:
            nn.Module: The initialized model.
        """
        # Changing classification output to num_classes labels
        model = resnet101(ResNet101_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(
            in_features=2048, out_features=self.hparams.num_classes,
            bias=True)
        print("ResNet101 model was set")
        return model

class HeadMLP(nn.Module):
    def __init__(
        self,
        backbone: torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit,
        patches_per_img: int = 81,
        num_classes: int = 4,
    ):
        super().__init__()
        # Getting pre-trained model backbone
        self.backbone = backbone
        self.patches_per_img = patches_per_img
        self.num_classes = num_classes
        last_layer = list(backbone.named_modules())[-1]
        self.out_features = last_layer[1].in_features
        self.backbone.set_submodule(last_layer[0], nn.Identity())

        # Freezing backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Adding classification MLP and Head
        self.mlp = torchvision.ops.MLP(
            self.out_features * self.patches_per_img,
            [512, 512],
            norm_layer=nn.LayerNorm,
            activation_layer=nn.GELU,
            dropout=0.1,
        )
        self.head = nn.Linear(512, self.num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor):
        batch_size, _, c, w, h = x.size()
        reshaped_x = x.reshape(-1, c, w, h)
        with torch.no_grad():
            features = self.backbone(reshaped_x)
        reshaped_features = features.reshape(batch_size, -1)
        y = self.mlp(reshaped_features)
        return self.head(y)

class UnfrozenHeadMLP(nn.Module):
    def __init__(
        self,
        backbone: torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit,
        patches_per_img: int = 81,
        num_classes: int = 4,
    ):
        super().__init__()
        # Getting pre-trained model backbone
        self.backbone = backbone
        self.patches_per_img = patches_per_img
        self.num_classes = num_classes
        last_layer = list(backbone.named_modules())[-1]
        self.out_features = last_layer[1].in_features
        self.backbone.set_submodule(last_layer[0], nn.Identity())

        # Adding classification MLP and Head
        self.mlp = torchvision.ops.MLP(
            self.out_features * self.patches_per_img,
            [512, 512],
            norm_layer=nn.LayerNorm,
            activation_layer=nn.GELU,
            dropout=0.1,
        )
        self.head = nn.Linear(512, self.num_classes)


    def forward(self, x: torch.Tensor):
        batch_size, _, c, w, h = x.size()
        reshaped_x = x.reshape(-1, c, w, h)
        features = self.backbone(reshaped_x)
        reshaped_features = features.reshape(batch_size, -1)
        y = self.mlp(reshaped_features)
        return self.head(y)

class DoubleModelMLP(nn.Module):
    def __init__(
        self,
        backbone_1: torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit,
        backbone_2: torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit,
        patches_per_img: int = 81,
        num_classes: int = 4,
        freeze_backbones: bool = True
    ):
        super().__init__()
        # Getting pre-trained model backbones
        self.backbone_1 = backbone_1
        self.backbone_2 = backbone_2
        self.patches_per_img = patches_per_img
        self.num_classes = num_classes
        last_layer_1 = list(backbone_1.named_modules())[-1]
        self.out_features_1 = last_layer_1[1].in_features
        self.backbone_1.set_submodule(last_layer_1[0], nn.Identity())
        last_layer_2 = list(backbone_2.named_modules())[-1]
        self.out_features_2 = last_layer_2[1].in_features
        self.backbone_2.set_submodule(last_layer_2[0], nn.Identity())
        self.freeze_backbones = freeze_backbones
        # Freezing backbones
        if freeze_backbones:
            for backbone in [self.backbone_1, self.backbone_2]:
                for param in backbone.parameters():
                    param.requires_grad = False

        # Linear layers for further features concatenation
        self.linear_1 = nn.Sequential(
            nn.Linear(self.out_features_1 * self.patches_per_img, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.linear_2 = nn.Sequential(
            nn.Linear(self.out_features_2 * self.patches_per_img, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Adding classification MLP and Head
        self.mlp = torchvision.ops.MLP(
            1024,
            [512, 512],
            norm_layer=nn.LayerNorm,
            activation_layer=nn.GELU,
            dropout=0.1,
        )
        self.head = nn.Linear(512, self.num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbones:
            for backbone in [self.backbone_1, self.backbone_2]:
                backbone.eval()
        return self

    def forward(self, x: torch.Tensor):
        batch_size, _, c, w, h = x.size()
        reshaped_x = x.reshape(-1, c, w, h)
        if self.freeze_backbones:
            with torch.no_grad():
                features_1 = self.backbone_1(reshaped_x)
                features_2 = self.backbone_2(reshaped_x)
        else:
            features_1 = self.backbone_1(reshaped_x)
            features_2 = self.backbone_2(reshaped_x)
        reshaped_features_1 = features_1.reshape(batch_size, -1)
        reshaped_features_2 = features_2.reshape(batch_size, -1)
        reshaped_features_1 = self.linear_1(reshaped_features_1)
        reshaped_features_2 = self.linear_2(reshaped_features_2)
        reshaped_features = torch.concat(
            [reshaped_features_1, reshaped_features_2], dim=1
        )
        y = self.mlp(reshaped_features)
        return self.head(y)
    
class ConvHead(nn.Module):
    def __init__(
        self,
        backbones: tuple[torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit,
        torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit] |
        tuple[torch.nn.Module
        | torchvision.models.SwinTransformer
        | torchvision.models.VisionTransformer
        | torchvision.models.ResNet
        | torchvision.models.MaxVit],
        patches_per_img: int = 81,
        num_classes: int = 4,
        freeze_backbones: bool = True
    ):
        super().__init__()
        # Getting pre-trained model backbones
        self.backbones = backbones
        self.patches_per_img = patches_per_img
        self.num_classes = num_classes
        last_layers = []
        self.out_features = []
        for i, backbone in enumerate(self.backbones):
            last_layers.append(list(backbones[i].named_modules())[-1])
            self.out_features.append(last_layers[i][1].in_features)
            self.backbones[i].set_submodule(last_layers[i][0], nn.Identity())
        self.freeze_backbones = freeze_backbones
        # Freezing backbones
        if freeze_backbones:
            for backbone in self.backbones:
                for param in backbone.parameters():
                    param.requires_grad = False
        # Depth-wise convolution across patches dimension
        self.classifier = nn.Sequential(
            nn.Conv1d(sum(self.out_features), 1024, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(1024, 512, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbones:
            for backbone in self.backbones:
                backbone.eval()
        return self

    def forward(self, x: torch.Tensor):
        batch_size, p, c, w, h = x.size()
        reshaped_x = x.reshape(-1, c, w, h)
        features = []
        for backbone in self.backbones:
            first_param = next(backbone.parameters())
            backbone_input = reshaped_x.to(dtype=first_param.dtype)
            device_type = first_param.device.type
            with torch.amp.autocast(device_type=device_type, enabled=False):
                if self.freeze_backbones:
                    with torch.no_grad():
                        features.append(
                            backbone(backbone_input).reshape(batch_size, p, -1)
                        )
                else:
                    features.append(
                        backbone(backbone_input).reshape(batch_size, p, -1)
                    )
        # Concatenating along patches dimension                  
        if len(features) > 1:
            features = (torch.concat(
                features, dim=1
            ),)
        # (B, P, D) -> (B, D, P)
        y = self.classifier(features[0].transpose(1,2))
        return y
    
class FullSizeClassifier(Classifier):
    def __init__(self,
                 patch_trained_model: str | None,
                 patch_trained_name: str = 'Swin',
                 patches_per_image: int = 81,
                 num_classes: int = 4,
                 lr: float = 0.0001,
                 weight_decay: float = 0.01,
                 lr_patience: int = 4,
                 sched_milestone: int = 20):
        """Full size classifier class.
    
        Args:
            patch_trained_model (str or None): Path to pretrained patch model. \
            If None model is initialized with random backbone weigths, this is \
            for future correct full model weights loading.
            patch_trained_name (str): Name of pretrained model. Defaults to \
            'Swin'.
            patches_per_image (int, optional): Expected amount of patches per \
            image. Defaults to 9 x 9 = 81.
            num_classes (int, optional): Classes amount. Defaults to 4.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(num_classes, lr,weight_decay, lr_patience, sched_milestone)
        self.save_hyperparameters()
        self.name = 'HeadMLP_' + patch_trained_name
        self.confusion_matrix_predict = MulticlassConfusionMatrix(num_classes)

    def set_model(self) -> nn.Module:
        """Model setter.
    
        Returns:
            nn.Module: The initialized model.
        """
        # Loading pre-trained patches model
        match self.hparams.patch_trained_name:
            case 'Swin': backbone = swin_b(num_classes = 5)
            case 'ViT': backbone = vit_b_16(image_size = 448,
                                            num_classes = 5)
            case 'ResNet101': backbone = resnet101(num_classes = 5)
            case 'MaxViT': backbone = maxvit_t(input_size = (448,448),
                                               num_classes = 5)
            case _: raise NameError('Not recognized model name.')
        if self.hparams.patch_trained_model is not None:               
            pretrained_m = torch.load(self.hparams.patch_trained_model, torch.device(self.device), weights_only=False)
            cleaned_dict = {k.removeprefix('model.'): v for k,v in pretrained_m['state_dict'].items()}
            backbone.load_state_dict(cleaned_dict, strict=True)

        return HeadMLP(
            backbone,
            self.hparams.patches_per_image,
            num_classes=self.hparams.num_classes,
        )
 
    def configure_optimizers(self):
        parameters = itertools.chain(self.model.mlp.parameters(), 
                                     self.model.head.parameters())
        optimizer = torch.optim.AdamW(params=parameters,
                                      lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        self.scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer,
            start_factor=0.01,
            total_iters=10)
        self.scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*0.1)
        self.scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.2, 
            patience=self.hparams.lr_patience
        )
        self.seq = ConsecutiveScheduler(
            optimizer,
            schedulers=[self.scheduler_warmup, self.scheduler_cos, self.scheduler_plat],
            milestones=[10, 10 + self.hparams.sched_milestone]
        )
        print("Optimizer was set.")
        return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": self.seq, "interval": "epoch",
                         "monitor": "val_f1"}
        }
    
    def on_train_start(self) -> None:
        self.model.backbone.eval()

    def on_validation_start(self) -> None:
        self.model.backbone.eval()

    def on_test_start(self) -> None:
        self.model.backbone.eval()
    
    def on_fit_end(self):
        _fig, _ax = self.confusion_matrix_validation.plot(
            labels=[
                "BIRADS 1",
                "BIRADS 3",
                "BIRADS 4",
                "BIRADS 5",
            ]
        )
        plt.title('Validation confusion matrix')
        plt.show()
    
    def on_test_end(self):
        if len(self.test_output) > 1:
            preds, y = zip(*self.test_output)
            preds, y = torch.hstack(preds), torch.hstack(y)
        else:
            preds, y = self.test_output[0]
        labels_names = [
            "BIRADS 1",
            "BIRADS 3",
            "BIRADS 4",
            "BIRADS 5",
        ]
        print(
            classification_report(
                y.cpu().numpy(),
                preds.cpu().numpy(),
                zero_division=0,
                target_names=labels_names,
            )
        )
        _fig, _ax = self.confusion_matrix_test.plot(labels=labels_names)
        plt.title('Test confusion matrix')
        plt.show()   
        self.test_output.clear()
        self.confusion_matrix_test.reset()
    
    def on_predict_start(self):
        self.model.backbone.eval()
        self.predict_output.clear()
        self.confusion_matrix_predict.reset()
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y, _padding = batch
        preds = self(x)
        self.predict_output.append((preds.argmax(dim = -1).view(-1), 
                                    y))

    def on_predict_end(self):
        preds, y = zip(*self.predict_output)
        preds, y = torch.hstack(preds), torch.hstack(y)
        labels_names = ['BIRADS 1', 'BIRADS 3', 'BIRADS 4', 'BIRADS 5']
        print(
            classification_report(y.cpu().numpy(), preds.cpu().numpy(),
                                  zero_division=0, target_names=labels_names)
        )
        self.confusion_matrix_predict(preds, y)
        _fig, _ax = self.confusion_matrix_predict.plot(labels=labels_names)
        plt.title('Predict confusion matrix')
        plt.show()

class UnfrozenFullSizeClassifier(FullSizeClassifier):
    def __init__(self,
                patch_trained_model: str | None,
                patch_trained_name: str = 'Swin',
                patches_per_image: int = 81,
                num_classes: int = 4,
                lr: float = 0.0001,
                weight_decay: float = 0.01,
                lr_patience: int = 4,
                sched_milestone: int = 20):
        """Unfrozen backbone full size classifier class.

        Args:
            patch_trained_model (str or None): Path to pretrained patch model. \
            If None model is initialized with random backbone weigths, this is \
            for future correct full model weights loading.
            patch_trained_name (str): Name of pretrained model. Defaults to \
            'Swin'.
            patches_per_image (int, optional): Expected amount of patches per \
            image. Defaults to 9 x 9 = 81.
            num_classes (int, optional): Classes amount. Defaults to 4.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
        """
        super().__init__(
            patch_trained_model,
            patch_trained_name,
            patches_per_image,
            num_classes,
            lr,
            weight_decay,
            lr_patience,
            sched_milestone,
        )
        self.save_hyperparameters()
        self.name = 'UnfrozenHeadMLP_' + patch_trained_name
    def set_model(self) -> nn.Module:
        """Model setter.
    
        Returns:
            nn.Module: The initialized model.
        """
        # Loading pre-trained patches model
        match self.hparams.patch_trained_name:
            case 'Swin': backbone = swin_b(num_classes = 5)
            case 'ViT': backbone = vit_b_16(image_size = 448,
                                            num_classes = 5)
            case 'ResNet101': backbone = resnet101(num_classes = 5)
            case 'MaxViT': backbone = maxvit_t(input_size = (448,448),
                                               num_classes = 5)
            case _: raise NameError('Not recognized model name.')
        if self.hparams.patch_trained_model is not None:               
            pretrained_m = torch.load(self.hparams.patch_trained_model, torch.device(self.device), weights_only=False)
            cleaned_dict = {k.removeprefix('model.'): v for k,v in pretrained_m['state_dict'].items()}
            backbone.load_state_dict(cleaned_dict, strict=True)

        return UnfrozenHeadMLP(
            backbone,
            self.hparams.patches_per_image,
            num_classes=self.hparams.num_classes,
        )
 
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(params=self.parameters(),
                                      lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        self.scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer,
            start_factor=0.01,
            total_iters=10)
        self.scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*0.1)
        self.scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.2, 
            patience=self.hparams.lr_patience
        )
        self.seq = ConsecutiveScheduler(
            optimizer,
            schedulers=[self.scheduler_warmup, self.scheduler_cos, self.scheduler_plat],
            milestones=[10, 10 + self.hparams.sched_milestone]
        )
        print("Optimizer was set.")
        return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": self.seq, "interval": "epoch",
                         "monitor": "val_f1"}
        }
    
    def on_train_start(self) -> None:
        return

    def on_validation_start(self) -> None:
        return

    def on_test_start(self) -> None:
        return
    def on_predict_start(self):
        self.predict_output.clear()
        self.confusion_matrix_predict.reset()

class DualFullSizeClassifier(Classifier):
    def __init__(self,
                patch_trained_models: tuple[str,str] | None,
                patch_trained_names: tuple[str,str] =('Swin','ResNet101'),
                patches_per_image: int = 81,
                num_classes: int = 4,
                lr: float = 0.0001,
                weight_decay: float = 0.01,
                lr_patience: int = 4,
                sched_milestone: int = 20,
                freeze_backbones: bool = True):
        """Frozen dual backbone full size classifier class.

        Args:
            patch_trained_models (tuple[str,str] or None): \
            Paths to pretrained patch models.\
            If None model is initialized with random backbone weigths, \
            this is for future correct full model weights loading.
            patch_trained_names (tuple[str, str]): Names of pretrained models. \
            Defaults to ('Swin','ResNet101').
            patches_per_image (int, optional): Expected amount of patches per \
            image. Defaults to 9 x 9 = 81.
            num_classes (int, optional): Classes amount. Defaults to 4.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            weight_decay (float, optional): Weight decay. Defaults to 0.01.
            lr_patience (int, optional): Patience for learning rate scheduler. \
            Defaults to 4.
            sched_milestone (int, optional): Milestone for scheduler. \
            Defaults to 20.
            freeze_backbones [bool, optional]: Whether to freeze backbone models.
        """
        super().__init__(num_classes, lr, weight_decay, lr_patience, sched_milestone)
        self.save_hyperparameters()
        self.confusion_matrix_predict = MulticlassConfusionMatrix(num_classes)
        self.name = "HeadMLP_Dual_" + patch_trained_names[0] + "+" + patch_trained_names[1]
        if not freeze_backbones:
            self.name = "Unfrozen_" + self.name
    def set_model(self) -> nn.Module:
        """Model setter.
    
        Returns:
            nn.Module: The initialized model.
        """
        # Loading pre-trained patches model
        backbones = []
        for patch_trained_name in self.hparams.patch_trained_names:
            match patch_trained_name:
                case 'Swin': backbone = swin_b(num_classes = 5)
                case 'ViT': backbone = vit_b_16(image_size = 448,
                                                num_classes = 5)
                case 'ResNet101': backbone = resnet101(num_classes = 5)
                case 'MaxViT': backbone = maxvit_t(input_size = (448,448),
                                                num_classes = 5)
                case _: raise NameError('Not recognized model name.')
            backbones.append(backbone)
        if self.hparams.patch_trained_models is not None:
            for i, backbone in enumerate(backbones):
                pretrained_m = torch.load(
                    self.hparams.patch_trained_models[i],
                    torch.device(self.device),
                    weights_only=False,
                )
                cleaned_dict = {
                    k.removeprefix("model."): v
                    for k, v in pretrained_m["state_dict"].items()
                }
                backbone.load_state_dict(cleaned_dict, strict=True)

        return DoubleModelMLP(
            backbones[0],
            backbones[1],
            self.hparams.patches_per_image,
            num_classes=self.hparams.num_classes,
            freeze_backbones=self.hparams.freeze_backbones
        )
 
    def configure_optimizers(self):
        if not self.hparams.freeze_backbones:
            parameters = itertools.chain(self.model.backbone_1.parameters(),
                                         self.model.backbone_2.parameters(),
                                         self.model.linear_1.parameters(),
                                         self.model.linear_2.parameters(),
                                         self.model.mlp.parameters(),
                                         self.model.head.parameters())
        else:    
            parameters = itertools.chain(self.model.linear_1.parameters(),
                                        self.model.linear_2.parameters(),
                                        self.model.mlp.parameters(),
                                        self.model.head.parameters())
        optimizer = torch.optim.AdamW(params=parameters,
                                      lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        self.scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer,
            start_factor=0.01,
            total_iters=10)
        self.scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*0.1)
        self.scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.2, 
            patience=self.hparams.lr_patience
        )
        self.seq = ConsecutiveScheduler(
            optimizer,
            schedulers=[self.scheduler_warmup, self.scheduler_cos, self.scheduler_plat],
            milestones=[10, 10 + self.hparams.sched_milestone]
        )
        print("Optimizer was set.")
        return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": self.seq, "interval": "epoch",
                         "monitor": "val_f1"}
        }
    
    def on_train_start(self) -> None:
        if self.hparams.freeze_backbones:
            self.model.backbone_1.eval()
            self.model.backbone_2.eval()

    def on_validation_start(self) -> None:
        if self.hparams.freeze_backbones:
            self.model.backbone_1.eval()
            self.model.backbone_2.eval()

    def on_test_start(self) -> None:
        if self.hparams.freeze_backbones:
            self.model.backbone_1.eval()
            self.model.backbone_2.eval()
    
    def on_fit_end(self):
        _fig, _ax = self.confusion_matrix_validation.plot(
            labels=[
                "BIRADS 1",
                "BIRADS 3",
                "BIRADS 4",
                "BIRADS 5",
            ]
        )
        plt.title('Validation confusion matrix')
        plt.show()
    
    def on_test_end(self):
        if len(self.test_output) > 1:
            preds, y = zip(*self.test_output)
            preds, y = torch.hstack(preds), torch.hstack(y)
        else:
            preds, y = self.test_output[0]
        labels_names = [
            "BIRADS 1",
            "BIRADS 3",
            "BIRADS 4",
            "BIRADS 5",
        ]
        print(
            classification_report(
                y.cpu().numpy(),
                preds.cpu().numpy(),
                zero_division=0,
                target_names=labels_names,
            )
        )
        _fig, _ax = self.confusion_matrix_test.plot(labels=labels_names)
        plt.title('Test confusion matrix')
        plt.show()   
        self.test_output.clear()
        self.confusion_matrix_test.reset()
    
    def on_predict_start(self):
        if self.hparams.freeze_backbones:
            self.model.backbone_1.eval()
            self.model.backbone_2.eval()
        self.predict_output.clear()
        self.confusion_matrix_predict.reset()
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y, _padding = batch
        preds = self(x)
        self.predict_output.append((preds.argmax(dim = -1).view(-1), 
                                    y))

    def on_predict_end(self):
        preds, y = zip(*self.predict_output)
        preds, y = torch.hstack(preds), torch.hstack(y)
        labels_names = ['BIRADS 1', 'BIRADS 3', 'BIRADS 4', 'BIRADS 5']
        print(
            classification_report(y.cpu().numpy(), preds.cpu().numpy(),
                                  zero_division=0, target_names=labels_names)
        )
        self.confusion_matrix_predict(preds, y)
        _fig, _ax = self.confusion_matrix_predict.plot(labels=labels_names)
        plt.title('Predict confusion matrix')
        plt.show()

class ConvClassifier(Classifier):
    def __init__(self,
                    patch_trained_models: tuple[str] | tuple[str,str] | None,
                    patch_trained_names:  tuple[str] | tuple[str,str] = ('Swin','ResNet101'),
                    patches_per_image: int = 81,
                    num_classes: int = 5,
                    lr: float = 0.0001,
                    weight_decay: float = 0.01,
                    lr_patience: int = 4,
                    sched_milestone: int = 20,
                    freeze_backbones: bool = True):
            """Frozen dual backbone full size classifier class.
    
            Args:
                patch_trained_models (tuple[str] or tuple[str,str] or None): \
                Paths to pretrained patch models.\
                If None model is initialized with random backbone weigths, \
                this is for future correct full model weights loading.
                patch_trained_names (tuple[str] or tuple[str, str]): \
                Names of pretrained models. \
                Defaults to ('Swin','ResNet101').
                patches_per_image (int, optional): Expected amount of patches per \
                image. Defaults to 9 x 9 = 81.
                num_classes (int, optional): Classes amount. Defaults to 4.
                lr (float, optional): Learning rate. Defaults to 1e-3.
                weight_decay (float, optional): Weight decay. Defaults to 0.01.
                lr_patience (int, optional): Patience for learning rate scheduler. \
                Defaults to 4.
                sched_milestone (int, optional): Milestone for scheduler. \
                Defaults to 20.
                freeze_backbones [bool, optional]: Whether to freeze backbone models.
            """
            super().__init__(num_classes, lr, weight_decay, lr_patience, sched_milestone)
            self.save_hyperparameters()
            self.confusion_matrix_predict = MulticlassConfusionMatrix(num_classes)
            self.name = "ConvClassifier_"
            for patch_trained_name in patch_trained_names:
                self.name = self.name + patch_trained_name + "_"
            if not freeze_backbones:
                self.name = "Unfrozen_" + self.name
    def set_model(self) -> nn.Module:
        """Model setter.
    
        Returns:
            nn.Module: The initialized model.
        """
        # Loading pre-trained patches model
        backbones = []
        for patch_trained_name in self.hparams.patch_trained_names:
            match patch_trained_name:
                case 'Swin': backbone = swin_b(num_classes = 5)
                case 'ViT': backbone = vit_b_16(image_size = 448,
                                                num_classes = 5)
                case 'ResNet101': backbone = resnet101(num_classes = 5)
                case 'MaxViT': backbone = maxvit_t(input_size = (448,448),
                                                num_classes = 5)
                case _: raise NameError('Not recognized model name.')
            backbones.append(backbone)
        if self.hparams.patch_trained_models is not None:
            for i, backbone in enumerate(backbones):
                pretrained_m = torch.load(
                    self.hparams.patch_trained_models[i],
                    torch.device(self.device),
                    weights_only=False,
                )
                cleaned_dict = {
                    k.removeprefix("model."): v
                    for k, v in pretrained_m["state_dict"].items()
                }
                backbone.load_state_dict(cleaned_dict, strict=True)

        return ConvHead(
            tuple(backbones),
            self.hparams.patches_per_image,
            num_classes=self.hparams.num_classes,
            freeze_backbones=self.hparams.freeze_backbones
        )
    
    def configure_optimizers(self):
        if not self.hparams.freeze_backbones:
            backbones_params = []
            for backbone in self.model.backbones:
                backbones_params.append(backbone.parameters())
            parameters = itertools.chain(*backbones_params,
                                        self.model.classifier.parameters())
        else:    
            parameters = self.model.classifier.parameters()
        optimizer = torch.optim.AdamW(params=parameters,
                                        lr=self.hparams.lr,
                                        weight_decay=self.hparams.weight_decay)
        self.scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer,
            start_factor=0.01,
            total_iters=10)
        self.scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=self.hparams.sched_milestone,
            eta_min=self.hparams.lr*0.1)
        self.scheduler_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.2, 
            patience=self.hparams.lr_patience
        )
        self.seq = ConsecutiveScheduler(
            optimizer,
            schedulers=[self.scheduler_warmup, self.scheduler_cos, self.scheduler_plat],
            milestones=[10, 10 + self.hparams.sched_milestone]
        )
        print("Optimizer was set.")
        return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": self.seq, "interval": "epoch",
                            "monitor": "val_f1"}
        }
    
    def on_train_start(self) -> None:
        if self.hparams.freeze_backbones:
            for backbone in self.model.backbones:
                backbone.eval()

    def on_validation_start(self) -> None:
        if self.hparams.freeze_backbones:
            for backbone in self.model.backbones:
                backbone.eval()

    def on_test_start(self) -> None:
        if self.hparams.freeze_backbones:
            for backbone in self.model.backbones:
                backbone.eval()
    
    def on_fit_end(self):
        _fig, _ax = self.confusion_matrix_validation.plot(
            labels=[
                "BIRADS 1",
                "BIRADS 3",
                "BIRADS 4",
                "BIRADS 5",
            ]
        )
        plt.title('Validation confusion matrix')
        plt.show()
    
    def on_test_end(self):
        if len(self.test_output) > 1:
            preds, y = zip(*self.test_output)
            preds, y = torch.hstack(preds), torch.hstack(y)
        else:
            preds, y = self.test_output[0]
        labels_names = [
            "BIRADS 1",
            "BIRADS 3",
            "BIRADS 4",
            "BIRADS 5",
        ]
        print(
            classification_report(
                y.cpu().numpy(),
                preds.cpu().numpy(),
                zero_division=0,
                target_names=labels_names,
            )
        )
        _fig, _ax = self.confusion_matrix_test.plot(labels=labels_names)
        plt.title('Test confusion matrix')
        plt.show()   
        self.test_output.clear()
        self.confusion_matrix_test.reset()
    
    def on_predict_start(self):
        if self.hparams.freeze_backbones:
            for backbone in self.model.backbones:
                backbone.eval()
        self.predict_output.clear()
        self.confusion_matrix_predict.reset()
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y, _padding = batch
        preds = self(x)
        self.predict_output.append((preds.argmax(dim = -1).view(-1), 
                                    y))

    def on_predict_end(self):
        preds, y = zip(*self.predict_output)
        preds, y = torch.hstack(preds), torch.hstack(y)
        labels_names = ['BIRADS 1', 'BIRADS 3', 'BIRADS 4', 'BIRADS 5']
        print(
            classification_report(y.cpu().numpy(), preds.cpu().numpy(),
                                    zero_division=0, target_names=labels_names)
        )
        self.confusion_matrix_predict(preds, y)
        _fig, _ax = self.confusion_matrix_predict.plot(labels=labels_names)
        plt.title('Predict confusion matrix')
        plt.show()
if __name__ == '__main__':
    model = ConvClassifier(
        (r"C:\Users\Jimmy\Documents\GitHub\Thesis\BIRADS_thesis\model_checkpoints\epoch=14-val_acc=0.93-val_f1=0.76_asym_False.ckpt",),
        ("ResNet101",),
    )
    res = model.configure_optimizers()
    input = torch.rand((1,81,3,448,448))
    output = model(input)
    print(input.shape,output.shape)