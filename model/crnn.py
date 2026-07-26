"""
crnn.py
=======

CRNN (CNN + BLSTM) architecture, extracted verbatim from the reference
repository's ``Text_V2_modified.py``. The layer names and structure
here MUST match the pretrained ``.pth`` checkpoint exactly, or
``load_state_dict`` will fail (or silently load nothing).

Also includes the ``resize_and_pad`` preprocessing function used by the
reference repo. Its output size (36 height x 128 width) is not just a
convention -- it is a hard architectural requirement: ``conv5`` uses a
9-pixel-tall kernel with no vertical padding specifically so that a
36px-tall input (36 -> 18 -> 9 after two 2x2 poolings) collapses to a
height of exactly 1 after conv5. Changing target_height away from 36
will break the model's forward pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms

#: Fixed input dimensions required by the CNN architecture. Do not change
#: target_height=36 without also redesigning conv5's kernel size.
TARGET_HEIGHT = 36
TARGET_WIDTH = 128


def resize_and_pad(
    image: Image.Image,
    target_height: int = TARGET_HEIGHT,
    target_width: int = TARGET_WIDTH,
) -> Image.Image:
    """Resize an image to a fixed height (preserving aspect ratio), then
    center-pad it to a fixed width with white.

    Args:
        image: Input PIL image (any mode).
        target_height: Required output height in pixels. Must stay at
            36 to match the pretrained CNN's conv5 kernel.
        target_width: Output width in pixels; images narrower than
            this are padded, wider ones are not (should be pre-checked
            by the caller).

    Returns:
        A PIL image of size ``(target_width, target_height)``.
    """
    img_tensor = transforms.ToTensor()(image)
    _, h, w = img_tensor.shape

    aspect_ratio = w / h
    new_width = int(target_height * aspect_ratio)
    image = transforms.Resize((target_height, new_width))(image)

    img_tensor = transforms.ToTensor()(image)
    _, _, new_w = img_tensor.shape

    padding_left = (target_width - new_w) // 2
    padding_right = target_width - new_w - padding_left
    padding = (padding_left, 0, padding_right, 0)  # (left, top, right, bottom)
    image = TF.pad(image, padding, fill=255)  # white padding, matches grayscale bg

    return image


class CNN(nn.Module):
    """Convolutional feature extractor. Layer names match the pretrained checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 256, (9, 3), padding=(0, 1))
        self.bn5 = nn.BatchNorm2d(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = x.squeeze(2)  # (batch, channels, width) -- height collapsed to 1
        x = x.permute(0, 2, 1)  # (batch, width, channels)
        return x


class BLSTM(nn.Module):
    """Bidirectional LSTM sequence modeler. Layer names match the pretrained checkpoint."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers, bidirectional=True, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return out


class CRNN(nn.Module):
    """Full CRNN model: CNN feature extractor -> BLSTM -> dropout -> linear classifier.

    Attribute names (``cnn``, ``rnn``, ``linear``) intentionally match
    the reference repo's checkpoint keys (e.g. ``cnn.conv1.weight``,
    ``rnn.lstm.weight_ih_l0``, ``linear.weight``) so pretrained weights
    load directly via ``load_state_dict``.
    """

    def __init__(self, num_classes: int, cnn_output_size: int = 256, lstm_hidden_size: int = 512) -> None:
        """Initialize the CRNN model.

        Args:
            num_classes: Total output classes, INCLUDING the CTC blank
                label (i.e. ``len(charlist) + 1``).
            cnn_output_size: Channel count coming out of the CNN (must
                match the BLSTM's input size).
            lstm_hidden_size: Hidden size of each LSTM direction.
        """
        super().__init__()
        self.cnn = CNN()
        self.rnn = BLSTM(cnn_output_size, lstm_hidden_size)
        self.dropout = nn.Dropout(0.3)
        self.linear = nn.Linear(lstm_hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = self.rnn(x)
        x = self.dropout(x)
        x = self.linear(x)
        return x
