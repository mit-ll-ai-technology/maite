# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

# import component generics from generic.py and specialize them for image_classification
from __future__ import annotations

from typing import Protocol, TypeAlias

from typing_extensions import TypeAliasType

from maite._internals.protocols import generic as gen
from maite.protocols import ArrayLike, DatumMetadata

# In below, the dimension names/meanings used are:
#
# N  - image instance
# H  - image height
# W  - image width
# C  - image channel
# Cl - classification label (one-hot for ground-truth label; probabilities or logits for predictions)

# These are the *plain*, isinstance-compatible-where-the-base-permits public primitives.
# They carry NO value-based predicates (no `Annotated[..., Is[...]]`): the runtime-
# verification forms that do live in
# `maite._internals.protocols.runtime_verify.image_classification` and are re-attached by
# spotcheck at runtime. `TypeAliasType` gives each primitive a distinct object identity
# (the key spotcheck's identity-based lookup relies on to tell `Image` from
# `ImgClassification`, which share the same `ArrayLike` base) and a stable static display
# name (`Image` rather than the expanded union).

# ArrayLike representing image data with (C, H, W) shape semantics
Image = TypeAliasType("Image", ArrayLike)

# ArrayLike following (Cl,) shape semantics (where 'Cl' refers to number of target classes)
ImgClassification = TypeAliasType("ImgClassification", ArrayLike)

InputType: TypeAlias = Image
TargetType: TypeAlias = ImgClassification
DatumMetadataType: TypeAlias = DatumMetadata  # TypedDict that requires a readonly 'id' field of type `int|str`
Datum: TypeAlias = tuple[
    InputType,
    TargetType,
    DatumMetadataType,
]  # Alias of tuple[:py:type:`~maite.protocols.image_classification.InputType`,
# :py:type:`~maite.protocols.image_classification.TargetType`,
# :py:type:`~maite.protocols.image_classification.DatumMetadataType`]


# Initialize component classes based on generic and Input/Target/Metadata types
class Dataset(gen.Dataset[InputType, TargetType, DatumMetadataType], Protocol):
    """
    A dataset protocol for the image classification AI problem,
    providing datum-level access.

    Methods
    -------

    __getitem__(ind: int) -> tuple[Image, ImgClassification,
    DatumMetadata]
        Retrieve an item from the dataset at a given index. The returned
        tuple contains a model input with shape `(C, H, W)`; a model
        target with shape `(Cl,)`; and datum-specific metadata.

    __len__() -> int
        Return the number of items in the dataset.

    Attributes
    ----------

    metadata : DatasetMetadata
        A typed dictionary with information about the dataset. An 'id'
        key, which maps to a value of type `str`, is required.

    Examples
    --------

    We create an implementation of the dataset protocol that returns
    items containing dummy model inputs, model targets, and
    datum-specific metadata.

    >>> import numpy as np
    >>> from maite.protocols import DatasetMetadata, DatumMetadata, image_classification as ic
    >>> rng = np.random.default_rng(0)

    For the input data, we will generate 4 images, each having 8-bit
    pixels in 3 color channels, with a height of 24 pixels and a width
    of 32 pixels.

    >>> NUM_IMAGES = 4
    >>> C, H, W = 3, 24, 32

    >>> images = list(rng.integers(0, 256, (NUM_IMAGES, C, H, W), np.uint8))

    For the target data, we will assign a one-hot label to each image,
    chosen at random from 7 classes.

    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    >>> labels = rng.choice(len(CLASSES), NUM_IMAGES)
    >>> labels_onehot = list(np.eye(len(CLASSES))[labels])

    For the datum metadata, we will randomly generate a location for
    each image.

    >>> longitudes = rng.uniform(-np.pi, np.pi, NUM_IMAGES)
    >>> latitudes = np.arcsin(rng.uniform(-1, 1, NUM_IMAGES))
    >>> locations = list(np.degrees(np.column_stack((latitudes, longitudes))))

    Next, we will define the class for the datum metadata.

    >>> class MyDatumMetadata(DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define a dataset class that can retrieve items from the
    lists we randomly generated in order to return a datum.

    >>> class MyDataset:
    ...     metadata: DatasetMetadata = {
    ...         "id": "dummy_images",
    ...         "index2label": dict(enumerate(CLASSES)),
    ...     }
    ...
    ...     def __init__(self, images: list[np.ndarray], labels_onehot: list[np.ndarray], locations: list[np.ndarray]):
    ...         self.images = images
    ...         self.labels_onehot = labels_onehot
    ...         self.locations = locations
    ...
    ...     def __len__(self) -> int:
    ...         return len(self.images)
    ...
    ...     def __getitem__(self, ind: int) -> tuple[np.ndarray, np.ndarray, MyDatumMetadata]:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...
    ...         latitude, longitude = self.locations[ind]
    ...         datum_metadata = MyDatumMetadata(id=ind, latitude=latitude, longitude=longitude)
    ...
    ...         return self.images[ind], self.labels_onehot[ind], datum_metadata

    We instantiate this class and inspect the metadata of the items in
    the dataset.

    >>> dataset: ic.Dataset = MyDataset(images, labels_onehot, locations)
    >>> print([metadata["id"] for _, _, metadata in dataset])
    [0, 1, 2, 3]

    """


class FieldwiseDataset(
    Dataset,
    gen.FieldwiseDataset[InputType, TargetType, DatumMetadataType],
    Protocol,
):
    """
    A specialization of the `Dataset` protocol with additional accessor
    methods for retrieving a model input datum, a model target datum, or
    datum-specific metadata.

    Methods
    -------
    __getitem__(ind: int) -> tuple[Image, ImgClassification,
    DatumMetadata]
        Retrieve an item from the dataset at a given index. The returned
        tuple contains a model input datum; a model target datum; and
        datum-specific metadata.

    __len__() -> int
        Return the number of items in the dataset.

    get_input(ind: int, /) -> Image:
        Retrieve a model input datum from the dataset at a given index.

    get_target(ind: int, /) -> ImgClassification:
        Retrieve a model target datum from the dataset at a given index.

    get_metadata(ind: int, /) -> DatumMetadata:
        Retrieve datum-specific metadata from the dataset at a given
        index.

    Examples
    --------

    We create a dummy set of data and use it to create a class that
    implements the dataset protocol:

    >>> import numpy as np
    >>> from maite.protocols import DatasetMetadata, DatumMetadata, image_classification as ic
    >>> rng = np.random.default_rng(0)

    For the input data, we will generate 4 images, each having 8-bit
    pixels in 3 color channels, with a height of 24 pixels and a width
    of 32 pixels.

    >>> NUM_IMAGES = 4
    >>> C, H, W = 3, 24, 32

    >>> images = list(rng.integers(0, 256, (NUM_IMAGES, C, H, W), np.uint8))

    For the target data, we will assign a one-hot label to each image,
    chosen at random from 7 classes.

    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    >>> labels = rng.choice(len(CLASSES), NUM_IMAGES)
    >>> labels_onehot = list(np.eye(len(CLASSES))[labels])

    For the datum metadata, we will randomly generate a location for
    each image.

    >>> longitudes = rng.uniform(-np.pi, np.pi, NUM_IMAGES)
    >>> latitudes = np.arcsin(rng.uniform(-1, 1, NUM_IMAGES))
    >>> locations = list(np.degrees(np.column_stack((latitudes, longitudes))))

    Next, we will define the class for the datum metadata.

    >>> class MyDatumMetadata(DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define a dataset class that can retrieve items from the
    lists we randomly generated in order to return a datum.

    >>> class MyFieldwiseDataset:
    ...     metadata: DatasetMetadata = {
    ...         "id": "dummy_images",
    ...         "index2label": dict(enumerate(CLASSES)),
    ...     }
    ...
    ...     def __init__(self, images: list[np.ndarray], labels_onehot: list[np.ndarray], locations: list[np.ndarray]):
    ...         self.images = images
    ...         self.labels_onehot = labels_onehot
    ...         self.locations = locations
    ...
    ...     def __len__(self) -> int:
    ...         return len(self.images)
    ...
    ...     def __getitem__(self, ind: int) -> tuple[np.ndarray, np.ndarray, MyDatumMetadata]:
    ...         return self.get_input(ind), self.get_target(ind), self.get_metadata(ind)
    ...
    ...     def get_input(self, ind: int, /) -> np.ndarray:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         return self.images[ind]
    ...
    ...     def get_target(self, ind: int, /) -> np.ndarray:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         return self.labels_onehot[ind]
    ...
    ...     def get_metadata(self, ind: int, /) -> MyDatumMetadata:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         latitude, longitude = self.locations[ind]
    ...         return MyDatumMetadata(id=ind, latitude=latitude, longitude=longitude)

    We instantiate this class and inspect the metadata of the items in
    the dataset.

    >>> dataset: ic.FieldwiseDataset = MyFieldwiseDataset(images, labels_onehot, locations)
    >>> print([metadata["id"] for _, _, metadata in dataset])
    [0, 1, 2, 3]

    """


class DataLoader(gen.DataLoader[InputType, TargetType, DatumMetadataType], Protocol):
    """
    A dataloader protocol for the image classification AI problem,
    providing batch-level access.

    Methods
    -------

    __iter__() -> Iterator[tuple[Sequence[Image],
    Sequence[ImgClassification], Sequence[DatumMetadata]]]
        Iterate over batches. The iterator yields each batch as a tuple
        containing a sequence of model inputs, each with shape
        `(C, H, W)`; a sequence of model targets, each with shape `(Cl,)`;
        and a sequence of datum-specific metadata.

    Examples
    --------

    We create an implementation of the dataloader protocol that yields
    batches containing dummy model inputs, model targets, and
    datum-specific metadata.

    >>> import numpy as np
    >>> from itertools import count
    >>> from typing import Iterator
    >>> from maite.protocols import DatumMetadata, image_classification as ic

    We will yield 2 batches. For the input data in each batch, we will
    generate 2 images, each having 8-bit pixels in 3 color channels,
    with a height of 24 pixels and a width of 32 pixels.

    >>> NUM_BATCHES = 2
    >>> NUM_IMAGES = 2
    >>> C, H, W = 3, 24, 32

    For the target data in each batch, we will assign each image a
    one-hot label chosen at random from 7 classes.

    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    For the datum metadata in each batch, we will randomly generate a
    location for each image.

    We will define a class to return additional metadata beyond the
    required keys in `maite.protocols.DatumMetadata`.

    >>> class MyDatumMetadata(DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define a dataloader class that assigns sequential 'id'
    values in the datum metadata, but otherwise generates random values.

    >>> class MyDataLoader:
    ...     def __iter__(self) -> Iterator[tuple[list[np.ndarray], list[np.ndarray], list[MyDatumMetadata]]]:
    ...         rng = np.random.default_rng(0)
    ...         datum_id = count()
    ...
    ...         for _ in range(NUM_BATCHES):
    ...             images = list(rng.integers(0, 256, (NUM_IMAGES, C, H, W), np.uint8))
    ...             labels_onehot = list(np.eye(len(CLASSES))[rng.choice(len(CLASSES), NUM_IMAGES)])
    ...             longitudes = rng.uniform(-np.pi, np.pi, NUM_IMAGES)
    ...             latitudes = np.arcsin(rng.uniform(-1, 1, NUM_IMAGES))
    ...             locations = np.degrees(np.column_stack((latitudes, longitudes)))
    ...             datum_metadata: list[MyDatumMetadata] = [
    ...                 MyDatumMetadata(id=next(datum_id), latitude=latitude, longitude=longitude)
    ...                 for latitude, longitude in locations
    ...             ]
    ...             yield images, labels_onehot, datum_metadata

    We instantiate this class and inspect the datum metadata returned in
    each batch.

    >>> dataloader: ic.DataLoader = MyDataLoader()
    >>> print([[metadata["id"] for metadata in datum_metadata] for _, _, datum_metadata in dataloader])
    [[0, 1], [2, 3]]

    """


class Model(gen.Model[InputType, TargetType], Protocol):
    """
    A model protocol for the image classification AI problem.

    Implementers must provide a `__call__` method that operates on a batch of model
    inputs (as `Sequence[Image]`) and returns a batch of model targets (as
    `Sequence[ImgClassification]`)

    Methods
    -------

    __call__(input_batch: Sequence[Image]) -> Sequence[ImgClassification]
        Make a model prediction for inputs in input batch. Input batch is expected to
        be `Sequence[Image]` with each element of shape `(C, H, W)`. Target batch
        is expected to be `Sequence[ImgClassification]` with each element of shape `(Cl,)`.

    Attributes
    ----------

    metadata : ModelMetadata
        A typed dictionary containing at least an 'id' field of type str

    Examples
    --------

    We create a multinomial logistic regression classifier for a CIFAR-10-like dataset
    with 10 classes and shape-(3, 32, 32) images.

    >>> import maite.protocols.image_classification as ic
    >>> import numpy as np
    >>> import numpy.typing as npt
    >>> from maite.protocols import ArrayLike, ModelMetadata
    >>> from typing import Sequence

    Creating a MAITE-compliant model involves writing a `__call__` method that takes a
    batch of inputs and returns a batch of predictions (probabilities or logits).

    >>> class LinearClassifier:
    ...     def __init__(self) -> None:
    ...         # Set up required metadata attribute using the default `ModelMetadata` type,
    ...         # using class name for the ID
    ...         self.metadata: ModelMetadata = {"id": self.__class__.__name__}
    ...
    ...         # Initialize weights
    ...         rng = np.random.default_rng(12345678)
    ...         num_classes = 10
    ...         flattened_size = 3 * 32 * 32
    ...         self.weights = -0.2 + 0.4 * rng.random((flattened_size, num_classes))
    ...         self.bias = -0.2 + 0.4 * rng.random((1, num_classes))
    ...
    ...     def __call__(self, batch: Sequence[ArrayLike]) -> Sequence[npt.NDArray]:
    ...         # Convert each element in batch to ndarray, flatten,
    ...         # then combine into 4D array of shape-(N, C, H, W)
    ...         batch_np = np.vstack([np.asarray(x).flatten() for x in batch])
    ...
    ...         # Send input batch through model
    ...         out = batch_np @ self.weights + self.bias
    ...         out = np.exp(out) / np.sum(np.exp(out), axis=1, keepdims=True)  # softmax
    ...
    ...         # Restructure to sequence of shape-(10,) probabilities
    ...         return [row for row in out]

    We set up a test batch, instantiate the model, and apply it to the batch.

    >>> batch_size = 8
    >>> rng = np.random.default_rng(12345678)
    >>> batch: Sequence[ArrayLike] = [-0.2 + 0.4 * rng.random((3, 32, 32)) for _ in range(batch_size)]
    >>>
    >>> model: ic.Model = LinearClassifier()
    >>> out = model(batch)

    We can now show the class probabilities returned by the model for each image in the batch.

    >>> np.set_printoptions(floatmode="fixed", precision=2)  # for reproducible output for doctest
    >>> for probs in out:  # doctest: +NORMALIZE_WHITESPACE
    ...     print(np.round(probs, 2))
    [0.16 0.10 0.16 0.14 0.04 0.02 0.06 0.04 0.17 0.10]
    [0.21 0.16 0.04 0.07 0.08 0.05 0.09 0.03 0.18 0.09]
    [0.15 0.11 0.13 0.11 0.09 0.09 0.07 0.04 0.19 0.02]
    [0.04 0.08 0.14 0.07 0.12 0.20 0.11 0.06 0.14 0.04]
    [0.03 0.08 0.06 0.05 0.17 0.18 0.09 0.03 0.12 0.19]
    [0.09 0.04 0.10 0.03 0.32 0.05 0.07 0.04 0.15 0.09]
    [0.15 0.05 0.10 0.05 0.11 0.14 0.04 0.08 0.08 0.20]
    [0.11 0.11 0.08 0.11 0.08 0.05 0.24 0.03 0.08 0.12]

    Note that when writing a Model implementer, return types may be narrower than the
    return types promised by the protocol (npt.NDArray is a subtype of ArrayLike), but
    the argument types must be at least as general as the argument types promised by the
    protocol.
    """


class Metric(gen.Metric[TargetType, DatumMetadata], Protocol):
    """
    A metric protocol for the image classification AI problem.

    A metric in this sense is expected to measure the level of agreement between model
    predictions and ground-truth labels.

    Methods
    -------

    update(pred_batch: Sequence[ImgClassification],
           target_batch: Sequence[ImgClassification],
           metadata_batch: Sequence[DatumMetadata]) -> None
        Add predictions and targets (and metadata if applicable) to metric's cache for later calculation. Both
        predictions and targets are expected to be sequences with elements of shape `(Cl,)`.

    compute() -> Mapping[str, Any]
        Compute metric value(s) for currently cached predictions and targets, returned as
        a read-only mapping.

    reset() -> None
        Clear contents of current metric's cache of predictions and targets.

    Attributes
    ----------

    metadata : MetricMetadata
        A typed dictionary containing at least an 'id' field of type str

    Examples
    --------

    Create a basic accuracy metric and test it on a small example dataset:

    >>> from typing import Any, Sequence
    >>> import numpy as np
    >>> from maite.protocols import ArrayLike, DatumMetadata, MetricMetadata
    >>> from maite.protocols import image_classification as ic

    >>> class MyAccuracy:
    ...     metadata: MetricMetadata = {"id": "Example Multiclass Accuracy"}
    ...
    ...     def __init__(self):
    ...         self._total = 0
    ...         self._correct = 0
    ...
    ...     def reset(self) -> None:
    ...         self._total = 0
    ...         self._correct = 0
    ...
    ...     def update(
    ...         self,
    ...         pred_batch: Sequence[ArrayLike],
    ...         target_batch: Sequence[ArrayLike],
    ...         metadata_batch: Sequence[DatumMetadata],
    ...     ) -> None:
    ...         model_preds = [np.array(r) for r in pred_batch]
    ...         true_onehot = [np.array(r) for r in target_batch]
    ...
    ...         # Stack into single array, convert to class indices
    ...         model_classes = np.vstack(model_preds).argmax(axis=1)
    ...         truth_classes = np.vstack(true_onehot).argmax(axis=1)
    ...
    ...         # Compare classes and update running counts
    ...         same = model_classes == truth_classes
    ...         self._total += len(same)
    ...         self._correct += same.sum().item()
    ...
    ...     def compute(self) -> dict[str, Any]:
    ...         if self._total > 0:
    ...             return {"accuracy": self._correct / self._total}
    ...         else:
    ...             raise Exception("No batches processed yet.")

    Instantiate this class and typehint it as an image_classification.Metric.
    By using typehinting, permits a static typechecker to check protocol compliance.

    >>> accuracy: ic.Metric = MyAccuracy()

    To use the metric call update() for each batch of predictions and truth values
    and call compute() to calculate the final metric values.

    >>> # batch 1
    >>> model_preds = [
    ...     np.array([0.8, 0.1, 0.0, 0.1]),
    ...     np.array([0.1, 0.2, 0.6, 0.1]),
    ... ]  # predicted classes: 0, 2
    >>> true_onehot = [
    ...     np.array([1.0, 0.0, 0.0, 0.0]),
    ...     np.array([0.0, 1.0, 0.0, 0.0]),
    ... ]  # true classes: 0, 1
    >>> metadatas: list[DatumMetadata] = [{"id": 1}, {"id": 2}]
    >>> accuracy.update(model_preds, true_onehot, metadatas)
    >>> print(accuracy.compute())
    {'accuracy': 0.5}
    >>>
    >>> # batch 2
    >>> model_preds = [
    ...     np.array([0.1, 0.1, 0.7, 0.1]),
    ...     np.array([0.0, 0.1, 0.0, 0.9]),
    ... ]  # predicted classes: 2, 3
    >>> true_onehot = [
    ...     np.array([0.0, 0.0, 1.0, 0.0]),
    ...     np.array([0.0, 0.0, 0.0, 1.0]),
    ... ]  # true classes: 2, 3
    >>> metadatas: list[DatumMetadata] = [{"id": 3}, {"id": 4}]
    >>> accuracy.update(model_preds, true_onehot, metadatas)
    >>>
    >>> print(accuracy.compute())
    {'accuracy': 0.75}
    """


class Augmentation(
    gen.Augmentation[
        InputType,
        TargetType,
        DatumMetadataType,
        InputType,
        TargetType,
        DatumMetadataType,
    ],
    Protocol,
):
    """
    An augmentation protocol for the image classification AI problem.

    An augmentation is expected to take a batch of data and return a modified version of
    that batch. Implementers must provide a single method that takes and returns a
    labeled data batch, where a labeled data batch is represented by a tuple of types
    `Sequence[Image]` (with elements of shape `(C, H, W)`), `Sequence[ImgClassification]`
    (with elements of shape `(Cl, )`), and `Sequence[DatumMetadata]`. These correspond
    to the model input batch type, model target batch type, and datum-level metadata
    batch type, respectively.

    Methods
    -------

    __call__(datum: tuple[Sequence[Image], Sequence[ImgClassification], Sequence[DatumMetadata]]) ->\
          tuple[Sequence[Image], Sequence[ImgClassification], Sequence[DatumMetadata]])
        Return a modified version of original data batch. A data batch is represented
        by a tuple of model input batch (as `Sequence[Image]` with elements of shape
        `(C, H, W)`), model target batch (as `Sequence[ImgClassification]` with elements of shape
        `(Cl,)`), and batch metadata (as `Sequence[DatumMetadata]`), respectively.

    Attributes
    ----------

    metadata : AugmentationMetadata
        A typed dictionary containing at least an 'id' field of type str

    Examples
    --------

    We can write an implementer of the augmentation class as either a function or a class.
    The only requirement is that the object provide a __call__ method that takes objects
    at least as general as the types promised in the protocol signature and return types
    at least as specific.

    >>> import copy
    >>> import numpy as np
    >>> from typing import Any
    >>> from collections.abc import Sequence
    >>> from maite.protocols import ArrayLike, DatumMetadata, AugmentationMetadata
    >>>
    >>> class EnrichedDatumMetadata(DatumMetadata):
    ...     new_key: int  # add a field to those already in DatumMetadata
    ...
    >>> class ImageAugmentation:
    ...     def __init__(self, aug_name: str):
    ...         self.metadata: AugmentationMetadata = {'id': aug_name}
    ...     def __call__(
    ...         self,
    ...         data_batch: tuple[Sequence[ArrayLike], Sequence[ArrayLike], Sequence[DatumMetadata]]
    ...     ) -> tuple[Sequence[np.ndarray], Sequence[np.ndarray], Sequence[EnrichedDatumMetadata]]:
    ...         inputs, targets, mds = data_batch
    ...         # We copy data passed into the constructor to avoid mutating original inputs
    ...         # By using np.ndarray constructor, the static type-checker will let us treat
    ...         # generic ArrayLike as a more narrow return type
    ...         inputs_aug = [copy.copy(np.array(input)) for input in inputs]
    ...         targets_aug = [copy.copy(np.array(target)) for target in targets]
    ...         # Modify inputs_aug, targets_aug, or mds_aug as needed
    ...         # In this example, we just add a new metadata field
    ...         mds_aug = []
    ...         for i, md in enumerate(mds):
    ...             mds_aug.append(EnrichedDatumMetadata(**md, new_key=i))
    ...         return inputs_aug, targets_aug, mds_aug

    We can typehint an instance of the above class as an Augmentation in the
    image_classification domain:

    >>> from maite.protocols import image_classification as ic
    >>> im_aug: ic.Augmentation = ImageAugmentation(aug_name = 'an_augmentation')

    """
