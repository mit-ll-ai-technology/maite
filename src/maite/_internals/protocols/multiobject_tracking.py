# import component generics from generic.py and specialize them for
# multi-object tracking domain

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Protocol, TypeAlias, runtime_checkable

from typing_extensions import ReadOnly, Required, TypeAliasType

from maite import protocols
from maite._internals.protocols import generic as gen
from maite.protocols import ArrayLike


@runtime_checkable
class VideoFrame(Protocol):
    """
    Contents of a single decoded video frame.

    Attributes
    ----------
    pixels : ArrayLike
        An array representing pixel values in a single frame with (C, H, W) shape semantics

    time_s : float
        Time associated with video frame (relative to 0 seconds for first frame of source)

    pts : int
        Presentation time stamp associated with video frame (relative to 0 for first frame of source)

    frame_index : int
        Zero-based index of this frame within the yielded `VideoStream`
        (i.e., decode/sampling output order). This is not necessarily the
        absolute frame number in the source video.
    """

    @property
    def pixels(self) -> ArrayLike: ...

    @property
    def time_s(self) -> float | None: ...

    @property
    def pts(self) -> int | None: ...

    @property
    def frame_index(self) -> int: ...


@runtime_checkable
class SingleFrameObjectTrackingTarget(Protocol):
    """
    Single-frame object-tracking target.

    This class is used to encode frame-level detections/tracks (both predictions and ground-truth labels) in the
    multi-object tracking AI problem.

    Implementers must populate the following attributes:

    Attributes
    ----------
    boxes : ArrayLike
        An array representing object detection boxes in a single frame with x0, y0, x1, y1
        format and shape `(N_DETECTIONS, 4)`

    labels : ArrayLike
        An array representing the integer labels associated with each detection box of shape
        `(N_DETECTIONS,)`

    scores: ArrayLike
        An array representing the scores associated with each box (of shape `(N_DETECTIONS,)`
        or `(N_DETECTIONS, N_CLASSES)`.

    track_ids: ArrayLike
        An array of per-detection track identifiers with shape `(N_DETECTIONS,)`.
        Use non-negative integer-like values for tracked detections, and `-1` for
        detections that are not assigned to any track. `NaN` values are not supported.
    """

    @property
    def boxes(
        self,
    ) -> ArrayLike:  # shape (N_DETECTIONS, 4), format X0, Y0, X1, Y1
        ...

    @property
    def labels(self) -> ArrayLike:  # label for each box, shape (N_DETECTIONS,)
        ...

    @property
    def scores(self) -> ArrayLike:  # shape (N_DETECTIONS,) or (N_DETECTIONS, CLASSES)
        ...

    @property
    def track_ids(
        self,
    ) -> ArrayLike:  # shape (N_DETECTIONS,); track IDs are >= 0, with -1 reserved for untracked detections (no NaNs)
        ...


@runtime_checkable
class MultiobjectTrackingTarget(Protocol):
    """Set of tracked objects over a sequence of frames.

    Attributes
    ----------
    frame_tracks : Sequence[SingleFrameObjectTrackingTarget]
        A sequence whose elements represent frame-level detections in sequential frames of a video

    """

    @property
    def frame_tracks(self) -> Sequence[SingleFrameObjectTrackingTarget]: ...


## Alternative (that wouldn't allow for additional fields)
# MultiobjectTrackingTarget: TypeAlias = Sequence[SingleFrameObjectTrackingTarget]


class DatumMetadata(protocols.DatumMetadata):
    """
    Typed dictionary containing salient characteristics of video.

    Attributes
    ----------
    id : ReadOnly[str | int]
        Unique datum identifier
    height : ReadOnly[int]
        Video height in pixels
    width : ReadOnly[int]
        Video width in pixels
    time_base : ReadOnly[Fraction]
        Video time base in fractions of a second
    size : ReadOnly[int]
        Video size in bytes
    """

    id: Required[ReadOnly[str | int]]
    height: ReadOnly[int]
    width: ReadOnly[int]
    time_base: ReadOnly[Fraction]
    size: ReadOnly[int]


class DatasetMetadata(protocols.DatasetMetadata):
    """
    Multi-object tracking dataset-level metadata

    Dictionaries satisfying this type require an 'id' for the
    dataset and may provide an index2label field mapping integer
    identifiers for class labels to their string descriptions

    Attributes
    ----------
    id : str
        Identifier for a single Dataset instance
    index2label : NotRequired[ReadOnly[dict[int, str]]]
        Mapping from integer labels to corresponding string descriptions
    """


# These are the *plain* public primitives. They carry NO value-based predicates (no
# `Annotated[..., Is[...]]`): the runtime-verification forms that do live in
# `maite._internals.protocols.runtime_verify.multiobject_tracking` and are re-attached by
# spotcheck at runtime. `MultiobjectTrackingTarget` (above) is the `@runtime_checkable`
# protocol class itself, so `isinstance(x, MultiobjectTrackingTarget)` works. `VideoStream`
# uses `TypeAliasType` for a distinct object identity and a stable static display name.

VideoStream = TypeAliasType("VideoStream", Iterable[VideoFrame])


# Role-based type aliases for convenience.

InputType: TypeAlias = VideoStream

TargetType: TypeAlias = MultiobjectTrackingTarget

DatumMetadataType: TypeAlias = DatumMetadata

Datum: TypeAlias = tuple[InputType, TargetType, DatumMetadataType]


@runtime_checkable
class Dataset(
    gen.Dataset[InputType, TargetType, DatumMetadataType],
    Protocol,
):
    """
    A dataset protocol for the multi-object tracking AI problem,
    providing datum-level access.

    Methods
    -------

    __getitem__(ind: int) -> tuple[VideoStream,
    MultiobjectTrackingTarget, DatumMetadata]
        Retrieve an item from the dataset at a given index. The returned
        tuple contains a model input; a model target; and datum-specific
        metadata.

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
    >>> from dataclasses import dataclass
    >>> from fractions import Fraction
    >>> from maite.protocols import DatasetMetadata, multiobject_tracking as mot
    >>> rng = np.random.default_rng(0)

    For the input data, we will generate 4 video streams with 5 frames
    each. Each frame consists of 8-bit pixels in 3 color channels, with
    a height of 24 pixels and a width of 32 pixels.

    >>> NUM_STREAMS = 4
    >>> NUM_FRAMES = 5
    >>> C, H, W = 3, 24, 32

    >>> streams = list(rng.integers(0, 256, (NUM_STREAMS, NUM_FRAMES, C, H, W), np.uint8))

    Each video stream will use a frame rate of 15 frames per second and
    a clock rate of 90 kHz.

    >>> FRAME_DURATION = Fraction(1, 15)
    >>> TIME_BASE = Fraction(1, 90000)

    For the target data, each video stream will have two objects. Both
    will have a randomly-drawn bounding box in each frame of the stream
    (with lower and upper bounds on the width and height), as well as a
    label chosen at random from 7 classes, a score, and a tracking id.

    >>> NUM_OBJECTS = 2
    >>> LOWER_BOX_SIZE, UPPER_BOX_SIZE = 6, 12
    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    >>> box_sizes = rng.integers(LOWER_BOX_SIZE, UPPER_BOX_SIZE, (NUM_STREAMS, NUM_OBJECTS, NUM_FRAMES, 2))
    >>> box_bottom_rights = rng.integers(box_sizes, np.array([W, H]))
    >>> box_top_lefts = box_bottom_rights - box_sizes

    >>> boxes = np.concatenate([box_top_lefts, box_bottom_rights], axis=3)
    >>> labels = rng.choice(len(CLASSES), (NUM_STREAMS, NUM_OBJECTS))
    >>> scores = np.ones((NUM_STREAMS, NUM_OBJECTS))
    >>> track_ids = np.broadcast_to(np.arange(1, 1 + NUM_OBJECTS), (NUM_STREAMS, NUM_OBJECTS))
    >>> targets = list(zip(boxes, labels, scores, track_ids))

    For the datum metadata, each video stream will have a randomly
    generated location.

    >>> longitudes = rng.uniform(-np.pi, np.pi, NUM_STREAMS)
    >>> latitudes = np.arcsin(rng.uniform(-1, 1, NUM_STREAMS))
    >>> locations = list(np.degrees(np.column_stack((latitudes, longitudes))))

    Next, we will define the classes that are used to return data.

    >>> @dataclass
    ... class MyVideoFrame:
    ...     pixels: np.ndarray
    ...     time_s: float
    ...     pts: int
    ...     frame_index: int

    >>> @dataclass
    ... class MySingleFrameObjectTrackingTarget:
    ...     boxes: np.ndarray
    ...     labels: np.ndarray
    ...     scores: np.ndarray
    ...     track_ids: np.ndarray

    >>> @dataclass
    ... class MyMultiobjectTrackingTarget:
    ...     frame_tracks: list[MySingleFrameObjectTrackingTarget]

    >>> class MyDatumMetadata(mot.DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define a dataset class that can retrieve items from the
    lists we randomly generated in order to return a datum.

    >>> class MyDataset:
    ...     metadata: DatasetMetadata = {
    ...         "id": "dummy_streams",
    ...         "index2label": dict(enumerate(CLASSES)),
    ...     }
    ...
    ...     def __init__(
    ...         self, streams: list[np.ndarray], targets: list[tuple[np.ndarray, ...]], locations: list[np.ndarray]
    ...     ):
    ...         self.streams = streams
    ...         self.targets = targets
    ...         self.locations = locations
    ...
    ...     def __len__(self) -> int:
    ...         return len(self.streams)
    ...
    ...     def __getitem__(self, ind: int) -> tuple[list[MyVideoFrame], MyMultiobjectTrackingTarget, MyDatumMetadata]:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...
    ...         stream = [
    ...             MyVideoFrame(
    ...                 pixels=frame,
    ...                 time_s=(frame_index * float(FRAME_DURATION)),
    ...                 pts=(frame_index * (FRAME_DURATION // TIME_BASE)),
    ...                 frame_index=frame_index,
    ...             )
    ...             for frame_index, frame in enumerate(self.streams[ind])
    ...         ]
    ...
    ...         boxes, labels, scores, track_ids = self.targets[ind]
    ...         frame_tracks = [
    ...             MySingleFrameObjectTrackingTarget(boxes[:, frame_index], labels, scores, track_ids)
    ...             for frame_index in range(NUM_FRAMES)
    ...         ]
    ...         target = MyMultiobjectTrackingTarget(frame_tracks=frame_tracks)
    ...
    ...         latitude, longitude = self.locations[ind]
    ...         datum_metadata = MyDatumMetadata(
    ...             id=ind,
    ...             height=H,
    ...             width=W,
    ...             time_base=TIME_BASE,
    ...             size=self.streams[ind].nbytes,
    ...             latitude=latitude,
    ...             longitude=longitude,
    ...         )
    ...
    ...         return stream, target, datum_metadata

    We instantiate this class and inspect the metadata of the items in
    the dataset.

    >>> dataset: mot.Dataset = MyDataset(streams, targets, locations)
    >>> print([metadata["id"] for _, _, metadata in dataset])
    [0, 1, 2, 3]

    """


@runtime_checkable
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
    __getitem__(ind: int) -> tuple[VideoStream,
    MultiobjectTrackingTarget, DatumMetadata]
        Retrieve an item from the dataset at a given index. The returned
        tuple contains a model input datum; a model target datum; and
        datum-specific metadata.

    __len__() -> int
        Return the number of items in the dataset.

    get_input(ind: int, /) -> VideoStream:
        Retrieve a model input datum from the dataset at a given index.

    get_target(ind: int, /) -> MultiobjectTrackingTarget:
        Retrieve a model target datum from the dataset at a given index.

    get_metadata(ind: int, /) -> DatumMetadata:
        Retrieve datum-specific metadata from the dataset at a given
        index.

    Examples
    --------

    We generate a dummy set of data and use it with a class that
    implements the dataset protocol:

    >>> import numpy as np
    >>> from dataclasses import dataclass
    >>> from fractions import Fraction
    >>> from maite.protocols import DatasetMetadata, multiobject_tracking as mot
    >>> rng = np.random.default_rng(0)

    For the input data, we will generate 4 video streams with 5 frames
    each. Each frame consists of 8-bit pixels in 3 color channels, with
    a height of 24 pixels and a width of 32 pixels.

    >>> NUM_STREAMS = 4
    >>> NUM_FRAMES = 5
    >>> C, H, W = 3, 24, 32

    >>> streams = list(rng.integers(0, 256, (NUM_STREAMS, NUM_FRAMES, C, H, W), np.uint8))

    Each video stream will use a frame rate of 15 frames per second and
    a clock rate of 90 kHz.

    >>> FRAME_DURATION = Fraction(1, 15)
    >>> TIME_BASE = Fraction(1, 90000)

    For the target data, each video stream will have two objects. Both
    will have a randomly-drawn bounding box in each frame of the stream
    (with lower and upper bounds on the width and height), as well as a
    label chosen at random from 7 classes, a score, and a tracking id.

    >>> NUM_OBJECTS = 2
    >>> LOWER_BOX_SIZE, UPPER_BOX_SIZE = 6, 12
    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    >>> box_sizes = rng.integers(LOWER_BOX_SIZE, UPPER_BOX_SIZE, (NUM_STREAMS, NUM_OBJECTS, NUM_FRAMES, 2))
    >>> box_bottom_rights = rng.integers(box_sizes, np.array([W, H]))
    >>> box_top_lefts = box_bottom_rights - box_sizes

    >>> boxes = np.concatenate([box_top_lefts, box_bottom_rights], axis=3)
    >>> labels = rng.choice(len(CLASSES), (NUM_STREAMS, NUM_OBJECTS))
    >>> scores = np.ones((NUM_STREAMS, NUM_OBJECTS))
    >>> track_ids = np.broadcast_to(np.arange(1, 1 + NUM_OBJECTS), (NUM_STREAMS, NUM_OBJECTS))
    >>> targets = list(zip(boxes, labels, scores, track_ids))

    For the datum metadata, each video stream will have a randomly
    generated location.

    >>> longitudes = rng.uniform(-np.pi, np.pi, NUM_STREAMS)
    >>> latitudes = np.arcsin(rng.uniform(-1, 1, NUM_STREAMS))
    >>> locations = list(np.degrees(np.column_stack((latitudes, longitudes))))

    Next, we will define the classes that are used to return data.

    >>> @dataclass
    ... class MyVideoFrame:
    ...     pixels: np.ndarray
    ...     time_s: float
    ...     pts: int
    ...     frame_index: int

    >>> @dataclass
    ... class MySingleFrameObjectTrackingTarget:
    ...     boxes: np.ndarray
    ...     labels: np.ndarray
    ...     scores: np.ndarray
    ...     track_ids: np.ndarray

    >>> @dataclass
    ... class MyMultiobjectTrackingTarget:
    ...     frame_tracks: list[MySingleFrameObjectTrackingTarget]

    >>> class MyDatumMetadata(mot.DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define a dataset class that can retrieve items from the
    lists we randomly generated in order to return a datum.

    >>> class MyFieldwiseDataset:
    ...     metadata: DatasetMetadata = {
    ...         "id": "dummy_streams",
    ...         "index2label": dict(enumerate(CLASSES)),
    ...     }
    ...
    ...     def __init__(
    ...         self, streams: list[np.ndarray], targets: list[tuple[np.ndarray, ...]], locations: list[np.ndarray]
    ...     ):
    ...         self.streams = streams
    ...         self.targets = targets
    ...         self.locations = locations
    ...
    ...     def __len__(self) -> int:
    ...         return len(self.streams)
    ...
    ...     def __getitem__(self, ind: int) -> tuple[list[MyVideoFrame], MyMultiobjectTrackingTarget, MyDatumMetadata]:
    ...         return self.get_input(ind), self.get_target(ind), self.get_metadata(ind)
    ...
    ...     def get_input(self, ind: int, /) -> list[MyVideoFrame]:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         return [
    ...             MyVideoFrame(
    ...                 pixels=frame,
    ...                 time_s=(frame_index * float(FRAME_DURATION)),
    ...                 pts=(frame_index * (FRAME_DURATION // TIME_BASE)),
    ...                 frame_index=frame_index,
    ...             )
    ...             for frame_index, frame in enumerate(self.streams[ind])
    ...         ]
    ...
    ...     def get_target(self, ind: int, /) -> MyMultiobjectTrackingTarget:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         boxes, labels, scores, track_ids = self.targets[ind]
    ...         frame_tracks = [
    ...             MySingleFrameObjectTrackingTarget(boxes[:, frame_index], labels, scores, track_ids)
    ...             for frame_index in range(NUM_FRAMES)
    ...         ]
    ...         return MyMultiobjectTrackingTarget(frame_tracks=frame_tracks)
    ...
    ...     def get_metadata(self, ind: int, /) -> MyDatumMetadata:
    ...         if ind < 0 or ind >= len(self):
    ...             raise IndexError
    ...         latitude, longitude = self.locations[ind]
    ...         return MyDatumMetadata(
    ...             id=ind,
    ...             height=H,
    ...             width=W,
    ...             time_base=TIME_BASE,
    ...             size=self.streams[ind].nbytes,
    ...             latitude=latitude,
    ...             longitude=longitude,
    ...         )

    We instantiate this class and inspect the metadata of the items in
    the dataset.

    >>> dataset: mot.FieldwiseDataset = MyFieldwiseDataset(streams, targets, locations)
    >>> print([metadata["id"] for _, _, metadata in dataset])
    [0, 1, 2, 3]

    """


@runtime_checkable
class DataLoader(
    gen.DataLoader[InputType, TargetType, DatumMetadataType],
    Protocol,
):
    """
    A dataloader protocol for the multi-object tracking AI problem,
    providing batch-level access.

    Methods
    -------

    __iter__() -> Iterator[tuple[Sequence[VideoStream],
    Sequence[MultiobjectTrackingTarget], Sequence[DatumMetadata]]]
        Iterate over batches. The iterator yields each batch as a tuple
        containing a sequence of model inputs; a sequence of model
        targets; and a sequence of datum-specific metadata.

    Examples
    --------

    We create an implementation of the dataloader protocol that yields
    batches containing dummy model inputs, model targets, and
    datum-specific metadata.

    >>> import numpy as np
    >>> from dataclasses import dataclass
    >>> from fractions import Fraction
    >>> from itertools import count
    >>> from typing import Iterator
    >>> from maite.protocols import multiobject_tracking as mot

    We will yield 2 batches. For the input data in each batch, we will
    generate 2 video streams, each with 5 frames composed from 8-bit
    pixels in 3 color channels, with a height of 24 pixels and a width
    of 32 pixels.

    >>> NUM_BATCHES = 2
    >>> NUM_STREAMS = 2
    >>> NUM_FRAMES = 5
    >>> C, H, W = 3, 24, 32

    Each video stream will use a frame rate of 15 frames per second and
    a clock rate of 90 kHz.

    >>> FRAME_DURATION = Fraction(1, 15)
    >>> TIME_BASE = Fraction(1, 90000)

    For the target data in each batch, each video stream will have two
    objects. Both will have a randomly-drawn bounding box in each frame
    of the stream (with lower and upper bounds on the width and height),
    as well as a label chosen at random from 7 classes, a score, and a
    tracking id.

    >>> NUM_OBJECTS = 2
    >>> LOWER_BOX_SIZE, UPPER_BOX_SIZE = 6, 12
    >>> CLASSES = ("ant", "book", "cat", "duck", "elephant", "fish", "goat")

    For the datum metadata in each batch, each video stream will have a
    randomly generated location.

    We will define the classes that are used to return data.

    >>> @dataclass
    ... class MyVideoFrame:
    ...     pixels: np.ndarray
    ...     time_s: float
    ...     pts: int
    ...     frame_index: int

    >>> @dataclass
    ... class MySingleFrameObjectTrackingTarget:
    ...     boxes: np.ndarray
    ...     labels: np.ndarray
    ...     scores: np.ndarray
    ...     track_ids: np.ndarray

    >>> @dataclass
    ... class MyMultiobjectTrackingTarget:
    ...     frame_tracks: list[MySingleFrameObjectTrackingTarget]

    >>> class MyDatumMetadata(mot.DatumMetadata):
    ...     latitude: float
    ...     longitude: float

    Now we will define the dataloader class. It assigns sequential 'id'
    values in the datum metadata, but otherwise generates random values.

    >>> class MyDataLoader:
    ...     def __iter__(
    ...         self,
    ...     ) -> Iterator[tuple[list[list[MyVideoFrame]], list[MyMultiobjectTrackingTarget], list[MyDatumMetadata]]]:
    ...         rng = np.random.default_rng(0)
    ...         datum_id = count()
    ...
    ...         for _ in range(NUM_BATCHES):
    ...             stream_data = list(rng.integers(0, 256, (NUM_STREAMS, NUM_FRAMES, C, H, W), np.uint8))
    ...             streams: list[list[MyVideoFrame]] = [
    ...                 [
    ...                     MyVideoFrame(
    ...                         pixels=frame_pixels,
    ...                         time_s=(frame_index * float(FRAME_DURATION)),
    ...                         pts=(frame_index * (FRAME_DURATION // TIME_BASE)),
    ...                         frame_index=frame_index,
    ...                     )
    ...                     for frame_index, frame_pixels in enumerate(stream_datum)
    ...                 ]
    ...                 for stream_datum in stream_data
    ...             ]
    ...
    ...             box_sizes = rng.integers(LOWER_BOX_SIZE, UPPER_BOX_SIZE, (NUM_STREAMS, NUM_OBJECTS, NUM_FRAMES, 2))
    ...             box_bottom_rights = rng.integers(box_sizes, np.array([W, H]))
    ...             box_top_lefts = box_bottom_rights - box_sizes
    ...             targets: list[MyMultiobjectTrackingTarget] = [
    ...                 MyMultiobjectTrackingTarget(
    ...                     frame_tracks=[
    ...                         MySingleFrameObjectTrackingTarget(boxes[:, frame_index], labels, scores, track_ids)
    ...                         for frame_index in range(NUM_FRAMES)
    ...                     ]
    ...                 )
    ...                 for boxes, labels, scores, track_ids in zip(
    ...                     np.concatenate([box_top_lefts, box_bottom_rights], axis=3),
    ...                     rng.choice(len(CLASSES), (NUM_STREAMS, NUM_OBJECTS)),
    ...                     np.ones((NUM_STREAMS, NUM_OBJECTS)),
    ...                     np.broadcast_to(np.arange(1, 1 + NUM_OBJECTS), (NUM_STREAMS, NUM_OBJECTS)),
    ...                 )
    ...             ]
    ...
    ...             longitudes = rng.uniform(-np.pi, np.pi, NUM_STREAMS)
    ...             latitudes = np.arcsin(rng.uniform(-1, 1, NUM_STREAMS))
    ...             locations = np.degrees(np.column_stack((latitudes, longitudes)))
    ...             datum_metadata: list[MyDatumMetadata] = [
    ...                 MyDatumMetadata(
    ...                     id=next(datum_id),
    ...                     height=H,
    ...                     width=W,
    ...                     time_base=TIME_BASE,
    ...                     size=stream_datum.nbytes,
    ...                     latitude=latitude,
    ...                     longitude=longitude,
    ...                 )
    ...                 for stream_datum, (latitude, longitude) in zip(stream_data, locations)
    ...             ]
    ...
    ...             yield streams, targets, datum_metadata

    We instantiate this class and inspect the datum metadata returned in
    each batch.

    >>> dataloader: mot.DataLoader = MyDataLoader()
    >>> print([[metadata["id"] for metadata in datum_metadata] for _, _, datum_metadata in dataloader])
    [[0, 1], [2, 3]]

    """


@runtime_checkable
class Model(gen.Model[InputType, TargetType], Protocol):
    """
    A model protocol for the multi-object tracking AI problem.

    Implementers must provide a `__call__` method that operates on a batch of model
    inputs (as `Sequence[VideoStream]`) and returns a batch of model targets (as
    `Sequence[MultiobjectTrackingTarget]`)

    Methods
    -------

    __call__(input_batch: Sequence[VideoStream]) -> Sequence[MultiobjectTrackingTarget]
        Make a model prediction for inputs in input batch. Input batch is expected to
        be `Sequence[VideoStream]`. Target batch is expected to be
        `Sequence[MultiobjectTrackingTarget]`.

    Attributes
    ----------

    metadata : ModelMetadata
        A typed dictionary containing at least an 'id' field of type str

    """


@runtime_checkable
class Metric(gen.Metric[TargetType, DatumMetadataType], Protocol):
    """
    A metric protocol for the multi-object tracking AI problem.

    A metric in this sense is expected to measure the level of agreement between model
    predictions and ground-truth labels.

    Methods
    -------

    update(
      pred_batch: Sequence[MultiobjectTrackingTarget],
      target_batch: Sequence[MultiobjectTrackingTarget],
      metadata_batch: Sequence[DatumMetadata]
    ) -> None
        Add predictions and targets (and metadata if applicable) to metric's cache for later calculation.

    compute() -> Mapping[str, Any]
        Compute metric value(s) for currently cached predictions and targets, returned as
        a read-only mapping.

    reset() -> None
        Clear contents of current metric's cache of predictions and targets.

    Attributes
    ----------

    metadata : MetricMetadata
        A typed dictionary containing at least an 'id' field of type str
    """


@runtime_checkable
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
    An augmentation protocol for the multi-object tracking AI problem.

    An augmentation is expected to take a batch of data and return a modified version of
    that batch. Implementers must provide a single method that takes and returns a
    labeled data batch, where a labeled data batch is represented by a tuple of types
    `Sequence[VideoStream]`, `Sequence[MultiobjectTrackingTarget]`, and
    `Sequence[DatumMetadata]`. These correspond to the model input batch type,
    model target batch type, and datum-level metadata batch type, respectively.

    Methods
    -------

    __call__(datum: tuple[Sequence[VideoStream], Sequence[MultiobjectTrackingTarget], Sequence[DatumMetadata]]) ->\
          tuple[Sequence[VideoStream], Sequence[MultiobjectTrackingTarget], Sequence[DatumMetadata]])
        Return a modified version of original data batch. A data batch is represented
        by a tuple of model input batch (as `Sequence[VideoStream]`, model target batch
        (as `Sequence[MultiobjectTrackingTarget]`, and batch metadata
        (as `Sequence[DatumMetadata]`), respectively.

    Attributes
    ----------

    metadata : AugmentationMetadata
        A typed dictionary containing at least an 'id' field of type str
    """
