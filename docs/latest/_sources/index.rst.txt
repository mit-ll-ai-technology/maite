.. maite documentation master file, created by
   sphinx-quickstart on Fri Apr 23 17:23:41 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.


=========================================
Welcome to MAITE's documentation!
=========================================

MAITE (Modular AI Test & Evaluation) is a Python library that makes testing AI models more streamlined and reliable. MAITE defines standardized interfaces for key AI components (such as models, datasets, metrics, and augmentations) and provides high-level utilities (such as the evaluate and predict tasks) that work with any components that conform to the interfaces. This interoperability helps users create reusable components and workflows that rigorously assess the specific challenges their AI system might encounter when deployed. MAITE is being developed under the `Joint AI T&E Infrastructure Capability (JATIC) <https://cdao.pages.jatic.net/public/>`_ program and provides the standardized interfaces that other JATIC capabilities adhere to such as image perturbations from `NRTK <https://github.com/Kitware/nrtk>`_, dataset analysis tools from `DataEval <https://github.com/aria-ml/dataeval>`_, dataset and model implementations from `DataMAITE <https://github.com/openteams-ai/datamaite>`_ and `ModelMAITE <https://github.com/openteams-ai/modelmaite>`_, and orchestration tools such as `CheckMAITE <https://github.com/openteams-ai/checkmaite>`_.

Why MAITE?
==========

AI is powering advances in many different domains such as computer vision, natural language, and autonomous systems. Although AI systems (using deep neural networks) often surpass human-level performance, they are often vulnerable to both naturally arising challenges and malicious attacks. For example, they can fail when the environment changes (e.g., when new objects are sensed under different lighting conditions) or when inputs are corrupted by noise. They are also susceptible to small, carefully crafted input modifications designed to confuse AI models while remaining imperceptible to humans (known as digital "adversarial examples") as well as their physical world analogues. Moreover, the confidence scores reported by AI systems along with their predictions can be poorly calibrated, leading to issues with user trust. Thus, it is critical to understand and mitigate any vulnerabilities or limitations affecting an AI model so that it can be trusted to perform as expected when deployed.

The landscape of open-source AI test and evaluation (T&E) tools is expansive and constantly growing--not only in terms of the variety of components available (models, datasets, augmentations, and metrics), but also in terms of library authors, frameworks (e.g., PyTorch, TensorFlow, JAX), modalities (e.g., images, sound, text, internet traffic), subproblems (e.g., image classification, object detection, text classification), and applications (e.g., vehicle identification, network activity classification, facial recognition). However, separately developed software tools that work on the same problem rarely work seamlessly together, creating the need for ad-hoc compatibility shims that can be time consuming and fragile. This is the problem that the MAITE library is trying to solve within the diverse ecosystem of T&E libraries.

Test & Evaluation Tasks
=======================

MAITE's protocols and high-level T&E utilities such as ``evaluate`` and ``predict`` allows users to execute T&E tasks such as:

- Evaluating the performance of a model on a (clean) dataset
- Evaluating the performance of a model on a synthetically perturbed dataset
- Evaluating the performance of a model with respect to increasing levels of perturbation severity
- Getting the predictions of a model on a (clean) dataset
- Getting the predictions of a model on a synthetically perturbed dataset

Additional T&E tasks are enabled by the broader JATIC ecosystem, e.g., model analysis/explainability (e.g., saliency maps) with XAITK and dataset analysis (e.g., outlier detection) with DataEval.

Installation
============

MAITE is architecture independent and has been tested on Linux and macOS systems. There are no 
inherent requirements related to memory, GPUs, or internet connectivity. However, models and/or 
datasets being used with MAITE may have their own requirements. For example, a MAITE-compliant 
model wrapper backed by a model hosted online would require internet access, and a dataset that 
loads all data points into memory would require a certain amount of RAM.

To install the current version the Python Package Index (PyPI), run::

   pip install maite

To install the current version from conda-forge, run::

   conda install -c conda-forge maite

To install from source, run::

   git clone https://github.com/mit-ll-ai-technology/maite
   cd maite
   pip install .

Evaluation Example
==================

We illustrate MAITE protocols and the ``evaluate`` task with a toy image classification example, but the same pattern applies to any AI problem.

.. code-block:: python

   import numpy as np
   import numpy.typing as npt
   from collections.abc import Sequence
   from maite.protocols import ArrayLike, DatasetMetadata, DatumMetadata, MetricMetadata, ModelMetadata
   from maite.protocols import image_classification as ic
   from maite.tasks import evaluate

We set up a tiny three-class problem in which the class of an image is the index of its brightest channel.

.. code-block:: python

   def make_image(bright_channel: int) -> npt.NDArray:
      img = np.full((3, 4, 4), 0.1)
      img[bright_channel] = 0.9
      return img

   images = [make_image(c) for c in [0, 1, 2, 0]]
   targets = [np.eye(3)[t] for t in [0, 1, 2, 1]]  # note: last image is mislabeled

We create a Model that predicts the brightest-channel class for each image in a batch, returning a prediction vector per image.

.. code-block:: python

   class ChannelClassifier:
      metadata: ModelMetadata = {"id": "ChannelClassifier"}
      def __call__(self, batch: Sequence[ArrayLike]) -> Sequence[npt.NDArray]:
         preds = []
         for x in batch:
               cls = int(np.asarray(x).mean(axis=(1, 2)).argmax())
               preds.append(np.eye(3)[cls])
         return preds

We define a Metric that accumulates predictions and targets across batches and computes accuracy on compute.

.. code-block:: python

   class Accuracy:
      metadata: MetricMetadata = {"id": "accuracy"}
      def __init__(self) -> None:
         self.reset()
      def reset(self) -> None:
         self._correct = 0
         self._total = 0
      def update(
         self,
         preds: Sequence[ArrayLike],
         targets: Sequence[ArrayLike],
         metadata: Sequence[DatumMetadata],
      ) -> None:
         pred_classes = np.vstack([np.asarray(p) for p in preds]).argmax(axis=1)
         true_classes = np.vstack([np.asarray(t) for t in targets]).argmax(axis=1)
         self._correct += int((pred_classes == true_classes).sum())
         self._total += len(pred_classes)
      def compute(self) -> dict[str, float]:
         return {"accuracy": self._correct / self._total}

We create a Dataset that returns an (input, target, metadata) 3-tuple per index.

.. code-block:: python

   class ImageDataset:
      metadata: DatasetMetadata = {"id": "example_dataset"}
      def __init__(self, images: list[npt.NDArray], targets: list[npt.NDArray]) -> None:
         self.images = images
         self.targets = targets
      def __len__(self) -> int:
         return len(self.images)
      def __getitem__(self, i: int) -> tuple[npt.NDArray, npt.NDArray, DatumMetadata]:
         md: DatumMetadata = {"id": i}
         return self.images[i], self.targets[i], md

We typehint each instance against its protocol so a static type checker can verify compliance, then run ``evaluate``. Passing a dataset (rather than a dataloader) lets ``evaluate`` build batches of ``batch_size`` internally.

.. code-block:: python

   model: ic.Model = ChannelClassifier()
   metric: ic.Metric = Accuracy()
   dataset: ic.Dataset = ImageDataset(images, targets)
   metric_results, _, _ = evaluate(
      model=model,
      metric=metric,
      dataset=dataset,
      batch_size=2,
   )

   print(metric_results)

Three of the four images are classified in agreement with their (possibly noisy) targets, so the output is:

.. code-block:: python

   {'accuracy': 0.75}

Learning about MAITE
====================

Our docs are divided into four sections: Tutorials, How-Tos, Explanations, and 
Reference.

If you want to get a bird's-eye view of what MAITE is all about, check out our
**Tutorials**. For folks who have already used the MAITE library, our **How-Tos** and 
**Reference** materials can help acquaint you with the unique capabilities that are 
offered by MAITE. Finally, **Explanations** provide readers with taxonomies, 
design principles, recommendations, and other articles that will enrich their 
understanding of the MAITE library.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   tutorials
   how_tos
   explanation
   api_reference
   glossary

.. toctree::
   :maxdepth: 1
   
   changes

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

Disclaimer
==========

DISTRIBUTION STATEMENT A. Approved for public release. Distribution is unlimited.

© 2024-2026 MASSACHUSETTS INSTITUTE OF TECHNOLOGY

* Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014)
* SPDX-License-Identifier: MIT

This material is based upon work supported by the Chief Digital and Artificial Intelligence Office and the Under Secretary of Defense for Research and Engineering under Air Force Contract No. FA8702-15-D-0001. The views, findings, conclusions, and recommendations contained herein are those of the author(s) and should not be interpreted as necessarily representing the official policies or endorsements, either expressed or implied, of the U.S. Government.

The software/firmware is provided to you on an As-Is basis.