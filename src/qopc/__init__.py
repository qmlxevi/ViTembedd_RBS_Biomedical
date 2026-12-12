"""qopc - ViT embeddings + quantum orthogonal pyramidal circuits (RBS) for medical images.

Sub-packages:

* :mod:`qopc.quantum`    - RBS conventions, pyramid layouts, loaders, three simulators;
* :mod:`qopc.data`       - LIDC cube folders, MedMNIST files, synthetic data, splits;
* :mod:`qopc.models`     - ViT backbone and classification heads;
* :mod:`qopc.training`   - training loops and embedding extraction;
* :mod:`qopc.evaluation` - metrics, late fusion, statistics, reporting;
* :mod:`qopc.pipeline`   - the cross-validated experiment and the verification study.
"""
__version__ = "2.2.0"
