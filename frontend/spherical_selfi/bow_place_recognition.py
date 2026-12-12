"""Panoramic bag-of-words place recognition for loop closure.

This is a DBoW2/FBoW-style recognizer for *float* descriptors (SuperPoint,
256-D, L2-normalised) adapted to equirectangular panoramas:

* a hierarchical k-means vocabulary tree (branching ``k``, depth ``L``) maps a
  descriptor to one of ``<= k**L`` visual words with ``L`` small matrix
  products;
* every keyframe is a sparse TF-IDF vector, scored with the DBoW2 L1 score
  ``s(a, b) = 1 - 0.5 * |a - b|_1 = sum_w min(a_w, b_w)`` through an inverted
  index, so a query only touches the posting lists of its own words;
* scores are normalised by the score against the temporally previous keyframe
  (DBoW2's eta-normalisation), grouped into temporal islands and checked for
  temporal consistency across consecutive windows;
* panorama adaptation: the term frequency of a word is the *solid angle* of its
  keypoints (ERP pixel area is proportional to ``cos(latitude)``), so the
  oversampled polar rows of an ERP image do not dominate the histogram.  A full
  panorama observes the complete viewing sphere, therefore its word histogram
  is invariant to the heading (yaw) by construction; an optional yaw-binned
  spatial check verifies that shared words agree on one heading offset.

See ``docs/loop_bow_panorama_note.md`` for the derivations and complexity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from geometry.panorama_loop_contracts import (
    DenseSphericalLoopMeasurement,
    LoopPoseMeasurement,
    PanoramaLoopVerification,
)
from geometry.sim3 import sim3_components, sim3_from_components, weighted_umeyama
from geometry.spherical_erp import erp_pixel_to_unit_ray, sample_erp_with_wrap

BOW_VOCABULARY_FORMAT = "panogs_bow_vocabulary_v1"


# ---------------------------------------------------------------------------
# Vocabulary tree
# ---------------------------------------------------------------------------


def _kmeans_plus_plus_init(
    data: torch.Tensor,
    clusters: int,
    generator: torch.Generator,
) -> torch.Tensor:
    count = int(data.shape[0])
    norms = data.square().sum(dim=-1)

    def squared_distance(center: torch.Tensor) -> torch.Tensor:
        # |x|^2 - 2x.c + |c|^2 keeps the temporary at N floats (no NxD copy).
        return (norms - 2.0 * (data @ center) + center.square().sum()).clamp_min(0.0)

    first = int(torch.randint(count, (1,), generator=generator, device="cpu").item())
    centers = [data[first]]
    distance = squared_distance(centers[0])
    for _ in range(1, clusters):
        total = distance.sum()
        if not bool(torch.isfinite(total)) or float(total) <= 0.0:
            index = int(torch.randint(count, (1,), generator=generator, device="cpu").item())
        else:
            probability = (distance / total).double().cpu()
            index = int(torch.multinomial(probability, 1, generator=generator).item())
        centers.append(data[index])
        distance = torch.minimum(distance, squared_distance(data[index]))
    return torch.stack(centers, dim=0)


def _assign_to_centers(data: torch.Tensor, centers: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    center_norm = centers.square().sum(dim=-1)
    labels = []
    for start in range(0, int(data.shape[0]), chunk):
        block = data[start : start + chunk]
        distance = center_norm.view(1, -1) - 2.0 * (block @ centers.T)
        labels.append(distance.argmin(dim=-1))
    return torch.cat(labels, dim=0)


def kmeans(
    data: torch.Tensor,
    clusters: int,
    *,
    iterations: int = 10,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain Lloyd k-means with k-means++ seeding; returns (centers, labels)."""

    centers = _kmeans_plus_plus_init(data, clusters, generator)
    labels = _assign_to_centers(data, centers)
    for _ in range(max(0, int(iterations))):
        sums = torch.zeros_like(centers).index_add_(0, labels, data)
        counts = torch.bincount(labels, minlength=clusters).to(data.dtype)
        nonempty = counts > 0
        updated = torch.where(
            nonempty[:, None], sums / counts.clamp_min(1.0)[:, None], centers
        )
        if torch.allclose(updated, centers, atol=1.0e-7, rtol=0.0):
            centers = updated
            break
        centers = updated
        labels = _assign_to_centers(data, centers)
    return centers, labels


@dataclass
class BowVocabulary:
    """Hierarchical k-means vocabulary tree stored in breadth-first order.

    Node 0 is the root.  The children of node ``n`` are the contiguous rows
    ``first_child[n] : first_child[n] + num_children[n]``; leaves have
    ``first_child == -1`` and a word id ``node_word >= 0``.
    """

    centers: torch.Tensor
    first_child: torch.Tensor
    num_children: torch.Tensor
    node_word: torch.Tensor
    word_idf: torch.Tensor
    branching: int
    depth: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = int(self.centers.shape[0])
        if self.centers.ndim != 2 or nodes < 1:
            raise ValueError("Vocabulary centers must have shape NodesxD")
        for name in ("first_child", "num_children", "node_word"):
            if tuple(getattr(self, name).shape) != (nodes,):
                raise ValueError(f"Vocabulary {name} must have one entry per node")
        leaves = int((self.node_word >= 0).sum())
        if leaves != int(self.word_idf.numel()) or leaves < 1:
            raise ValueError("Vocabulary leaf count must equal the IDF table size")
        self.centers = self.centers.float().contiguous()
        self.first_child = self.first_child.long()
        self.num_children = self.num_children.long()
        self.node_word = self.node_word.long()
        self.word_idf = self.word_idf.float()
        self._center_norm = self.centers.square().sum(dim=-1)
        self._idf_numpy = self.word_idf.detach().cpu().numpy().astype(np.float64)

    @property
    def num_words(self) -> int:
        return int(self.word_idf.numel())

    @property
    def descriptor_dim(self) -> int:
        return int(self.centers.shape[1])

    @torch.no_grad()
    def transform(self, descriptors: torch.Tensor) -> torch.Tensor:
        """Quantize NxD descriptors to word ids with one batched descent per level."""

        if descriptors.ndim != 2 or int(descriptors.shape[1]) != self.descriptor_dim:
            raise ValueError(
                f"BoW vocabulary expects Nx{self.descriptor_dim} descriptors, "
                f"got {tuple(descriptors.shape)}"
            )
        value = descriptors.detach().to(device=self.centers.device, dtype=torch.float32)
        count = int(value.shape[0])
        node = torch.zeros(count, dtype=torch.long, device=value.device)
        if count == 0:
            return node
        offsets = torch.arange(max(1, int(self.branching)), device=value.device)
        for _ in range(int(self.depth)):
            first = self.first_child[node]
            active = first >= 0
            if not bool(active.any()):
                break
            base = first.clamp_min(0)
            valid = offsets.view(1, -1) < self.num_children[node].view(-1, 1)
            child = torch.where(valid, base.view(-1, 1) + offsets.view(1, -1), base.view(-1, 1))
            distance = self._center_norm[child] - 2.0 * torch.einsum(
                "nd,nkd->nk", value, self.centers[child]
            )
            distance = distance.masked_fill(~valid, float("inf"))
            best = child.gather(1, distance.argmin(dim=1, keepdim=True))[:, 0]
            node = torch.where(active, best, node)
        word = self.node_word[node]
        if bool((word < 0).any()):
            raise RuntimeError("BoW vocabulary descent ended at an internal node")
        return word

    def idf_numpy(self) -> np.ndarray:
        return self._idf_numpy

    # -- persistence -------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            format=np.array(BOW_VOCABULARY_FORMAT),
            centers=self.centers.detach().cpu().numpy().astype(np.float32),
            first_child=self.first_child.detach().cpu().numpy().astype(np.int32),
            num_children=self.num_children.detach().cpu().numpy().astype(np.int32),
            node_word=self.node_word.detach().cpu().numpy().astype(np.int32),
            word_idf=self.word_idf.detach().cpu().numpy().astype(np.float32),
            branching=np.array(int(self.branching)),
            depth=np.array(int(self.depth)),
            metadata=np.array(json.dumps(self.metadata, sort_keys=True)),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BowVocabulary":
        source = Path(str(path)).expanduser()
        if not source.is_file():
            raise FileNotFoundError(
                f"BoW vocabulary file does not exist: {source}. Train one with "
                "tools/train_bow_vocabulary.py (see docs/loop_bow_panorama_note.md)."
            )
        with np.load(source, allow_pickle=False) as payload:
            version = str(payload["format"])
            if version != BOW_VOCABULARY_FORMAT:
                raise ValueError(
                    f"Unsupported BoW vocabulary format {version!r} in {source}"
                )
            metadata = json.loads(str(payload["metadata"]))
            metadata["path"] = str(source)
            return cls(
                centers=torch.from_numpy(payload["centers"].astype(np.float32)),
                first_child=torch.from_numpy(payload["first_child"].astype(np.int64)),
                num_children=torch.from_numpy(payload["num_children"].astype(np.int64)),
                node_word=torch.from_numpy(payload["node_word"].astype(np.int64)),
                word_idf=torch.from_numpy(payload["word_idf"].astype(np.float32)),
                branching=int(payload["branching"]),
                depth=int(payload["depth"]),
                metadata=metadata,
            )

    # -- training ----------------------------------------------------------

    @classmethod
    def train(
        cls,
        descriptors: torch.Tensor,
        *,
        branching: int = 10,
        depth: int = 4,
        iterations: int = 10,
        seed: int = 0,
        idf_descriptors: torch.Tensor | None = None,
        idf_image_index: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> "BowVocabulary":
        """Build the tree with recursive k-means and DBoW2 IDF weights.

        ``idf_descriptors``/``idf_image_index`` (defaults: the training set
        with no image grouping) give the documents used for
        ``idf_w = log(N_images / N_images_containing_w)``.
        """

        if descriptors.ndim != 2 or int(descriptors.shape[0]) < 1:
            raise ValueError("Vocabulary training requires NxD descriptors")
        k = max(2, int(branching))
        levels = max(1, int(depth))
        data = descriptors.detach().float()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) & 0x7FFFFFFF)
        centers: list[torch.Tensor] = [torch.zeros(int(data.shape[1]), device=data.device)]
        first_child: list[int] = [-1]
        num_children: list[int] = [0]
        level: list[int] = [0]
        members: dict[int, torch.Tensor] = {0: torch.arange(int(data.shape[0]), device=data.device)}
        queue: deque[int] = deque([0])
        processed = 0
        while queue:
            node = queue.popleft()
            index = members.pop(node)
            if level[node] >= levels or int(index.numel()) <= 1:
                continue
            subset = data[index]
            if int(index.numel()) <= k:
                child_centers = subset
                labels = torch.arange(int(index.numel()), device=data.device)
            else:
                child_centers, labels = kmeans(
                    subset, k, iterations=iterations, generator=generator
                )
            present = torch.unique(labels)
            first_child[node] = len(centers)
            num_children[node] = int(present.numel())
            for label in present.tolist():
                child = len(centers)
                centers.append(child_centers[int(label)])
                first_child.append(-1)
                num_children.append(0)
                level.append(level[node] + 1)
                members[child] = index[labels == int(label)]
                queue.append(child)
            processed += 1
            if log is not None and processed % 200 == 0:
                log(f"vocabulary: split {processed} nodes, {len(centers)} nodes total")
        first_child_tensor = torch.tensor(first_child, dtype=torch.long)
        node_word = torch.full((len(centers),), -1, dtype=torch.long)
        leaves = torch.nonzero(first_child_tensor < 0, as_tuple=False).flatten()
        node_word[leaves] = torch.arange(int(leaves.numel()), dtype=torch.long)
        vocabulary = cls(
            centers=torch.stack(centers, dim=0).cpu(),
            first_child=first_child_tensor,
            num_children=torch.tensor(num_children, dtype=torch.long),
            node_word=node_word,
            word_idf=torch.ones(int(leaves.numel())),
            branching=k,
            depth=levels,
            metadata=dict(metadata or {}),
        )
        idf_source = data.cpu() if idf_descriptors is None else idf_descriptors.detach().float().cpu()
        image_index = (
            torch.arange(int(idf_source.shape[0]))
            if idf_image_index is None
            else idf_image_index.detach().long().cpu()
        )
        words = torch.cat(
            [
                vocabulary.transform(idf_source[start : start + 65536])
                for start in range(0, int(idf_source.shape[0]), 65536)
            ]
        )
        pairs = torch.unique(image_index * vocabulary.num_words + words)
        document_frequency = torch.bincount(
            pairs % vocabulary.num_words, minlength=vocabulary.num_words
        ).double()
        documents = float(torch.unique(image_index).numel())
        # DBoW2: words never observed in the IDF corpus keep weight zero.
        idf = torch.where(
            document_frequency > 0,
            torch.log(documents / document_frequency.clamp_min(1.0)),
            torch.zeros_like(document_frequency),
        ).float()
        vocabulary.word_idf = idf
        vocabulary._idf_numpy = idf.numpy().astype(np.float64)
        vocabulary.metadata.update(
            {
                "num_words": vocabulary.num_words,
                "num_nodes": int(vocabulary.centers.shape[0]),
                "descriptor_dim": vocabulary.descriptor_dim,
                "training_descriptors": int(data.shape[0]),
                "idf_documents": int(documents),
                "kmeans_iterations": int(iterations),
                "seed": int(seed),
            }
        )
        return vocabulary


# ---------------------------------------------------------------------------
# Sparse BoW vectors and inverted index
# ---------------------------------------------------------------------------


def erp_latitude_from_uv(uv: torch.Tensor, height: int) -> torch.Tensor:
    """Latitude in radians of ERP pixel coordinates (pixel centre = index+0.5)."""

    return math.pi * (uv[..., 1].float() / float(height) - 0.5)


def bow_vector(
    words: np.ndarray,
    idf: np.ndarray,
    weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a sorted sparse, L1-normalised TF-IDF vector.

    ``weight`` is the per-keypoint term weight; the panoramic recognizer passes
    the keypoint solid angle ``cos(latitude)`` so TF is an area fraction.
    """

    word_array = np.asarray(words, dtype=np.int64)
    if word_array.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    term = (
        np.ones(word_array.shape[0], dtype=np.float64)
        if weight is None
        else np.asarray(weight, dtype=np.float64).clip(min=0.0)
    )
    unique, inverse = np.unique(word_array, return_inverse=True)
    frequency = np.bincount(inverse, weights=term, minlength=unique.shape[0])
    total = float(term.sum())
    if total <= 0.0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    value = frequency / total * idf[unique]
    keep = value > 0.0
    unique, value = unique[keep], value[keep]
    norm = float(value.sum())
    if norm <= 0.0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    return unique, (value / norm).astype(np.float32)


def l1_score(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
) -> float:
    """DBoW2 L1 score ``1 - 0.5|a-b|_1`` of two L1-normalised sparse vectors."""

    common, first_index, second_index = np.intersect1d(
        first[0], second[0], assume_unique=True, return_indices=True
    )
    if common.size == 0:
        return 0.0
    return float(np.minimum(first[1][first_index], second[1][second_index]).sum())


class InvertedIndex:
    """Append-only inverted file: word -> (document ids, word weights)."""

    def __init__(self, num_words: int) -> None:
        self.num_words = int(num_words)
        self.num_documents = 0
        self._documents: list[np.ndarray | None] = [None] * self.num_words
        self._weights: list[np.ndarray | None] = [None] * self.num_words
        self._counts = np.zeros(self.num_words, dtype=np.int64)

    def add(self, vector: tuple[np.ndarray, np.ndarray]) -> int:
        document = self.num_documents
        for word, weight in zip(vector[0].tolist(), vector[1].tolist()):
            count = int(self._counts[word])
            documents = self._documents[word]
            if documents is None or count >= int(documents.shape[0]):
                capacity = max(8, 2 * count)
                grown_documents = np.empty(capacity, dtype=np.int32)
                grown_weights = np.empty(capacity, dtype=np.float32)
                if documents is not None:
                    grown_documents[:count] = documents[:count]
                    grown_weights[:count] = self._weights[word][:count]  # type: ignore[index]
                self._documents[word] = grown_documents
                self._weights[word] = grown_weights
            self._documents[word][count] = document  # type: ignore[index]
            self._weights[word][count] = weight  # type: ignore[index]
            self._counts[word] = count + 1
        self.num_documents += 1
        return document

    def score(self, vector: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, int]:
        """Return L1 scores against all documents and the touched posting count.

        Only the posting lists of the query's words are visited, so the cost is
        ``O(sum_w |postings(w)|)`` instead of ``O(N_documents * D)``.
        """

        documents: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for word, weight in zip(vector[0].tolist(), vector[1].tolist()):
            count = int(self._counts[word])
            if count == 0:
                continue
            documents.append(self._documents[word][:count])  # type: ignore[index]
            values.append(np.minimum(self._weights[word][:count], weight))  # type: ignore[index]
        if not documents:
            return np.zeros(self.num_documents, dtype=np.float64), 0
        document_ids = np.concatenate(documents)
        scores = np.bincount(
            document_ids,
            weights=np.concatenate(values),
            minlength=self.num_documents,
        )
        return scores, int(document_ids.shape[0])

    def truncate(self, num_documents: int) -> None:
        """Drop every document id ``>= num_documents`` (transaction rollback)."""

        keep = max(0, int(num_documents))
        if keep >= self.num_documents:
            return
        for word in np.nonzero(self._counts)[0].tolist():
            count = int(self._counts[word])
            documents = self._documents[word][:count]  # type: ignore[index]
            # Postings are appended in increasing document order.
            self._counts[word] = int(np.searchsorted(documents, keep, side="left"))
        self.num_documents = keep


# ---------------------------------------------------------------------------
# Keyframe records and retrieval
# ---------------------------------------------------------------------------


@dataclass
class BowKeyframe:
    """One indexed panorama keyframe (the window anchor frame)."""

    window_id: int
    frame_index: int
    frame_id: int
    image_size: tuple[int, int]
    keypoints_xy: torch.Tensor
    uv: torch.Tensor
    descriptors: torch.Tensor
    scores: torch.Tensor
    bearing: torch.Tensor
    depth: torch.Tensor
    area: torch.Tensor
    words: np.ndarray
    longitude: np.ndarray
    vector: tuple[np.ndarray, np.ndarray]
    local_pose: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.uv.shape[0])


@dataclass(frozen=True)
class BowCandidate:
    position: int
    window_id: int
    raw_score: float
    normalized_score: float
    island_score: float
    island: tuple[int, int]
    temporal_consistency: int
    yaw_peak_fraction: float | None = None
    yaw_offset_rad: float | None = None


def yaw_consistency(
    query: BowKeyframe,
    candidate: BowKeyframe,
    *,
    bins: int = 36,
    max_occurrences: int = 4,
) -> tuple[float, float]:
    """Fraction of shared-word mass agreeing on one heading offset.

    Valid only for (near) gravity-aligned panoramas: for those, a revisit is a
    pure yaw rotation, i.e. a circular shift of keypoint longitudes.
    """

    shared = np.intersect1d(query.vector[0], candidate.vector[0], assume_unique=True)
    if shared.size == 0:
        return 0.0, 0.0
    query_mask = np.isin(query.words, shared)
    candidate_mask = np.isin(candidate.words, shared)
    query_words, query_longitude = query.words[query_mask], query.longitude[query_mask]
    candidate_words = candidate.words[candidate_mask]
    candidate_longitude = candidate.longitude[candidate_mask]
    query_order = np.argsort(query_words, kind="stable")
    candidate_order = np.argsort(candidate_words, kind="stable")
    query_words, query_longitude = query_words[query_order], query_longitude[query_order]
    candidate_words = candidate_words[candidate_order]
    candidate_longitude = candidate_longitude[candidate_order]
    query_start = np.searchsorted(query_words, shared, side="left")
    query_stop = np.searchsorted(query_words, shared, side="right")
    candidate_start = np.searchsorted(candidate_words, shared, side="left")
    candidate_stop = np.searchsorted(candidate_words, shared, side="right")
    histogram = np.zeros(max(3, int(bins)), dtype=np.float64)
    two_pi = 2.0 * math.pi
    for q0, q1, c0, c1 in zip(query_start, query_stop, candidate_start, candidate_stop):
        q_count, c_count = int(q1 - q0), int(c1 - c0)
        if q_count == 0 or c_count == 0 or q_count > max_occurrences or c_count > max_occurrences:
            continue
        delta = (
            query_longitude[q0:q1, None] - candidate_longitude[None, c0:c1]
        ).reshape(-1) % two_pi
        index = np.floor(delta / two_pi * histogram.shape[0]).astype(np.int64) % histogram.shape[0]
        np.add.at(histogram, index, 1.0 / float(q_count * c_count))
    total = float(histogram.sum())
    if total <= 0.0:
        return 0.0, 0.0
    window = histogram + np.roll(histogram, 1) + np.roll(histogram, -1)
    peak = int(window.argmax())
    return float(window[peak] / total), float((peak + 0.5) * two_pi / histogram.shape[0])


class PanoramaBowPlaceRecognizer:
    """Panoramic DBoW2-style keyframe database with islands and consistency."""

    def __init__(
        self,
        vocabulary: BowVocabulary,
        *,
        min_normalized_score: float = 0.3,
        min_raw_score: float = 0.01,
        min_reference_score: float = 0.05,
        eta_normalization: bool = True,
        island_max_gap: int = 3,
        temporal_consistency: int = 1,
        solid_angle_tf: bool = True,
        max_keypoints: int = 1024,
        yaw_check: bool = False,
        yaw_bins: int = 36,
        yaw_min_peak_fraction: float = 0.2,
    ) -> None:
        self.vocabulary = vocabulary
        self.min_normalized_score = float(min_normalized_score)
        self.min_raw_score = float(min_raw_score)
        self.min_reference_score = float(min_reference_score)
        self.eta_normalization = bool(eta_normalization)
        self.island_max_gap = max(1, int(island_max_gap))
        self.temporal_consistency = max(0, int(temporal_consistency))
        self.solid_angle_tf = bool(solid_angle_tf)
        self.max_keypoints = max(1, int(max_keypoints))
        self.yaw_check = bool(yaw_check)
        self.yaw_bins = max(3, int(yaw_bins))
        self.yaw_min_peak_fraction = float(yaw_min_peak_fraction)
        self.index = InvertedIndex(vocabulary.num_words)
        self.keyframes: list[BowKeyframe] = []
        # (query window id, islands as (first window id, last window id)).
        self._history: deque[tuple[int, tuple[tuple[int, int], ...]]] = deque(
            maxlen=max(1, self.temporal_consistency)
        )

    # -- encoding ----------------------------------------------------------

    def encode(
        self,
        *,
        window_id: int,
        frame_index: int,
        frame_id: int,
        keypoints_xy: torch.Tensor,
        descriptors: torch.Tensor,
        scores: torch.Tensor,
        image_size: tuple[int, int],
        depth_map: torch.Tensor,
        local_pose: torch.Tensor,
        depth_hw: tuple[int, int] | None = None,
    ) -> BowKeyframe:
        """Quantize one keyframe and lift its keypoints with the window depth."""

        height, width = (int(value) for value in image_size)
        xy = keypoints_xy.detach().float().cpu()
        descriptor = descriptors.detach().cpu()
        score = scores.detach().float().cpu()
        if int(xy.shape[0]) > self.max_keypoints:
            keep = torch.topk(score, k=self.max_keypoints, sorted=True).indices
            xy, descriptor, score = xy[keep], descriptor[keep], score[keep]
        uv = xy + 0.5
        bearing = erp_pixel_to_unit_ray(uv, height, width).float()
        latitude = erp_latitude_from_uv(uv, height)
        area = torch.cos(latitude).clamp_min(1.0e-3)
        longitude = torch.remainder(2.0 * math.pi * (uv[:, 0] / float(width) - 0.5), 2.0 * math.pi)
        depth_map_value = depth_map.detach().float().cpu()
        depth_height, depth_width = (
            (int(depth_map_value.shape[-2]), int(depth_map_value.shape[-1]))
            if depth_hw is None
            else tuple(int(value) for value in depth_hw)
        )
        uv_depth = uv.clone()
        uv_depth[:, 0] *= float(depth_width) / float(width)
        uv_depth[:, 1] *= float(depth_height) / float(height)
        if int(uv.shape[0]) > 0:
            depth = sample_erp_with_wrap(
                depth_map_value.reshape(1, 1, depth_height, depth_width),
                uv_depth.reshape(1, -1, 2),
            )[0, :, 0]
        else:
            depth = torch.zeros(0)
        words_tensor = self.vocabulary.transform(descriptor.float())
        words = words_tensor.cpu().numpy().astype(np.int64)
        vector = bow_vector(
            words,
            self.vocabulary.idf_numpy(),
            area.numpy() if self.solid_angle_tf else None,
        )
        return BowKeyframe(
            window_id=int(window_id),
            frame_index=int(frame_index),
            frame_id=int(frame_id),
            image_size=(height, width),
            keypoints_xy=xy,
            uv=uv,
            descriptors=descriptor,
            scores=score,
            bearing=bearing,
            depth=depth.float(),
            area=area.float(),
            words=words,
            longitude=longitude.numpy().astype(np.float32),
            vector=vector,
            local_pose=local_pose.detach().float().cpu(),
        )

    # -- database ----------------------------------------------------------

    def add(self, keyframe: BowKeyframe) -> int:
        position = self.index.add(keyframe.vector)
        if position != len(self.keyframes):
            raise RuntimeError("BoW inverted index and keyframe list are out of sync")
        self.keyframes.append(keyframe)
        return position

    def state(self) -> dict[str, Any]:
        return {"num_documents": len(self.keyframes), "history": list(self._history)}

    def restore(self, state: dict[str, Any]) -> None:
        count = int(state["num_documents"])
        self.index.truncate(count)
        del self.keyframes[count:]
        self._history.clear()
        self._history.extend(state.get("history", []))

    # -- query -------------------------------------------------------------

    def query(
        self,
        keyframe: BowKeyframe,
        *,
        eligible_documents: int,
        max_candidates: int,
    ) -> tuple[list[BowCandidate], dict[str, Any]]:
        stats: dict[str, Any] = {
            "database_keyframes": len(self.keyframes),
            "query_keypoints": keyframe.count,
            "query_words": int(keyframe.vector[0].shape[0]),
            "eligible_keyframes": int(max(0, eligible_documents)),
            "postings_visited": 0,
            "reference_score": None,
            "islands": 0,
            "skipped": None,
        }
        eligible = max(0, min(int(eligible_documents), len(self.keyframes)))
        if keyframe.vector[0].size == 0:
            stats["skipped"] = "empty_query_vector"
            self._record_history(keyframe.window_id, ())
            return [], stats
        reference = 1.0
        if self.eta_normalization:
            if not self.keyframes:
                stats["skipped"] = "no_previous_keyframe"
                self._record_history(keyframe.window_id, ())
                return [], stats
            reference = l1_score(keyframe.vector, self.keyframes[-1].vector)
            stats["reference_score"] = reference
            if reference < self.min_reference_score:
                stats["skipped"] = "reference_score_too_small"
                self._record_history(keyframe.window_id, ())
                return [], stats
        if eligible == 0:
            stats["skipped"] = "no_eligible_keyframes"
            self._record_history(keyframe.window_id, ())
            return [], stats
        raw, visited = self.index.score(keyframe.vector)
        stats["postings_visited"] = visited
        raw = raw[:eligible]
        normalized = raw / max(reference, 1.0e-12)
        selected = np.nonzero(
            (raw >= self.min_raw_score) & (normalized >= self.min_normalized_score)
        )[0]
        if selected.size == 0:
            self._record_history(keyframe.window_id, ())
            return [], stats
        islands: list[tuple[int, int, float, int]] = []

        def close_island(first: int, last: int) -> None:
            members = selected[(selected >= first) & (selected <= last)]
            best = int(members[np.argmax(normalized[members])])
            islands.append((first, last, float(normalized[members].sum()), best))

        start = previous = int(selected[0])
        for position in selected[1:].tolist():
            if int(position) - previous <= self.island_max_gap:
                previous = int(position)
                continue
            close_island(start, previous)
            start = previous = int(position)
        close_island(start, previous)
        islands.sort(key=lambda item: item[2], reverse=True)
        stats["islands"] = len(islands)
        island_windows = tuple(
            (self.keyframes[first].window_id, self.keyframes[last].window_id)
            for first, last, _, _ in islands
        )
        candidates: list[BowCandidate] = []
        rejected_temporal = 0
        rejected_yaw = 0
        for (first, last, island_score, best), window_span in zip(islands, island_windows):
            consistency = self._temporal_consistency(keyframe.window_id, window_span)
            if consistency < self.temporal_consistency:
                rejected_temporal += 1
                continue
            yaw_fraction = None
            yaw_offset = None
            if self.yaw_check:
                yaw_fraction, yaw_offset = yaw_consistency(
                    keyframe, self.keyframes[best], bins=self.yaw_bins
                )
                if yaw_fraction < self.yaw_min_peak_fraction:
                    rejected_yaw += 1
                    continue
            candidates.append(
                BowCandidate(
                    position=best,
                    window_id=self.keyframes[best].window_id,
                    raw_score=float(raw[best]),
                    normalized_score=float(normalized[best]),
                    island_score=island_score,
                    island=window_span,
                    temporal_consistency=consistency,
                    yaw_peak_fraction=yaw_fraction,
                    yaw_offset_rad=yaw_offset,
                )
            )
            if len(candidates) >= max(1, int(max_candidates)):
                break
        stats["rejected_temporal_consistency"] = rejected_temporal
        stats["rejected_yaw_consistency"] = rejected_yaw
        self._record_history(keyframe.window_id, island_windows)
        return candidates, stats

    def _record_history(self, window_id: int, islands: tuple[tuple[int, int], ...]) -> None:
        if self.temporal_consistency > 0:
            self._history.append((int(window_id), tuple(islands)))

    def _temporal_consistency(self, window_id: int, span: tuple[int, int]) -> int:
        """Count consecutive previous queries whose islands overlap ``span``."""

        count = 0
        expected = int(window_id) - 1
        tolerance = self.island_max_gap
        for query_window, islands in reversed(self._history):
            if int(query_window) != expected:
                break
            if not any(
                first - tolerance <= span[1] and span[0] <= last + tolerance
                for first, last in islands
            ):
                break
            count += 1
            expected -= 1
            if count >= self.temporal_consistency:
                break
        return count


# ---------------------------------------------------------------------------
# Geometric verification
# ---------------------------------------------------------------------------


def sim3_ransac(
    target_points: torch.Tensor,
    source_points: torch.Tensor,
    weight: torch.Tensor,
    reference_depth: torch.Tensor,
    *,
    threshold_ratio: float,
    iterations: int = 256,
    refine_iterations: int = 2,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic batched Sim(3) RANSAC mapping target points onto source.

    A correspondence is an inlier when ``|sRx_t + t - x_s| <= tau * d_s``: the
    3-D error is normalised by the source range ``d_s`` so the gate is
    independent of the unknown scene scale.  Returns (transform, inliers,
    relative error).
    """

    count = int(target_points.shape[0])
    if count < 3 or tuple(source_points.shape) != (count, 3):
        raise ValueError("Sim(3) RANSAC requires at least three Nx3 correspondences")
    device, dtype = target_points.device, target_points.dtype
    target = target_points
    source = source_points.to(target)
    weights = weight.to(target).clamp_min(1.0e-8)
    depth = reference_depth.to(target).clamp_min(1.0e-6)
    threshold = max(float(threshold_ratio), 1.0e-8)
    hypotheses = max(1, int(iterations))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    uniform = torch.rand(hypotheses, count, device=device, dtype=dtype, generator=generator)
    gumbel = -torch.log(-torch.log(uniform.clamp(1.0e-7, 1.0 - 1.0e-7)))
    sample = torch.topk(weights.log().view(1, -1) + gumbel, k=3, dim=-1).indices
    target_sample = target[sample]
    source_sample = source[sample]
    target_mean = target_sample.mean(dim=1)
    source_mean = source_sample.mean(dim=1)
    target_centered = target_sample - target_mean[:, None]
    source_centered = source_sample - source_mean[:, None]
    covariance = torch.einsum("kni,knj->kij", target_centered, source_centered) / 3.0
    u, singular, vh = torch.linalg.svd(covariance)
    raw_rotation = vh.transpose(-1, -2) @ u.transpose(-1, -2)
    sign = torch.where(
        torch.linalg.det(raw_rotation) < 0.0,
        raw_rotation.new_tensor(-1.0),
        raw_rotation.new_tensor(1.0),
    )
    correction = torch.eye(3, device=device, dtype=dtype).expand(hypotheses, -1, -1).clone()
    correction[:, -1, -1] = sign
    rotation = vh.transpose(-1, -2) @ correction @ u.transpose(-1, -2)
    variance = target_centered.square().sum(dim=(1, 2)) / 3.0
    scale = (singular[:, 0] + singular[:, 1] + sign * singular[:, 2]) / variance.clamp_min(1.0e-12)
    translation = source_mean - scale[:, None] * torch.einsum("kij,kj->ki", rotation, target_mean)
    predicted = scale[:, None, None] * torch.einsum("kij,nj->kni", rotation, target) + translation[:, None]
    error = (predicted - source.unsqueeze(0)).norm(dim=-1) / depth.view(1, -1)
    inliers = error <= threshold
    support = (inliers.to(dtype) * weights.view(1, -1)).sum(dim=-1)
    degenerate = (
        (variance <= 1.0e-10)
        | ~torch.isfinite(scale)
        | (scale <= 0.0)
        | ~torch.isfinite(support)
    )
    support = torch.where(degenerate, torch.full_like(support, -1.0), support)
    mean_error = (inliers.to(dtype) * error).sum(dim=-1) / inliers.sum(dim=-1).clamp_min(1)
    best_support = support.max()
    ranked = torch.where(
        support >= best_support - 1.0e-8, mean_error, torch.full_like(mean_error, torch.inf)
    )
    best = int(ranked.argmin().item())
    best_inliers = inliers[best]
    transform = sim3_from_components(scale[best], rotation[best], translation[best])
    for _ in range(max(0, int(refine_iterations))):
        if int(best_inliers.sum()) < 3:
            break
        try:
            refined = weighted_umeyama(
                target[best_inliers], source[best_inliers], weights[best_inliers], allow_scale=True
            )
        except ValueError:
            break
        refined_scale, refined_rotation, refined_translation = sim3_components(refined)
        refined_error = (
            refined_scale * (target @ refined_rotation.T) + refined_translation - source
        ).norm(dim=-1) / depth
        refined_inliers = refined_error <= threshold
        if float((refined_inliers.to(dtype) * weights).sum()) + 1.0e-8 < float(
            (best_inliers.to(dtype) * weights).sum()
        ):
            break
        transform, best_inliers = refined, refined_inliers
    final_scale, final_rotation, final_translation = sim3_components(transform)
    final_error = (
        final_scale * (target @ final_rotation.T) + final_translation - source
    ).norm(dim=-1) / depth
    return transform, final_error <= threshold, final_error


def mutual_nearest_neighbor_matches(
    source_descriptors: torch.Tensor,
    target_descriptors: torch.Tensor,
    *,
    min_cosine: float = 0.7,
    max_ratio: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Descriptor mutual nearest neighbours with Lowe's ratio test."""

    source = F.normalize(source_descriptors.float(), dim=-1, eps=1.0e-8)
    target = F.normalize(target_descriptors.float(), dim=-1, eps=1.0e-8)
    if int(source.shape[0]) == 0 or int(target.shape[0]) < 2:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty, torch.zeros(0)
    similarity = source @ target.T
    values, indices = torch.topk(similarity, k=2, dim=-1)
    reverse = similarity.argmax(dim=0)
    source_index = torch.arange(int(source.shape[0]))
    mutual = reverse[indices[:, 0]] == source_index
    distance_first = (2.0 - 2.0 * values[:, 0]).clamp_min(0.0).sqrt()
    distance_second = (2.0 - 2.0 * values[:, 1]).clamp_min(0.0).sqrt()
    ratio_ok = distance_first <= float(max_ratio) * distance_second
    valid = mutual & (values[:, 0] >= float(min_cosine)) & ratio_ok
    return source_index[valid], indices[valid, 0], values[valid, 0].clamp(0.0, 1.0)


KeypointMatcher = Callable[[Any, Any], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class BowVerificationConfig:
    matcher: str = "sphereglue"
    min_matches: int = 48
    min_inliers: int = 32
    min_match_confidence: float = 0.2
    ransac_iterations: int = 256
    inlier_threshold_ratio: float = 0.05
    min_inlier_ratio: float = 0.35
    min_spherical_coverage_bins: int = 4
    coverage_latitude_bins: int = 3
    coverage_longitude_bins: int = 4
    max_scale_change: float = 2.5
    min_depth: float = 0.05
    max_depth: float = 20.0
    mnn_min_cosine: float = 0.7
    mnn_max_ratio: float = 0.9
    seed: int = 123

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "BowVerificationConfig":
        values = dict(config or {})
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown loop_closure.bow_verification keys: {unknown}")
        result = cls(**values)
        result.matcher = str(result.matcher).strip().lower()
        if result.matcher not in {"sphereglue", "mnn", "zt_legacy"}:
            raise ValueError(
                "loop_closure.bow_verification.matcher must be 'sphereglue', 'mnn' or 'zt_legacy'"
            )
        return result


def loop_scale_change(
    scale: float,
    reference_scale: float | None = None,
) -> float:
    """Symmetric scale change ``max(r, 1/r)`` of a loop Sim(3).

    Without a reference ``r`` is the raw window-to-window scale; with the
    graph-predicted relative window scale ``s_t / s_s`` it is the scale
    correction the loop asks for, which is what a plausibility gate should
    bound (window-local units of feed-forward windows differ by up to ~10x).
    Non-finite or non-positive inputs return ``inf``.
    """

    value = float(scale)
    if reference_scale is not None:
        reference = float(reference_scale)
        if not math.isfinite(reference) or reference <= 0.0:
            return float("inf")
        value = value / reference
    if not math.isfinite(value) or value <= 0.0:
        return float("inf")
    return max(value, 1.0 / value)


def verify_bow_keyframes(
    source: BowKeyframe,
    target: BowKeyframe,
    *,
    config: BowVerificationConfig,
    keypoint_matcher: KeypointMatcher | None,
    retrieval_score: float,
    depth_factor_weight: float,
    s2_huber_delta_deg: float,
    loop_dcs_phi: float | None,
    coverage_fn: Callable[..., tuple[int, int]],
    source_keypoints: Any = None,
    target_keypoints: Any = None,
    metadata: dict[str, Any] | None = None,
    reference_scale: float | None = None,
    max_relative_scale_change: float | None = None,
) -> PanoramaLoopVerification:
    """SphereGlue/MNN matching -> depth lifting -> Sim(3) RANSAC -> HALO gates.

    ``source`` is the older (database) keyframe and ``target`` the query, so
    the produced measurement maps target-window coordinates into the source
    window exactly like :meth:`PanoramaLoopDetector.verify_pair`.

    With ``reference_scale`` (the graph-predicted ``s_target / s_source``)
    the scale gate bounds the scale correction relative to the graph by
    ``max_relative_scale_change`` (default ``config.max_scale_change``).
    """

    info = dict(metadata or {})
    info.update(
        {
            "verification_method": f"bow_{config.matcher}_sim3",
            "source_frame_index": int(source.frame_index),
            "target_frame_index": int(target.frame_index),
            "source_frame_id": int(source.frame_id),
            "target_frame_id": int(target.frame_id),
        }
    )

    def reject(reason: str, matches: int = 0, ratio: float = 0.0, residual: float = float("inf")) -> PanoramaLoopVerification:
        return PanoramaLoopVerification(
            False, None, source.window_id, target.window_id, float(retrieval_score),
            0, int(matches), float(ratio), float(residual), reason, info,
        )

    if config.matcher == "sphereglue":
        if keypoint_matcher is None:
            raise RuntimeError(
                "BoW loop verification with matcher='sphereglue' needs the frontend "
                "SphereGlue matcher (SphericalSelfiRuntime.local_ba.matching.type="
                "superpoint_sphereglue).  Set loop_closure.bow_verification.matcher="
                "mnn explicitly to use descriptor mutual nearest neighbours instead."
            )
        source_index, target_index, confidence = keypoint_matcher(source_keypoints, target_keypoints)
    else:
        source_index, target_index, confidence = mutual_nearest_neighbor_matches(
            source.descriptors,
            target.descriptors,
            min_cosine=config.mnn_min_cosine,
            max_ratio=config.mnn_max_ratio,
        )
    source_index = source_index.detach().long().cpu()
    target_index = target_index.detach().long().cpu()
    confidence = confidence.detach().float().cpu()
    keep = confidence >= float(config.min_match_confidence)
    source_index, target_index, confidence = source_index[keep], target_index[keep], confidence[keep]
    source_depth = source.depth[source_index]
    target_depth = target.depth[target_index]
    depth_ok = (
        torch.isfinite(source_depth)
        & torch.isfinite(target_depth)
        & (source_depth >= config.min_depth)
        & (source_depth <= config.max_depth)
        & (target_depth >= config.min_depth)
        & (target_depth <= config.max_depth)
    )
    source_index, target_index = source_index[depth_ok], target_index[depth_ok]
    confidence = confidence[depth_ok]
    source_depth, target_depth = source_depth[depth_ok], target_depth[depth_ok]
    putative = int(source_index.numel())
    info["num_putative_matches"] = putative
    if putative < max(3, int(config.min_matches)):
        return reject("too_few_bow_matches", putative)

    source_bearing = source.bearing[source_index]
    target_bearing = target.bearing[target_index]
    source_pose = source.local_pose
    target_pose = target.local_pose
    source_point = (source_bearing * source_depth[:, None]) @ source_pose[:3, :3].T + source_pose[:3, 3]
    target_point = (target_bearing * target_depth[:, None]) @ target_pose[:3, :3].T + target_pose[:3, 3]
    area = 0.5 * (source.area[source_index] + target.area[target_index])
    seed = (
        int(config.seed)
        + 1_000_003 * int(source.window_id)
        + 10_007 * int(target.window_id)
    ) & 0x7FFFFFFF
    transform, inlier, relative_error = sim3_ransac(
        target_point.double(),
        source_point.double(),
        (area * confidence.clamp_min(1.0e-3)).double(),
        source_depth.double(),
        threshold_ratio=config.inlier_threshold_ratio,
        iterations=config.ransac_iterations,
        seed=seed,
    )
    transform = transform.float()
    inlier = inlier.cpu()
    inlier_count = int(inlier.sum())
    weighted_ratio = float(area[inlier].sum() / area.sum().clamp_min(1.0e-8))
    residual = float(relative_error[inlier].median()) if inlier_count else float("inf")
    scale, rotation, translation = sim3_components(transform)
    median_depth = float(torch.cat([source_depth[inlier], target_depth[inlier]]).median()) if inlier_count else float("nan")
    source_coverage, total_bins = coverage_fn(
        source_bearing[inlier],
        latitude_bins=config.coverage_latitude_bins,
        longitude_bins=config.coverage_longitude_bins,
    )
    target_coverage, _ = coverage_fn(
        target_bearing[inlier],
        latitude_bins=config.coverage_latitude_bins,
        longitude_bins=config.coverage_longitude_bins,
    )
    rotation_angle = float(
        torch.atan2(
            0.5 * torch.stack(
                [
                    rotation[2, 1] - rotation[1, 2],
                    rotation[0, 2] - rotation[2, 0],
                    rotation[1, 0] - rotation[0, 1],
                ]
            ).norm(),
            (0.5 * (rotation.trace() - 1.0)).clamp(-1.0, 1.0),
        )
    )
    info.update(
        {
            "verified_num_matches": inlier_count,
            "inlier_count": inlier_count,
            "solid_angle_inlier_ratio": weighted_ratio,
            "unweighted_inlier_ratio": float(inlier.float().mean()),
            "median_relative_residual": residual,
            "median_match_depth": median_depth,
            "alignment_scale": float(scale),
            "alignment_rotation_deg": math.degrees(rotation_angle),
            "alignment_translation_depth_ratio": float(translation.norm()) / max(median_depth, 1.0e-8)
            if math.isfinite(median_depth)
            else float("nan"),
            "spherical_coverage_bins": int(min(source_coverage, target_coverage)),
            "source_spherical_coverage_bins": int(source_coverage),
            "target_spherical_coverage_bins": int(target_coverage),
            "total_spherical_coverage_bins": int(total_bins),
            "ransac_iterations": int(config.ransac_iterations),
            "ransac_seed": int(seed),
        }
    )
    if inlier_count < max(3, int(config.min_inliers)):
        return reject("too_few_bow_sim3_inliers", inlier_count, weighted_ratio, residual)
    if weighted_ratio < float(config.min_inlier_ratio):
        return reject("insufficient_solid_angle_inlier_ratio", inlier_count, weighted_ratio, residual)
    if min(source_coverage, target_coverage) < int(config.min_spherical_coverage_bins):
        return reject("insufficient_spherical_coverage", inlier_count, weighted_ratio, residual)
    if reference_scale is not None:
        max_scale = max(
            float(
                config.max_scale_change
                if max_relative_scale_change is None
                else max_relative_scale_change
            ),
            1.0,
        )
        info["reference_scale"] = float(reference_scale)
    else:
        max_scale = max(float(config.max_scale_change), 1.0)
    scale_change = loop_scale_change(float(scale), reference_scale)
    info["scale_change"] = float(scale_change)
    if scale_change > max_scale:
        return reject("sim3_scale_change_too_large", inlier_count, weighted_ratio, residual)
    if not bool(torch.isfinite(transform).all()):
        return reject("non_finite_sim3", inlier_count, weighted_ratio, residual)

    information = transform.new_tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.5]) * max(
        1.0, float(inlier_count) * weighted_ratio
    )
    factor = LoopPoseMeasurement(
        kind="sim3",
        source=int(source.window_id),
        target=int(target.window_id),
        measurement_target_to_source=transform.detach(),
        information_diag=information.detach(),
        edge_type="loop",
        dcs_phi=loop_dcs_phi,
        metadata=info,
    )
    dense_weight = area[inlier]
    dense_weight = dense_weight / dense_weight.mean().clamp_min(1.0e-8)
    dense = DenseSphericalLoopMeasurement(
        source=int(source.window_id),
        target=int(target.window_id),
        source_local_pose=source.local_pose.detach(),
        target_local_pose=target.local_pose.detach(),
        source_bearing=source_bearing[inlier].detach(),
        target_bearing=target_bearing[inlier].detach(),
        source_depth=source_depth[inlier].detach(),
        target_depth=target_depth[inlier].detach(),
        factor_weight=dense_weight.detach(),
        depth_factor_weight=float(depth_factor_weight),
        s2_huber_delta_deg=float(s2_huber_delta_deg),
        use_depth=True,
        edge_type="loop_dense_spherical",
        dcs_phi=loop_dcs_phi,
        metadata={
            "num_matches": inlier_count,
            "source_frame_id": int(source.frame_id),
            "target_frame_id": int(target.frame_id),
            "weight_mode": "solid_angle",
            "verification_method": info["verification_method"],
            # SphereGlue matches detected keypoints on both ends.
            "source_localization_grid_hw": tuple(int(value) for value in source.image_size),
            "target_localization_grid_hw": tuple(int(value) for value in target.image_size),
            "source_noisy": True,
            "target_noisy": True,
        },
    )
    yaw_offset = info.get("bow_yaw_offset_rad")
    yaw_columns = (
        0
        if yaw_offset is None
        else int(round(float(yaw_offset) / (2.0 * math.pi) * target.image_size[1]))
    )
    return PanoramaLoopVerification(
        True, factor, source.window_id, target.window_id, float(retrieval_score),
        yaw_columns, inlier_count, weighted_ratio, residual, "bow_sim3", info, (dense,),
    )
