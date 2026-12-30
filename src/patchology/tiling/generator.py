"""One object per slide: its properties, masks and a generator of colour-processed tiles,
optionally paired with ground-truth segmentation masks or detection boxes from GeoJSON annotations."""

from __future__ import annotations

import dataclasses
import functools
import os
import random
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
from loguru import logger
from PIL import Image

from patchology.color import ColorConfig, Stains
from patchology.reader import Backend, SlideReader, open_slide
from patchology.reader.base import PROPERTY_NAME_VENDOR
from patchology.tiling.tiler import (
    TilingConfig,
    TilingPipeline,
    TilingResult,
    default_num_threads,
    ordered_map,
)
from patchology.tissue.artifacts import ArtifactConfig
from patchology.tissue.detection import TissueConfig
from patchology.tissue.mask import MaskSource, SlideMask
from patchology.tissue.roi import (
    find_roi,
    load_classified_polygons,
    load_roi,
    polygons_to_mask,
    rasterize_polygons,
    roi_matches_slide,
)


class TileGenerator:
    """Tile a slide: ICC calibration -> tissue -> artifacts -> tiles -> stain normalisation.

    Iterating yields ``((x, y), tile)`` with level-0 top-left coordinates and
    ``(tile_size, tile_size, 3)`` uint8 RGB tiles. The pipeline (tissue,
    artifacts, tile selection) runs in ``__init__``, which logs a slide summary,
    so iterating twice reads the tiles twice but detects tissue once.

    It is a map-style dataset (``len`` and integer indexing), so it can be
    wrapped in a ``torch.utils.data.Dataset`` and used with a ``DataLoader``
    with any ``num_workers``: each worker process reopens the slide instead
    of sharing the parent's file handle, and the tiling result is computed
    once in the parent (``len(gen)``, which the sampler calls) and copied to
    the workers.

    Example::

        with TileGenerator("slide.svs", color=ColorConfig(stain_normalization="macenko")) as gen:
            print(gen.dimensions, gen.mpp, len(gen))
            for (x, y), tile in gen:
                ...
    """

    def __init__(
        self,
        slide: str | Path | SlideReader,
        backend: Backend = "openslide",
        fallback: bool = True,
        tissue_mask: MaskSource | None = None,
        tiling: TilingConfig = TilingConfig(),
        tissue: TissueConfig = TissueConfig(),
        artifacts: ArtifactConfig = ArtifactConfig(),
        color: ColorConfig = ColorConfig(),
        roi: str | Path | SlideMask | None = None,
        check_roi_name: bool = True,
        roi_exclude_classes: Collection[str] = (),
        num_threads: int | None = None,
    ) -> None:
        """
        Args:
            slide: Slide path, or an open :class:`SlideReader` that the caller
                keeps ownership of (it is not closed by :meth:`close`).
            backend: Preferred backend when ``slide`` is a path.
            fallback: Try the other backend if ``backend`` cannot open the
                slide. Set False to pin the decoder, e.g. for reproducible tiles.
            tissue_mask: Optional custom tissue mask, see :meth:`TilingPipeline.run`.
            roi: Only tile tissue inside this region: a GeoJSON file, a
                directory holding one GeoJSON whose name contains the slide
                name, or a :class:`SlideMask`.
            check_roi_name: Refuse a GeoJSON file whose name does not contain
                the slide name, so a ROI is never applied to the wrong slide.
            roi_exclude_classes: Annotation class names whose objects are not
                part of the ROI, e.g. ``{"class01"}`` to tile only the others.
            num_threads: Threads reading tiles while iterating and in
                :meth:`save_tiles` (1 reads one at a time). None uses
                :func:`default_num_threads` (``$PATCHOLOGY_NUM_THREADS``, else
                ``min(8, CPUs - 1)``). Tiles still come
                out in order and at most ``2 * num_threads`` are held at once.
                Indexing (``gen[i]``, as a DataLoader does) is unaffected.

        Raises:
            ValueError: ``roi`` names another slide (see ``check_roi_name``),
                or ``roi_exclude_classes`` excludes every object.
        """
        num_threads = default_num_threads() if num_threads is None else num_threads
        if num_threads < 1:
            raise ValueError(f"num_threads must be at least 1, got {num_threads}")
        self._owns_slide = not isinstance(slide, SlideReader)
        self._slide = open_slide(slide, backend, fallback=fallback) if self._owns_slide else slide
        self._pid: int | None = os.getpid()
        # How a worker process reopens the slide.
        self._slide_path, self._backend = self._slide.path, self._slide.backend
        self.pipeline = TilingPipeline(
            tiling=tiling, tissue=tissue, artifacts=artifacts, color=color
        )
        self._tissue_mask = tissue_mask
        self._overviews_released = False
        self.num_threads = num_threads
        self.roi_path: Path | None = None
        self.roi: SlideMask | None = None
        try:
            if isinstance(roi, SlideMask):
                self.roi = roi
            elif roi is not None:
                self.roi_path = self._resolve_roi(Path(roi), check_roi_name)
                self.roi = load_roi(
                    self.roi_path, self.slide.dimensions, exclude_classes=roi_exclude_classes
                )
            self._run_pipeline()
        except Exception:
            self.close()
            raise

    def _run_pipeline(self) -> None:
        """Compute :attr:`result` and log a summary of the slide and its tiles."""
        start = time.perf_counter()
        num_tiles = len(self)  # computes result: tissue detection and tile selection
        elapsed = time.perf_counter() - start
        width, height = self.dimensions
        logger.info(
            "slide name: {} | slide dimensions: ({}, {}) | slide MPP: {:.4f} | "
            "scanner: {} | level count: {}\n"
            "generated tiles: {} | tissue area: {:.2f} mm^2\n"
            "tiling time: {:.2f} s",
            self.path.name,
            width,
            height,
            self.mpp,
            self.properties.get(PROPERTY_NAME_VENDOR, "unknown"),
            self.level_count,
            num_tiles,
            self.tissue_area(),
            elapsed,
        )

    def _resolve_roi(self, roi: Path, check_name: bool) -> Path:
        if roi.is_dir():
            return find_roi(roi, self.path)
        if check_name and not roi_matches_slide(roi, self.path):
            raise ValueError(
                f"ROI {roi.name} does not name slide {self.path.name}; "
                "pass check_roi_name=False to use it anyway"
            )
        return roi

    @property
    def slide(self) -> SlideReader:
        """The open slide, reopened once in each new process (DataLoader workers),
        since slide file handles must not be shared between processes."""
        if self._pid != os.getpid():
            self._slide = open_slide(self._slide_path, self._backend)
            self._pid, self._owns_slide = os.getpid(), True
        return self._slide

    def __getstate__(self) -> dict:
        # Pickled for spawned workers: send the tiling result, not the file handle.
        return {**self.__dict__, "result": self.result, "_slide": None, "_pid": None}

    @functools.cached_property
    def result(self) -> TilingResult:
        """The tiling result; computed in ``__init__``."""
        return self.pipeline.run(self.slide, self._tissue_mask, self.roi)

    def __iter__(self) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
        return ordered_map(self.get_tile, range(len(self)), self.num_threads)

    def __len__(self) -> int:
        return len(self.result)

    def __getitem__(self, index: int) -> tuple[tuple[int, int], np.ndarray]:
        return self.get_tile(index)

    def get_tile(self, index: int) -> tuple[tuple[int, int], np.ndarray]:
        """``((x, y), tile)`` of selected tile ``index`` (negative counts from the end).

        Raises:
            IndexError: ``index`` is out of range.
        """
        x, y = self.result.coords[index]
        return (int(x), int(y)), self.result.read_tile(self.slide, index)

    def get_tile_at(self, x: int, y: int) -> np.ndarray:
        """The processed tile whose level-0 top-left corner is ``(x, y)``.

        Any coordinate can be read, not only selected tiles; see :meth:`index_of`.
        """
        return self.result.read_tile_at(self.slide, int(x), int(y))

    def index_of(self, x: int, y: int) -> int:
        """Index of the selected tile at level-0 ``(x, y)``.

        Raises:
            KeyError: No selected tile starts at ``(x, y)``.
        """
        hits = np.flatnonzero((self.result.coords == (x, y)).all(axis=1))
        if not len(hits):
            raise KeyError(f"no selected tile at ({x}, {y})")
        return int(hits[0])

    # --- Slide properties (no pipeline run needed) ---------------------------

    @property
    def path(self) -> Path:
        return self.slide.path

    @property
    def backend(self) -> str:
        return self.slide.backend

    @property
    def properties(self) -> Mapping[str, str]:
        """OpenSlide-style metadata (``openslide.*`` keys; FastSlide's under ``fastslide.*``)."""
        return self.slide.properties

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.slide.dimensions

    @property
    def level_count(self) -> int:
        return self.slide.level_count

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        return self.slide.level_dimensions

    @property
    def level_downsamples(self) -> tuple[float, ...]:
        return self.slide.level_downsamples

    @property
    def mpp(self) -> float:
        """Level-0 microns per pixel used for tiling (``TilingConfig.slide_mpp`` wins)."""
        return self.pipeline.slide_mpp(self.slide)

    @property
    def mpp_xy(self) -> tuple[float, float] | None:
        """``(mpp_x, mpp_y)`` as reported by the slide, or None."""
        return self.slide.mpp

    @property
    def objective_power(self) -> float | None:
        value = self.slide.properties.get("openslide.objective-power")
        return float(value) if value else None

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return self.slide.bounds

    @property
    def icc_profile(self) -> bytes | None:
        return self.slide.icc_profile

    @property
    def associated_images(self) -> Mapping[str, Image.Image]:
        return self.slide.associated_images

    # --- Pipeline outputs ----------------------------------------------------

    @property
    def coords(self) -> np.ndarray:
        """``(N, 2)`` level-0 ``(x, y)`` of each tile's top-left corner."""
        return self.result.coords

    @property
    def tissue_fraction(self) -> np.ndarray:
        return self.result.tissue_fraction

    @property
    def tissue_mask(self) -> SlideMask:
        """Tissue after artifact removal."""
        return self._overview("tissue_mask")

    def tissue_area(self) -> float:
        """Area of :attr:`tissue_mask` in mm^2: without artifacts, and inside the ROI if one is set."""
        width, height = self.dimensions
        return self.tissue_mask.area_fraction() * width * height * self.mpp**2 / 1e6

    @property
    def artifact_mask(self) -> SlideMask | None:
        return self._overview("artifact_mask")

    @property
    def thumbnail(self) -> np.ndarray:
        """ICC-calibrated (if enabled) RGB thumbnail on the tissue mask's grid."""
        return self._overview("thumbnail")

    def release_overviews(self) -> None:
        """Free the thumbnail and the tissue, artifact and ROI masks (~20-60 MB a slide).

        Only tile selection needs them, so a dataset holding many slides can drop
        them once tiling is done. Tiles and masks read the same afterwards, and
        ``overlay(slide=...)`` still draws tiles and ground truth on a fresh
        thumbnail. ``thumbnail``, ``tissue_mask``, ``tissue_area()``,
        ``artifact_mask``, ``save()`` and tissue or artifact overlays raise
        ``RuntimeError``.
        """
        self.result = dataclasses.replace(
            self.result, thumbnail=None, tissue_mask=None, artifact_mask=None
        )
        self.roi = self._tissue_mask = None
        self._overviews_released = True

    def _overview(self, name: str):
        if self._overviews_released:
            raise RuntimeError(
                f"{name} was freed by release_overviews(); build a new generator for "
                "this slide to see it"
            )
        return getattr(self.result, name)

    @property
    def source_stains(self) -> Stains | None:
        """The slide's estimated stains, when stain normalisation is enabled."""
        return self.result.source_stains

    def metadata(self) -> dict:
        return self.result.metadata()

    def overlay(self, **kwargs) -> Image.Image:
        if self._overviews_released:
            if kwargs.get("slide") is None or kwargs.get("tissue") or kwargs.get("artifacts"):
                self._overview("thumbnail and tissue/artifact masks")  # raises
            kwargs.update(tissue=False, artifacts=False)
        return self.result.overlay(**kwargs)

    def save(self, out_dir: str | Path) -> None:
        """Write ``tiles.csv``, ``metadata.json``, ``tissue_mask.png`` and ``overlay.png``."""
        self._overview("tissue_mask")
        self.result.save(out_dir)

    def save_tiles(self, out_dir: str | Path, fmt: str = "png") -> list[Path]:
        return self.result.save_tiles(self.slide, out_dir, fmt, self.num_threads)

    # --- Lifecycle -----------------------------------------------------------

    def close(self) -> None:
        # A copy in another process never opened its own slide, so has nothing to close.
        if self._owns_slide and self._pid == os.getpid():
            self._slide.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"TileGenerator({str(self.path)!r}, backend={self.backend!r})"


class _GroundTruthTileGenerator(TileGenerator):
    """Loads a GeoJSON ground truth for a slide (name check, ``roi_class``,
    ``class_map``), then selects tiles, which subclasses filter on it."""

    def __init__(
        self,
        slide: str | Path | SlideReader,
        ground_truth: str | Path,
        class_map: Mapping[str, int] | None,
        check_ground_truth_name: bool,
        roi_class: str | None,
        **kwargs,
    ) -> None:
        super().__init__(slide, **kwargs)
        try:
            path = Path(ground_truth)
            if check_ground_truth_name and not roi_matches_slide(path, self.path):
                raise ValueError(
                    f"ground truth {path.name} does not name slide {self.path.name}; "
                    "pass check_ground_truth_name=False to use it anyway"
                )
            self.polygons, self.classes = load_classified_polygons(path)
            self.roi_polygons = None
            if roi_class is not None:
                self._split_roi(path, roi_class)
            if class_map is not None:
                self._select_classes(path, class_map)
        except Exception:
            self.close()
            raise
        self.ground_truth_path = path
        self.class_map = None if class_map is None else dict(class_map)
        self.roi_class = roi_class
        self.labels = (
            [1] * len(self.polygons) if class_map is None else [class_map[c] for c in self.classes]
        )
        # (x0, y0, x1, y1) of each exterior ring, to skip polygons off a tile.
        self._bboxes = np.array(
            [[*p[0].min(axis=0), *p[0].max(axis=0)] for p in self.polygons], dtype=float
        ).reshape(-1, 4)
        logger.debug("loaded ground truth {}: {} polygon(s)", path.name, len(self.polygons))
        try:
            super()._run_pipeline()
        except Exception:
            self.close()
            raise

    def _run_pipeline(self) -> None:
        # Skipped in TileGenerator.__init__: selection needs the ground truth loaded above.
        pass

    def _split_roi(self, path: Path, roi_class: str) -> None:
        is_roi = [c == roi_class for c in self.classes]
        if not any(is_roi):
            raise ValueError(f"{path.name} has no object of roi_class {roi_class!r}")
        if all(is_roi):
            raise ValueError(f"{path.name} has only {roi_class!r} objects, no ground truth")
        self.roi_polygons = [p for p, r in zip(self.polygons, is_roi) if r]
        self.polygons = [p for p, r in zip(self.polygons, is_roi) if not r]
        self.classes = [c for c, r in zip(self.classes, is_roi) if not r]
        region = polygons_to_mask(self.roi_polygons, self.slide.dimensions)
        self.roi = region if self.roi is None else self.roi & region

    def _select_classes(self, path: Path, class_map: Mapping[str, int]) -> None:
        unmapped = sorted({str(c) for c in self.classes if c not in class_map})
        if unmapped:
            logger.warning("{}: ignoring objects of unmapped classes {}", path.name, unmapped)
        keep = [c in class_map for c in self.classes]
        if not any(keep):
            raise ValueError(f"{path.name} has no object of classes {sorted(class_map)}")
        self.polygons = [p for p, k in zip(self.polygons, keep) if k]
        self.classes = [c for c, k in zip(self.classes, keep) if k]

    def _keep(self, result: TilingResult, keep: np.ndarray, rule: str) -> TilingResult:
        """``result`` with only the tiles in ``keep``, logged as meeting ``rule``."""
        logger.info(
            "{}: kept {} of {} tissue tiles with {}",
            self.path.name,
            int(keep.sum()),
            len(result),
            rule,
        )
        if not keep.any():
            logger.warning("{}: no tile has {}", self.path.name, rule)
        return dataclasses.replace(
            result, coords=result.coords[keep], tissue_fraction=result.tissue_fraction[keep]
        )

    def overlay(
        self,
        ground_truth: bool = True,
        label_colors: Mapping[int, tuple[int, int, int]] | None = None,
        **kwargs,
    ) -> Image.Image:
        """Thumbnail with ground truth (one colour per label) and tiles.

        ``label_colors`` maps a label to RGB; by default each label gets a
        distinct colour. The tissue tint is off unless ``tissue=True``, since it
        hides the label colours. Other keyword arguments are as for
        :meth:`TileGenerator.overlay`.
        """
        if ground_truth:
            kwargs["ground_truth"] = (self.polygons, self.labels)
            kwargs.setdefault("tissue", False)
        return super().overlay(label_colors=label_colors, **kwargs)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta["ground_truth"] = {
            "path": self.ground_truth_path.name,
            "polygons": len(self.polygons),
            "class_map": self.class_map,
            "roi_class": self.roi_class,
        }
        return meta


class SegmentationTileGenerator(_GroundTruthTileGenerator):
    """A :class:`TileGenerator` that also yields each tile's ground-truth mask.

    Tiles are selected as by :class:`TileGenerator` (tissue, artifacts, ROI),
    then kept only if at least ``object_mask_overlap`` of their area is
    covered by the ground-truth polygons. ``negative_sampling`` adds tiles
    with no ground truth at all, as a fraction of that count. Iterating yields
    ``((x, y), tile, mask)``, where ``mask`` is a ``(tile_size, tile_size)``
    uint8 array aligned pixel for pixel with ``tile``: 0 for background and
    each object's label from ``class_map`` (1 for every object without one).

    Per selected tile, ``object_fraction`` is the labelled share of its pixels and
    ``class_fraction[i, k]`` the share with label ``k`` (column 0 is background;
    ``ignore_index`` pixels count in no column), e.g. to weight tile sampling by class.

    A file that also outlines where it was annotated (e.g. ``roi``
    rectangles) is handled with ``roi_class``: those objects become the ROI, and
    mask pixels outside them are ``ignore_index`` rather than background, so
    a loss can skip them (``CrossEntropyLoss(ignore_index=255)``).

    Example::

        with SegmentationTileGenerator(
            "sample.svs",
            "sample.svs_annotations.geojson",
            object_mask_overlap=0.2,
            class_map={"class01": 1, "class02": 2, "class03": 3},
        ) as gen:
            for (x, y), tile, mask in gen:
                ...
    """

    def __init__(
        self,
        slide: str | Path | SlideReader,
        ground_truth: str | Path,
        object_mask_overlap: float = 0.2,
        class_map: Mapping[str, int] | None = None,
        check_ground_truth_name: bool = True,
        roi_class: str | None = None,
        ignore_index: int = 255,
        negative_sampling: float = 0.0,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        """
        Args:
            slide: Slide path or open reader, see :class:`TileGenerator`.
            ground_truth: GeoJSON file of annotated objects, in level-0 pixels.
            object_mask_overlap: Keep a tile if at least this fraction of it
                is ground truth, in ``[0, 1]``; 0.2 means 20%. With 0 every
                selected tissue tile is kept, including those with an empty mask.
                Counts every labelled pixel, whatever its class.
            class_map: Annotation class name to mask label (1-255), e.g.
                ``{"class01": 1, "class02": 2}``. Objects of other classes, or
                unclassified, are left out with a warning. None gives a 0/1
                mask of all objects.
            check_ground_truth_name: Refuse a file whose name does not contain
                the slide name, so masks are never taken from another slide.
            roi_class: Class name of the objects in ``ground_truth`` that mark
                the annotated region rather than a label, e.g. ``"roi"``.
                Tiles come only from inside them (and inside ``roi`` if also
                given), and mask pixels outside them are
                ``ignore_index``. None treats every object as ground truth.
            ignore_index: Mask value for pixels outside the ``roi_class``
                region, in ``[1, 255]`` and not used by ``class_map``. Unused
                without ``roi_class``.
            negative_sampling: Also keep this many tiles with no ground truth
                (an all-background mask), as a fraction of the tiles kept by
                ``object_mask_overlap``; 0.2 adds 20%. Drawn at random (see
                ``seed``) from the selected tissue tiles; fewer if the slide
                has fewer. With ``roi_class``, only tiles wholly inside the
                ROI qualify, so a negative has no ``ignore_index`` pixels.
            seed: Seed for drawing the ``negative_sampling`` tiles. None draws
                from Python's global ``random`` state, so ``random.seed(n)``
                (or Lightning's ``seed_everything(n)``) fixes the draw; an
                integer fixes it regardless of the global state.
            **kwargs: Passed to :class:`TileGenerator` (tiling, color, roi, ...).

        Raises:
            ValueError: Bad ``object_mask_overlap``, ``negative_sampling``,
                ``class_map`` or ``ignore_index``, unreadable file, no object of a mapped class
                or of ``roi_class``, or a file named for another slide.
        """
        if not 0.0 <= object_mask_overlap <= 1.0:
            raise ValueError(f"object_mask_overlap must be in [0, 1], got {object_mask_overlap}")
        if not negative_sampling >= 0.0:
            raise ValueError(f"negative_sampling must be >= 0, got {negative_sampling}")
        if class_map is not None and not all(
            isinstance(v, int) and 1 <= v <= 255 for v in class_map.values()
        ):
            raise ValueError(f"class_map labels must be integers in [1, 255], got {class_map}")
        if roi_class is not None:
            if not 1 <= ignore_index <= 255:
                raise ValueError(f"ignore_index must be in [1, 255], got {ignore_index}")
            if class_map is not None and ignore_index in class_map.values():
                raise ValueError(f"ignore_index {ignore_index} is also a class_map label")
        self.object_mask_overlap = object_mask_overlap
        self.negative_sampling = negative_sampling
        self.seed = seed
        self.ignore_index = ignore_index
        super().__init__(
            slide, ground_truth, class_map, check_ground_truth_name, roi_class, **kwargs
        )

    @functools.cached_property
    def result(self) -> TilingResult:
        """Tissue tiles that overlap the ground truth enough; computed in ``__init__``."""
        result = TileGenerator.result.func(self)
        class_fraction = np.zeros((len(result), max(self.labels) + 1))
        background = np.zeros(len(result), bool)  # no label and nothing ignored
        for i, (x, y) in enumerate(result.coords):
            mask = self._mask(x, y, result)
            counts = np.bincount(mask.ravel(), minlength=256)
            if self.roi_polygons is not None:
                counts[self.ignore_index] = 0
            class_fraction[i] = counts[: class_fraction.shape[1]] / mask.size
            background[i] = not mask.any()
        fractions = class_fraction[:, 1:].sum(axis=1)
        keep = fractions >= self.object_mask_overlap
        rule = f">= {100 * self.object_mask_overlap:.0f}% ground truth"
        negatives = np.flatnonzero(~keep & background)
        count = min(round(self.negative_sampling * keep.sum()), len(negatives))
        if count:
            rng = np.random.default_rng(random.getrandbits(64) if self.seed is None else self.seed)
            keep[rng.choice(negatives, count, replace=False)] = True
            rule += f" plus {count} without"
        self.object_fraction = fractions[keep]
        self.class_fraction = class_fraction[keep]
        return self._keep(result, keep, rule)

    def tile_mask(self, index: int) -> np.ndarray:
        """Ground-truth mask of tile ``index``, ``(tile_size, tile_size)`` uint8 labels."""
        x, y = self.result.coords[index]
        return self._mask(x, y, self.result)

    def get_tile(self, index: int) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
        """``((x, y), tile, mask)`` of selected tile ``index``."""
        (x, y), tile = super().get_tile(index)
        return (x, y), tile, self.tile_mask(index)

    def get_tile_at(self, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
        """``(tile, mask)`` whose level-0 top-left corner is ``(x, y)``."""
        return super().get_tile_at(x, y), self._mask(int(x), int(y), self.result)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta["ground_truth"]["object_mask_overlap"] = self.object_mask_overlap
        meta["ground_truth"]["negative_sampling"] = self.negative_sampling
        meta["ground_truth"]["seed"] = self.seed
        meta["ground_truth"]["ignore_index"] = (
            self.ignore_index if self.roi_class is not None else None
        )
        return meta

    def _mask(self, x: float, y: float, result: TilingResult) -> np.ndarray:
        size = result.config.tile_size
        extent = result.level0_tile_size
        b = self._bboxes
        hit = (b[:, 0] < x + extent) & (b[:, 2] > x) & (b[:, 1] < y + extent) & (b[:, 3] > y)
        scale, origin = (size / extent,) * 2, (float(x), float(y))
        mask = np.zeros((size, size), np.uint8)
        if hit.any():
            polygons = [p for p, h in zip(self.polygons, hit) if h]
            labels = [v for v, h in zip(self.labels, hit) if h]
            mask = rasterize_polygons(polygons, (size, size), scale, origin, labels)
        if self.roi_polygons is not None:
            inside = rasterize_polygons(self.roi_polygons, (size, size), scale, origin)
            mask[inside == 0] = self.ignore_index
        return mask


class DetectionTileGenerator(_GroundTruthTileGenerator):
    """A :class:`TileGenerator` that also yields each tile's ground-truth boxes.

    Each annotated object is reduced to the bounding box of its polygon. Per
    tile, a box is clipped to the tile and kept if at least
    ``min_box_visibility`` of its area is inside it, so an object cut by the
    tile edge still counts when enough of it shows. Tiles selected as by
    :class:`TileGenerator` (tissue, artifacts, ROI) are kept only if they have
    at least ``min_objects`` such boxes.

    Iterating yields ``((x, y), tile, target)``, where ``target`` is
    ``{"boxes": (N, 4) float32, "labels": (N,) int64}``: boxes in COCO
    ``[x, y, width, height]`` tile pixels (top-left origin), labels from
    ``class_map`` (1 for every object without one).

    Per selected tile, ``object_count`` is its number of boxes and
    ``class_count[i, k]`` the number with label ``k``, e.g. to weight tile
    sampling by class.

    With ``roi_class``, unannotated objects outside the annotated region must
    never count as background. By default tiles must lie wholly inside it; with
    ``roi_fill`` they only need to overlap it, and pixels outside it are painted
    ``roi_fill``, so small regions (smaller than a tile) still give tiles.

    Example::

        with DetectionTileGenerator(
            "sample.svs",
            "sample.svs_annotations.geojson",
            min_box_visibility=0.6,
            min_objects=1,
            class_map={"class01": 1, "class02": 2},
            roi_class="roi",
            roi_fill=(255, 255, 255),
        ) as gen:
            for (x, y), tile, target in gen:
                ...
    """

    def __init__(
        self,
        slide: str | Path | SlideReader,
        ground_truth: str | Path,
        min_box_visibility: float = 0.6,
        min_objects: int = 1,
        class_map: Mapping[str, int] | None = None,
        check_ground_truth_name: bool = True,
        roi_class: str | None = None,
        roi_fill: Sequence[int] | None = None,
        **kwargs,
    ) -> None:
        """
        Args:
            slide: Slide path or open reader, see :class:`TileGenerator`.
            ground_truth: GeoJSON file of annotated objects, in level-0 pixels.
            min_box_visibility: Keep an object in a tile if at least this
                fraction of its box area is inside the tile, in ``[0, 1]``;
                0.6 means 60%. With 0 any object touching the tile counts.
                Objects below it are left out of the target although they
                partly show at the tile edge.
            min_objects: Keep a tile if it has at least this many objects. 0
                keeps every selected tissue tile, including empty ones (negatives).
            class_map: Annotation class name to label (an integer >= 0), e.g.
                ``{"class01": 1, "class02": 2}``. Objects of other
                classes, or unclassified, are left out with a warning. None
                labels every object 1.
            check_ground_truth_name: Refuse a file whose name does not contain
                the slide name, so boxes are never taken from another slide.
            roi_class: Class name of the objects in ``ground_truth`` that mark
                the annotated region rather than an object, e.g. ``"roi"``.
                Tiles come only from wholly inside them (and inside ``roi`` if
                also given), unless ``roi_fill`` is set. None treats every
                object as ground truth.
            roi_fill: RGB colour, e.g. ``(255, 255, 255)``, for tile pixels
                outside the ``roi_class`` region. Tiles then only need to
                overlap the region (enough for ``tiling.tissue_overlap``, so
                lower it for small regions), and objects outside it are hidden
                rather than shown unlabelled. None (default) requires tiles
                wholly inside the region. Unused without ``roi_class``.
            **kwargs: Passed to :class:`TileGenerator` (tiling, color, roi, ...).

        Raises:
            ValueError: Bad ``min_box_visibility``, ``min_objects``, ``roi_fill`` or
                ``class_map``, unreadable file, no object of a mapped class or
                of ``roi_class``, or a file named for another slide.
        """
        if not 0.0 <= min_box_visibility <= 1.0:
            raise ValueError(f"min_box_visibility must be in [0, 1], got {min_box_visibility}")
        if isinstance(min_objects, bool) or not isinstance(min_objects, int) or min_objects < 0:
            raise ValueError(f"min_objects must be an integer >= 0, got {min_objects!r}")
        if class_map is not None and not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in class_map.values()
        ):
            raise ValueError(f"class_map labels must be integers >= 0, got {class_map}")
        if roi_fill is not None:
            if len(roi_fill) != 3 or not all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in roi_fill
            ):
                raise ValueError(f"roi_fill must be 3 integers in [0, 255], got {roi_fill!r}")
            roi_fill = tuple(roi_fill)
        self.roi_fill = roi_fill
        self.min_box_visibility = min_box_visibility
        self.min_objects = min_objects
        self._grid: _BoxGrid | None = None  # built on first use, sized to the tile extent
        super().__init__(
            slide, ground_truth, class_map, check_ground_truth_name, roi_class, **kwargs
        )

    @functools.cached_property
    def result(self) -> TilingResult:
        """Tissue tiles with enough objects; computed in ``__init__``."""
        result = TileGenerator.result.func(self)
        labels = [self._target(x, y, result)["labels"] for x, y in result.coords]
        width = max(self.labels, default=0) + 1
        class_count = np.array(
            [np.bincount(lab, minlength=width) for lab in labels], dtype=int
        ).reshape(len(labels), width)
        counts = class_count.sum(axis=1)
        keep = counts >= self.min_objects
        if self.roi_polygons is not None and self.roi_fill is None:
            keep &= np.array(
                [self._roi_mask(x, y, result).all() for x, y in result.coords], dtype=bool
            )
        self.object_count = counts[keep]
        self.class_count = class_count[keep]
        rule = f">= {self.min_objects} object(s) {100 * self.min_box_visibility:.0f}% inside"
        return self._keep(result, keep, rule)

    def tile_target(self, index: int) -> dict[str, np.ndarray]:
        """Ground-truth ``{"boxes", "labels"}`` of tile ``index`` (see the class docstring)."""
        x, y = self.result.coords[index]
        return self._target(x, y, self.result)

    def get_tile(self, index: int) -> tuple[tuple[int, int], np.ndarray, dict[str, np.ndarray]]:
        """``((x, y), tile, target)`` of selected tile ``index``."""
        (x, y), tile = super().get_tile(index)
        return (x, y), self._fill_outside_roi(tile, x, y), self.tile_target(index)

    def get_tile_at(self, x: int, y: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """``(tile, target)`` whose level-0 top-left corner is ``(x, y)``."""
        tile = self._fill_outside_roi(super().get_tile_at(x, y), x, y)
        return tile, self._target(int(x), int(y), self.result)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta["ground_truth"]["min_box_visibility"] = self.min_box_visibility
        meta["ground_truth"]["min_objects"] = self.min_objects
        meta["ground_truth"]["roi_fill"] = self.roi_fill
        return meta

    def _target(self, x: float, y: float, result: TilingResult) -> dict[str, np.ndarray]:
        extent = result.level0_tile_size
        if self._grid is None:
            self._grid = _BoxGrid(self._bboxes, extent)
            self._label_array = np.asarray(self.labels, dtype=np.int64).reshape(-1)
        idx = self._grid.query(x, y, extent)
        origin = np.array([x, y, x, y], dtype=float)
        b = self._bboxes[idx]
        clipped = np.clip(b, origin, origin + extent)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = (inside > 0) & (inside >= self.min_box_visibility * area)
        xyxy = (clipped[keep] - origin) * (result.config.tile_size / extent)
        boxes = np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], axis=1)
        labels = self._label_array[idx[keep]]
        return {"boxes": boxes.astype(np.float32), "labels": labels}

    def _roi_mask(self, x: float, y: float, result: TilingResult) -> np.ndarray:
        """``(tile_size, tile_size)`` mask, nonzero where the tile is inside the ``roi_class`` region."""
        size = result.config.tile_size
        scale = size / result.level0_tile_size
        return rasterize_polygons(self.roi_polygons, (size, size), (scale, scale), (x, y))

    def _fill_outside_roi(self, tile: np.ndarray, x: float, y: float) -> np.ndarray:
        if self.roi_fill is None or self.roi_polygons is None:
            return tile
        tile = tile.copy()
        tile[self._roi_mask(x, y, self.result) == 0] = self.roi_fill
        return tile


class _BoxGrid:
    """Boxes bucketed into square cells, so a tile only checks the boxes near it.

    A box is listed in every cell it touches; with cells as large as a tile, a
    tile touches at most 2 x 2 cells. Querying costs about the number of boxes
    in those cells instead of all boxes on the slide.
    """

    def __init__(self, boxes: np.ndarray, cell: float) -> None:
        self.cell = cell
        lo = np.floor(boxes[:, :2] / cell).astype(int)
        hi = np.floor(boxes[:, 2:] / cell).astype(int)
        cells: dict[tuple[int, int], list[int]] = {}
        for i, ((cx0, cy0), (cx1, cy1)) in enumerate(zip(lo.tolist(), hi.tolist())):
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    cells.setdefault((cx, cy), []).append(i)
        self.cells = {k: np.array(v) for k, v in cells.items()}

    def query(self, x: float, y: float, extent: float) -> np.ndarray:
        """Sorted indices of the boxes in the cells that ``[x, x + extent) x [y, y + extent)`` touches."""
        cx0, cy0 = int(np.floor(x / self.cell)), int(np.floor(y / self.cell))
        cx1, cy1 = int(np.floor((x + extent) / self.cell)), int(np.floor((y + extent) / self.cell))
        parts = [
            self.cells[cx, cy]
            for cx in range(cx0, cx1 + 1)
            for cy in range(cy0, cy1 + 1)
            if (cx, cy) in self.cells
        ]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=int)
