# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.1] - 2026-12-30

### Fixed

- Load the tokenizer shipped with the model. transformers 5.18 and later replaced
  it with Qwen's, which dropped serial numbers and voters from the output.
- Add torchvision to the training extra; the training scripts could not load the
  model's processor without it.

### Changed

- Require transformers 5.25.0 or later, which fixes known vulnerabilities.
- Require Python 3.13 or later.
- Raise the minimum versions of mlx-vlm, huggingface_hub, pillow, pdf2image, and the
  training extra.

## [0.3.0] - 2026-08-17

### Added

- Pinned Hugging Face model resolution and parser regression tests.
- Reusable py-canon CI, docs, Dependabot, and trusted-publishing workflows.

### Changed

- Migrated packaging to `uv_build` with a `src/` layout.
- Made the README the documentation landing page while retaining autodoc.
- Preserved serial numbers in terse round trips and made deduplication prefer
  stable EPIC and serial identifiers.
- Required a patched Pillow release and raised the CI coverage floor to 30%.

### Removed

- Removed the optional monkey-patched Surya backend and its vulnerable
  `surya-ocr` dependency. `MLXSuryaOCR` remains the supported runtime.

## [0.2.0] - 2026-07-18

[Unreleased]: https://github.com/in-rolls/savitr/commits/main
