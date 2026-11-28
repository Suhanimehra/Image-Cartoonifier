# Product requirements — ToonVision

## Goal
Deliver a privacy-conscious, accessible image stylization demo that demonstrates computer vision engineering rather than only static filters.

## Users
Recruiters, students and people experimenting with image transformations. No account is required.

## Current release requirements
Upload a single JPEG/PNG/WebP; reject unsupported, malformed, animated, oversized and excessively large decoded images. Offer classic cartoon, comic, sketch and watercolor. Provide controls for clusters, effect intensity, output resolution and format. Display original and result, processing time, dimensions and a download action. Do not create persistent public URLs or galleries. Provide documented API and tests.

## Acceptance
Each style produces a valid output with bounded dimensions. Invalid requests return safe 4xx responses. Concurrent requests with equal filenames remain isolated. All regression tests pass. Container and hosted service must be independently smoke-tested before release.

## Non-goals for this release
Accounts, cloud image storage, large batch workloads and training models are out of scope. A full React rewrite is a separate frontend milestone.
