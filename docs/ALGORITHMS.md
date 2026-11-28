# Algorithms

## Classic cartoon
Uses gentle bilateral smoothing, LAB color quantization, luminance retention and thin, soft Canny outlines rather than binary black masks. Sampled K-means fits on up to 16,384 pixels; OpenCV nearest-center assignment processes chunks of at most 16,384 pixels without allocating a full pixel-by-cluster distance matrix. Luminance retains 65% of the gently smoothed source, chroma retains 25%, and the final intensity control blends the original resized image with the stylized output. This favors detail over aggressive posterization.

## Comic
LAB quantization, contrast enhancement and soft Canny outlines.

## Sketch
Denoised grayscale shading, local dark-ridge extraction, dodge-like highlights and deterministic directional graphite texture. At full intensity the output is monochrome. Lower intensity blends the color original back in.

## Watercolor
Two-scale bilateral color washes, softly stepped LAB colors, bounded local pigment pooling, and fine deterministic paper grain. Sketch and watercolor cap working resolution at 480/768/1280 pixels for fast/balanced/high, then restore the requested output size.

## Common stages
Pillow validates format and size, applies EXIF orientation, composites transparent pixels on white, resizes preserving aspect ratio and converts RGB to BGR. The original resized input and stylized output are linearly blended according to intensity. Encoding creates fresh metadata-free image bytes (not a guarantee of anonymity).

## Limitations
Classic cartoon and comic use 8-bit LAB distance. Textured scenes can still lose detail. Sampled clustering trades color fit for computational efficiency. Optional AnimeGANv2 inference is fixed at 512 × 512. Its output uses restrained source-chroma mixing and bounded luminance-detail restoration. Export resizing does not add neural detail. The classical artistic styles approximate physical media; they are not learned painting models.
