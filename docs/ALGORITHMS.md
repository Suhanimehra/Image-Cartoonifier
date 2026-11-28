# Algorithms

## Classic cartoon
Uses gentle bilateral smoothing, LAB color quantization, luminance retention and thin, soft Canny outlines rather than binary black masks. Sampled K-means fits on up to 16,384 pixels; OpenCV nearest-center assignment processes chunks of at most 16,384 pixels without allocating a full pixel-by-cluster distance matrix. Luminance retains 65% of the gently smoothed source, chroma retains 25%, and the final intensity control blends the original resized image with the stylized output. This favors detail over aggressive posterization.

## Comic
Bilateral smoothing and sampled quantization, combined with dilated Canny outlines.

## Sketch
Grayscale inversion, Gaussian blur, dodge blending, conversion back to BGR.

## Watercolor
OpenCV edge-preserving stylization with fixed sigma parameters.

## Common stages
Pillow validates format and size, applies EXIF orientation, composites transparent pixels on white, resizes preserving aspect ratio and converts RGB to BGR. The original resized input and stylized output are linearly blended according to intensity. Encoding creates fresh metadata-free image bytes (not a guarantee of anonymity).

## Limitations
Classic cartoon uses 8-bit LAB distance; comic retains BGR clustering. Textured scenes can still lose detail. Sampled clustering trades color fit for computational efficiency. Neural styles and perceptual experiments are planned, not implemented.
