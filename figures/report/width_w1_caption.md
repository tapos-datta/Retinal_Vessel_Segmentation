Width test W1: a width-conditioned model (rgb_wcond) predicted at nine requested widths w on the LODO held-out
datasets and FIVES (3-seed means, no TTA). The conditioning works inside an image (a larger w gives thicker vessels),
but the w that gives the best Dice is far from the labels' measured width (red line) on CHASE_DB1 and HRF, and even
the best w stays at or below plain rgb with a post-hoc dilation or erosion chosen on 5 images (dashed). The
pre-registered decision is fail. Source: results/width_w1/per_image.csv and summary.md.
