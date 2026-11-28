Width test W0: how much Dice stroke width alone moves. Each frozen model's binary prediction is eroded (k < 0) or
dilated (k > 0) by a disc of radius |k| pixels at original resolution; the curve is the 3-seed mean Dice change
against the unchanged prediction (no TTA, threshold 0.5). FIVES gains +0.032 to +0.045 by thickening 1-2 px and
CHASE_DB1 +0.022 to +0.032 by thinning 1 px; DRIVE, HRF, RAV and Fundus-AVSeg peak at k = 0. Number of images in
brackets. Source: results/width_w0/per_image.csv.
