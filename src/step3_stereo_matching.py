import cv2
import numpy as np

# Plan:
# 1. SAD
# 2. SGBM

#SAD implementation
def sad_stereo_matching(left, right, max_disparity,
                        block_size=9):

    # TODO 1: Convert images to floating-point values
    left = left.astype(np.float32)
    right = right.astype(np.float32)

    # TODO 2: Extract image dimensions and block radius
    height, width = left.shape
    radius = block_size // 2

    # TODO 3: Initialize disparity and matching cost maps
    # Node for myself: np.nan to mark where disparity is uknowkn/invalid (not a num) 
    # bc if i put 0 it might be valid but since it isn't use np.nan
    disparity = np.full((height, width), np.nan)
    best_cost = np.full((height, width), np.inf)

    # TODO 4: Iterate through possible disparities
    for d in range(max_disparity):

        # TODO 5: Calculate absolute pixel differences
        # Basically compare pixel intensities at the current horizontal shift
        difference = np.zeros(
            (height, width), dtype=np.float32
        )

        if d == 0:
            difference = np.abs(left - right)
        else:
            difference[:, d:] = np.abs(
                left[:, d:] - right[:, :-d]
            )

        # TODO 6: Sum differences within each block used box filter from cv library, not from scratch
        cost = cv2.boxFilter(
            difference,
            ddepth=-1,
            ksize=(block_size, block_size),
            normalize=False
        )

        # TODO 7: Exclude incomplete patches
        cost[:radius, :] = np.inf
        cost[height - radius:, :] = np.inf
        cost[:, :d + radius] = np.inf
        cost[:, width - radius:] = np.inf

        # TODO 8: Find pixels with a better matching cost
        better = cost < best_cost

        # TODO 9: Update the lowest cost and disparity
        best_cost[better] = cost[better]
        disparity[better] = d

    return disparity


#SGBM implementation
def sgbm_stereo_matching(left, right, max_disparity,
                         block_size=5):

    # TODO 1: Round disparity range to a multiple of 16
    num_disparities = int(
        np.ceil(max_disparity / 16)
    ) * 16

    # TODO 2: Calculate smoothness penalties
    P1 = 8 * block_size ** 2
    P2 = 32 * block_size ** 2

    # TODO 3: Create StereoSGBM matcher (used cv library)
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=P1,
        P2=P2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM
    )

    # TODO 4: Calculate disparity
    disparity = stereo.compute(left, right)

    # TODO 5: Convert fixed-point values to pixel disparities
    disparity = disparity.astype(np.float32) / 16.0

    # TODO 6: Remove invalid and out-of-range predictions
    # explained np.nan in SAD todo #3, if forgot look
    disparity[disparity < 0] = np.nan
    disparity[disparity >= max_disparity] = np.nan

    return disparity