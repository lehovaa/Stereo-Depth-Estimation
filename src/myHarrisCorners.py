import numpy as np
from scipy.ndimage import maximum_filter


def myHarrisCorners(R, thresholdRel=0.01, nmsSize=7):
    """Select strong local maxima from a Harris response map.

    Parameters
    ----------
    R : ndarray, shape (H, W)
        Harris response map.
    thresholdRel : float
        Relative threshold as a fraction of max(R).
    nmsSize : int
        Width/height of the local NMS neighborhood.

    Returns
    -------
    corners : ndarray, shape (N, 2)
        Detected [x, y] corner coordinates.
    """
    R = np.asarray(R, dtype=np.float64)

    # TODO: threshold R and apply non-maximum suppression.
    threshold = thresholdRel * R.max()
    strong = (R > threshold) & (R > 0)

    # You may use scipy.ndimage.maximum_filter.
    # Return an N x 2 array in [x, y] order.

    local_max = maximum_filter(R, size=nmsSize, mode='constant')
    peaks = strong & (R == local_max)


    #because the coordinates are in [y, x] order, we need to swap them to [x, y] order
    y, x = np.nonzero(peaks)
    corners = np.column_stack((x, y))
    


    return corners
