import numpy as np

def load_calibration(path):
    calibration = {}

    # TODO 1: Open the calibration file
    with open(path) as myfile:

        # TODO 2: Iterate through each line
        for line in myfile:

            # TODO 3: Separate the key and value using "="
            key, val = line.strip().split("=", 1)
            
            # TODO 4: Convert cam0 and cam1 into NumPy matrices of shape (3, 3)
            if key in ["cam0", "cam1"]:
                rows = val.strip("[]").split(";")
                matrix = []
                for row in rows:
                    num = []
                    for x in row.split():
                        num.append(float(x))
                    matrix.append(num)
                calibration[key] = np.array(matrix)

            # TODO 5: Convert the remaining values into numbers
            else:
                calibration[key] = float(val)

    return calibration


def read_pfm(path):

    # TODO 1: Open the file in binary mode
    with open(path, "rb") as myfile:

    # TODO 2: Read the header
    # decode(): converts bytes into a readable string
    # strip(): removes extra whitespace and newline characters
        header = myfile.readline().decode().strip() 

    # TODO 3: Extract width and height
        dimensions = myfile.readline().decode().split()
        width = int(dimensions[0])
        height = int(dimensions[1])

    # TODO 4: Read scale and determine byte order (neg or pos)
        scale = float(myfile.readline().decode().strip())
        if scale < 0:
            byte_order = "<"
        else:
            byte_order = ">"

    # TODO 5: Read floating-point pixel values
        dtype = byte_order + "f4"
        disparity = np.fromfile(myfile, dtype=dtype)

    # TODO 6: Reshape and vertically flip the data
    # Reshape the 1D array into a 2D disparity map
        disparity = disparity.reshape(height, width)
    # Flip vertically because PFM stores rows from bottom to top
        disparity = np.flipud(disparity)

    return disparity

def disparity_to_depth(disparity, calibration):

    #focal length
    f = calibration["cam0"][0, 0]
    B = calibration["baseline"]
    #disparity offset
    doffs = calibration["doffs"]

    # TODO 1: Identify valid disparity pixels
    valid = np.isfinite(disparity) & (disparity + doffs > 0)

    # TODO 2: Calculate depth using the formula
    depth = np.full(disparity.shape, np.nan)

    # TODO 3: Convert millimeters into meters
    depth[valid] = (
            f * B / (disparity[valid] + doffs)
        ) / 1000

    return depth