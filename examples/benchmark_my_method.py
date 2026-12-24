"""Score your own up-scaler with the protocol of this repository.

    python examples/benchmark_my_method.py

Replace ``sharpened_bicubic`` by your method.  It gets a grey LR image (values 0 to 255) and the factor.  The two image
banks used here come with the repository; Set5, Set14, B100 and U100 are fetched by ``python -m dwt_hdpcpp fetch``.
The same from the command line, without a script:

    python -m dwt_hdpcpp benchmark --method examples/benchmark_my_method.py:sharpened_bicubic --banks Set5 Set14
"""

from scipy.ndimage import gaussian_filter

from dwt_hdpcpp.evaluation import compare
from dwt_hdpcpp.resize import imresize


def sharpened_bicubic(x, scale):
    y = imresize(x, scale, "bicubic")
    return y + 0.8 * (y - gaussian_filter(y, 0.5 * scale))


if __name__ == "__main__":
    result = compare({"sharpened bicubic": sharpened_bicubic}, banks=["test_images", "synthetic"], scale=2)
    print(result)
    result.save("example_scores.csv")
    print("\none row per image and method: example_scores.csv")
