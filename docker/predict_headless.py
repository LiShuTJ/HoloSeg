"""Run the unchanged upstream predict.py without a display.

Only the three OpenCV window calls are replaced; all arguments go to predict.py.
Use --cpu: the GPU path of predict.py calls .cuda() on a NumPy array and fails.
"""
import runpy

import cv2


def _no_window(*_args, **_kwargs):
    return -1


cv2.imshow = _no_window
cv2.waitKey = _no_window
cv2.destroyAllWindows = _no_window

if __name__ == "__main__":
    runpy.run_path("predict.py", run_name="__main__")
