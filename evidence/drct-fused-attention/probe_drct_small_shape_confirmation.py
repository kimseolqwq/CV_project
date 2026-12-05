"""Repeat the small-shape probe on two separate DIV2K source images."""

import probe_drct_small_shapes as probe


if __name__ == "__main__":
    sources = {"0811": "0841", "0891": "0871"}
    probe.CASES = tuple((sources[image], height, width) for image, height, width in probe.CASES)
    probe.main()
