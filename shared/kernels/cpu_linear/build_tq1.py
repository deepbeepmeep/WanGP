# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Build only the optional TQ1 CPU library. Run once per operating system."""
import os
from pathlib import Path
import subprocess
import sys


def build():
    here = Path(__file__).resolve().parent
    if sys.platform == "win32":
        sys.path.insert(0, str(here.parents[2]))
        from mmgp.allocator.build import _msvc_environment
        env, cl = _msvc_environment()
        subprocess.run([cl, "/nologo", "/O2", "/EHsc", "/LD", "/MD", "/std:c++17", "/arch:AVX2", "tq1.cpp", "/Fetq1_win_amd64.dll",
                        "/link", "/NOIMPLIB", "/NOEXP"], cwd=here, env=env, check=True)
        (here / "tq1.obj").unlink(missing_ok=True)
    else:
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-shared", "-O3", "-mavx2", "-mfma", "-mf16c", "-fPIC",
                        "-fvisibility=hidden", "-pthread", "tq1.cpp", "-static-libstdc++", "-static-libgcc", "-s", "-o", "tq1_linux_x86_64.so"],
                       cwd=here, check=True)


if __name__ == "__main__":
    build()

