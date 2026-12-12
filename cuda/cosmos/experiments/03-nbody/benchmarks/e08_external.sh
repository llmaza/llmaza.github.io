#!/usr/bin/env bash
# Stage E08: obtain and build NVIDIA's CUDA Samples nbody UNMODIFIED, with its own CMake.
# Usage: bash benchmarks/e08_external.sh build OUTDIR      (clone at the pinned commit, unpack GL/GLUT privately, build)
#        bash benchmarks/e08_external.sh bench OUTDIR TAG  (run the sample's own -benchmark mode over the N sweep)
# EXT (default $HOME/e08ext) holds the clone, the private sysroot and the build. Nothing is installed system-wide:
# the GL/GLUT/GLEW development packages are fetched with `apt-get download` and unpacked with `dpkg -x`.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
EXT=${EXT:-$HOME/e08ext}
COMMIT=0ec046d5e99d7214cc8e9fbac2cc1e66f3019878
SAMPLE=cpp/5_Domain_Specific/nbody
cmd=$1; OUT=$2; mkdir -p "$OUT"
S=$EXT/sysroot; L=$EXT/linklib; BIN=$EXT/build_orig/nbody

if [ "$cmd" = build ]; then
  mkdir -p $EXT && cd $EXT
  [ -d cuda-samples ] || git clone --quiet https://github.com/NVIDIA/cuda-samples.git
  (cd cuda-samples && git checkout --quiet $COMMIT && git log -1 --format='%H %cI %s' && git status --porcelain | wc -l | sed 's/^/modified files: /' \
     && sha256sum LICENSE $SAMPLE/bodysystemcuda.cu $SAMPLE/bodysystem.h $SAMPLE/nbody.cpp) > "$OUT/provenance.txt"
  mkdir -p debs $S $L && (cd debs && apt-get download libglut-dev libglut3.12 freeglut3-dev libgl-dev libglx-dev libglu1-mesa-dev libglu1-mesa \
     libglew-dev libglew2.2 libopengl0 libopengl-dev 2>&1 | grep -v '^W:' || true) && for d in debs/*.deb; do dpkg -x $d $S; done
  ls debs > "$OUT/private_packages.txt"
  ln -sf /lib/x86_64-linux-gnu/libGL.so.1 $L/libGL.so && ln -sf $S/usr/lib/x86_64-linux-gnu/libglut.so.3.12 $L/libglut.so
  rm -rf build_orig && mkdir build_orig && cd build_orig
  cmake ../cuda-samples/$SAMPLE -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DOpenGL_GL_PREFERENCE=LEGACY \
    -DOPENGL_INCLUDE_DIR=$S/usr/include -DOPENGL_gl_LIBRARY=$L/libGL.so -DOPENGL_glu_LIBRARY=$S/usr/lib/x86_64-linux-gnu/libGLU.so.1 \
    -DGLUT_INCLUDE_DIR=$S/usr/include -DGLUT_glut_LIBRARY=$L/libglut.so > "$OUT/cmake_configure.txt" 2>&1
  make VERBOSE=1 > "$OUT/make_verbose.txt" 2>&1
  cuobjdump -sass CMakeFiles/nbody.dir/bodysystemcuda.cu.o > "$OUT/original_bodysystemcuda.sass"
  cuobjdump -res-usage CMakeFiles/nbody.dir/bodysystemcuda.cu.o > "$OUT/original_resource_usage.txt"
  sha256sum nbody > "$OUT/binary_sha256.txt"
  echo "built $BIN"
elif [ "$cmd" = bench ]; then
  TAG=$3
  export LD_LIBRARY_PATH=$S/usr/lib/x86_64-linux-gnu
  for n in 256 512 1024 2048 4096 8192 16384 32768 65536 100000; do
    it=$(python3 -c "print(max(10, min(20000, round(4e11 / ($n * $n)))))")
    for args in "-blockSize=256" "-blockSize=128"; do
      echo "## tag=$TAG n=$n iterations=$it args=$args"
      $BIN -benchmark -numbodies=$n -i=$it $args 2>&1 | grep -E 'Rounding|bodies,|billion|GFLOP'
    done
  done >> "$OUT/nvidia_benchmark.txt"
  for n in 1024 4096 16384; do
    echo "## tag=$TAG n=$n iterations=10 args=-fp64"
    $BIN -benchmark -fp64 -numbodies=$n -i=10 2>&1 | grep -E 'bodies,|billion|GFLOP'
  done >> "$OUT/nvidia_benchmark.txt"
fi
