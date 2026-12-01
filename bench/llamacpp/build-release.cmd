@echo off
rem The fork's release build (what SVG Works users download into their engine folder): every CUDA
rem generation CUDA 13 supports, as official llama.cpp releases do (GGML_NATIVE=OFF and llama.cpp's
rem own architecture list: 75-virtual 80-virtual 86 89 90-virtual ... 120a 121a, i.e. RTX 20 to 50).
rem   bench\llamacpp\build-release.cmd <source tree> <build dir>
setlocal
set SRC=%~1
set OUT=%~2
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cmake -S "%SRC%" -B "%OUT%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" ^
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_BACKEND_DL=OFF || exit /b 1
cmake --build "%OUT%" --target llama-server llama-mtmd-cli -j 18 || exit /b 1
echo built: %OUT%\bin
