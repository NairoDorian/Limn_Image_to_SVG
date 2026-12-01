@echo off
rem Track G: build llama.cpp (official source) with CUDA for this GPU only, for the evaluation.
rem   bench\llamacpp\build.cmd <source tree> <build dir> [cuda arch, default 89]
rem Sources: references\llama.cpp-pr (master c82b798 + PR #33436's conversion) and
rem references\llama.cpp-xylo (ce94c09 + Xylolabs' llama.cpp-unlimited-svg.patch). Outputs go to the
rem git-ignored runtime\tools\. Needs Visual Studio 18 (C++), CUDA 13.5, CMake, Ninja.
setlocal
set SRC=%~1
set OUT=%~2
set ARCH=%~3
if "%ARCH%"=="" set ARCH=89
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cmake -S "%SRC%" -B "%OUT%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=%ARCH% -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" ^
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF || exit /b 1
cmake --build "%OUT%" --target llama-mtmd-cli llama-quantize llama-server -j 12 || exit /b 1
echo built: %OUT%\bin
